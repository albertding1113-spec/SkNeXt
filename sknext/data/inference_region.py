"""A lazy region of a CZYX inference source, addressed in local voxel coordinates."""


def select_inference_region(reader, bounds, *, source_origin=(0, 0, 0)):
    """Transfer ownership of the open reader to the caller or close it on error."""
    if isinstance(bounds, (tuple, list)) and not bounds:
        return reader
    try:
        return _RegionReader(reader, bounds, source_origin)
    except Exception:
        reader.close()
        raise


class _RegionReader:
    def __init__(self, reader, bounds, source_origin):
        key = "DATA.INFER.REGION_ZYX"
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 3:
            raise ValueError(f"{key} must be [] or [[z_start, z_stop], [y_start, y_stop], [x_start, x_stop]]")
        self.region_zyx = []
        self.source_origin = source_origin
        for axis, size, origin, pair in zip("ZYX", reader.shape[1:], source_origin, bounds):
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(v) is not int for v in pair)):
                raise ValueError(f"{key} {axis} must be a pair of integer voxel indices")
            start, stop = pair
            if not origin <= start < stop <= origin + size:
                raise ValueError(f"{key} {axis} bounds {pair} must satisfy {origin} <= start < stop <= {origin + size}")
            self.region_zyx.append([start, stop])
        self.reader = reader
        self.shape = (reader.shape[0], *(stop - start for start, stop in self.region_zyx))
        self.voxel_size = getattr(reader, "voxel_size", None)

    @property
    def dtype(self):
        return self.reader.dtype

    def __getitem__(self, key):
        """Translate a channel and three contiguous block slices to source voxels."""
        channel, z, y, x = key
        source_slices = []
        for block, (start, stop), origin in zip((z, y, x), self.region_zyx, self.source_origin):
            lo, hi, step = block.indices(stop - start)
            if step != 1:
                raise ValueError("Inference blocks require unit-stride spatial slices")
            source_slices.append(slice(start - origin + lo, start - origin + hi))
        return self.reader[channel, *source_slices]

    def close(self):
        self.reader.close()
