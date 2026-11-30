from typing import Literal
import numpy as np


def _reflection_indices(occupied: np.ndarray) -> np.ndarray:
    """Mirror empty planes from the nearer adjacent run of occupied planes."""
    indices = np.arange(len(occupied))
    if occupied.all():
        return indices
    edges = np.flatnonzero(np.diff(occupied, prepend=False, append=False))
    starts, stops = edges[::2], edges[1::2]  # half-open nonempty runs
    # Split each interior gap between its two faces. The lower face wins ties.
    splits = (stops[:-1] + starts[1:] + 1) // 2
    bounds = [0, *splits, len(occupied)]
    for start, stop, low, high in zip(starts, stops, bounds, bounds[1:]):
        indices[low:high] = np.pad(np.arange(start, stop),
                                   (start - low, high - stop), mode="reflect")
    return indices


def _reflect_zero_regions(channel: np.ndarray, zeros: np.ndarray) -> np.ndarray:
    """Reflect across axis-aligned empty slabs and fill other holes from real data."""
    axes = tuple(range(channel.ndim))
    maps = [_reflection_indices(~zeros.all(axis=tuple(i for i in axes if i != axis)))
            for axis in axes]
    filled = channel[np.ix_(*maps)]
    missing = filled == 0
    if missing.any():
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(zeros, return_distances=False, return_indices=True)
        filled[missing] = channel[tuple(index[missing] for index in nearest)]
    return filled


def zero_fill_policy(mode: str, percentile_scope: str = "patch") -> str:
    """Identify the preprocessing used by a resumable prediction."""
    if mode == "percentile":
        return f"uint8_uint16_nonzero_p1_per_{percentile_scope}_v1"
    if mode == "reflect":
        return "uint8_uint16_reflect_nearest_per_patch_v1"
    raise ValueError("INFER.ZERO_FILL_MODE must be 'percentile' or 'reflect'")


def inference_zero_mask(raw: np.ndarray, enabled: bool, *, per_channel: bool = False):
    """Mark missing uint8/uint16 voxels in original CZYX input coordinates."""
    if not enabled or raw.dtype.kind != "u" or raw.dtype.itemsize not in (1, 2):
        return None
    missing = raw == 0 if per_channel else ~np.any(raw, axis=0)
    return missing if missing.any() else None


def fill_inference_zeros(img: np.ndarray, mode: str = "percentile") -> np.ndarray:
    """Fill uint8/uint16 CZYX zeros independently in each channel.

    Statistics use the current inference patch/block before normalization.
    Empty channels stay zero. Float inputs and other integer types are unchanged.
    Reflection copies original voxel values and preserves dtype. Percentile fill
    returns float32 to retain fractional values. Both leave the source intact.
    """
    zero_fill_policy(mode)
    if img.dtype.kind != "u" or img.dtype.itemsize not in (1, 2):
        return img
    result = None
    for channel_index, channel in enumerate(img):
        zeros = channel == 0
        if not zeros.any() or zeros.all():
            continue
        if result is None:
            result = img.copy() if mode == "reflect" else img.astype(np.float32)
        if mode == "reflect":
            result[channel_index] = _reflect_zero_regions(channel, zeros)
        else:
            result[channel_index][zeros] = np.percentile(channel[~zeros], 1)
    return img if result is None else result


def preprocess_img(img: np.ndarray,
                   preprocess_dict:dict) -> np.ndarray:
    """Apply configured clipping and normalization independently to each channel.

    Args:
        img: CZYX or CBZYX image array; axis zero selects channels.
        preprocess_dict: Options for perc_clip, perc_clip_range, normalization,
            and norm_type.

    Returns:
        A new array with the input shape and the processed channel dtype.
    """
    assert img.ndim in (4, 5), "img must be 4D in CZYX axes or 5D in CBZYX axes."

    for i in range(img.shape[0]):
        new_img = img[i, ...].copy()
        # start percentile_clip_img
        perc_clip = preprocess_dict.get("perc_clip", False)
        perc_clip_range = preprocess_dict.get("perc_clip_range", None)
        if perc_clip and (perc_clip_range is not None):
            new_img = percentile_clip_img(new_img, perc_clip_range[0], perc_clip_range[1])
        # start normalization
        normalization = preprocess_dict.get("normalization", False)
        norm_type = preprocess_dict.get("norm_type", "zero_mean_unit_variance")
        if normalization:
            assert norm_type in ["scale_range", "zero_mean_unit_variance"], "please provcide normalization type."
            new_img = normalize_img(new_img, norm_type)
        if i==0:
            returned_img = np.zeros_like(img, dtype=new_img.dtype)
        returned_img[i, ...] = new_img
    return returned_img


def percentile_clip_img(img: np.ndarray, lower: float | int, upper: float | int ) -> np.ndarray:
    """Return img clipped to its lower and upper percentile intensities.

    lower and upper are percentages satisfying 0 <= lower < upper <= 100.
    The input array is not modified.
    """
    assert 0 <= lower <= 100, "lower must be in [0, 100]."
    assert 0 <= upper <= 100, "upper must be in [0, 100]."
    assert lower < upper, "lower must be smaller than upper."
    lower_value = np.percentile(img, lower)
    upper_value = np.percentile(img, upper)
    clipped_img = np.clip(img, lower_value, upper_value)
    return clipped_img

def normalize_img(img: np.ndarray, type: Literal["scale_range", "zero_mean_unit_variance"]) -> np.ndarray:
    """Return a float32 image normalized using the requested type.

    Args:
        img: Image whose statistics are computed over all elements.
        type: 'scale_range' for min/max scaling or 'zero_mean_unit_variance'
            for mean/std normalization. A small epsilon stabilizes division.
    """
    eps = 1e-8
    new_img = img.astype('float32')
    if type == "scale_range":
        img_min = np.min(new_img)
        img_max = np.max(new_img)
        new_img = (new_img - img_min) / (img_max - img_min + eps)
    elif type == "zero_mean_unit_variance":
        img_mean = np.mean(new_img)
        img_std = np.std(new_img)
        new_img = (new_img - img_mean) / (img_std + eps)
    return new_img


def reflect_padding_img(img: np.ndarray,
                        patch_size: tuple[int, int, int] | list[int, int, int],) -> np.ndarray:
    """Pad the high ends of spatial axes to the requested ZYX patch_size.

    Args:
        img: ZYX or CZYX array whose spatial shape does not exceed patch_size.
        patch_size: Target three-dimensional spatial shape.

    Returns:
        The original array if already the target size, otherwise a padded array.
        Uses edge padding if any padding width is one, and reflection otherwise.
    """
    assert img.ndim == 3 or img.ndim == 4, "img must be 3D in ZYX or 4D in CZYX axes."
    if img.ndim == 4: shape_ = np.array(img.shape[1:], dtype='int32')
    elif img.ndim == 3: shape_ = np.array(img.shape, dtype='int32')
    patch_ = np.array(patch_size, dtype='int32')
    assert np.all(shape_ <= np.array(patch_size)), "patch size is samller than img shape, cannot perform reflect padding."
    if np.all(shape_ == patch_): return img
    if img.ndim == 4:
        pad_width = np.zeros((4,2), dtype='int32')
        pad_width[1:, 1] = patch_ - shape_
    elif img.ndim ==  3:
        pad_width = np.zeros((3,2), dtype='int32')
        pad_width[:, 1] = patch_ - shape_
    if np.any(pad_width[:, 1]==1): pad_mode = "edge"
    else: pad_mode = "reflect"
    new_img = np.pad(img, pad_width=pad_width, mode=pad_mode)
    return new_img
