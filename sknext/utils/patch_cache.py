"""Source and conversion records for reusable training patch stores."""
import json
from pathlib import Path


MANIFEST_NAME = 'sknext_patch_manifest.json'


def patch_manifest(raw_paths, label_paths, **settings):
    """Track file identity, size and nanosecond mtime without reading image data."""
    def records(paths):
        result = []
        for item in paths:
            path = Path(item).resolve()
            stat = path.stat()
            result.append([str(path), stat.st_size, stat.st_mtime_ns])
        return result

    manifest = dict(version=1, raw=records(raw_paths),
                    labels={key: records(paths) for key, paths in label_paths.items()},
                    settings=settings)
    def json_value(value):
        # Geometry can contain NumPy arrays or scalars calculated by the workflows.
        if hasattr(value, 'tolist'):
            return value.tolist()
        raise TypeError(f'Unsupported patch setting type: {type(value).__name__}')

    # Normalize tuples/arrays so in-memory and persisted records compare equally.
    return json.loads(json.dumps(manifest, sort_keys=True, default=json_value))


def patch_store_matches(store, manifest):
    try:
        return json.loads((Path(store) / MANIFEST_NAME).read_text(encoding='utf-8')) == manifest
    except (OSError, ValueError):
        return False


def write_patch_manifest(store, manifest):
    """Publish completion only after conversion has succeeded."""
    path = Path(store) / MANIFEST_NAME
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, sort_keys=True), encoding='utf-8')
    temporary.replace(path)
