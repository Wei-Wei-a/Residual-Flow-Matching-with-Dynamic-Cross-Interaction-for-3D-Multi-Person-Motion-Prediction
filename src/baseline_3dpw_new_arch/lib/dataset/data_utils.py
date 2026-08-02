import os


def path_to_data(*parts):
    """Resolve a path below the explicitly configured 3DPW data root."""
    data_root = os.environ.get("DATA_ROOT")
    if not data_root:
        raise RuntimeError("DATA_ROOT is unset; launch with --data-root.")
    return os.path.join(os.path.abspath(os.path.expanduser(data_root)), *parts)
