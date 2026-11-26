import json
import os
import tempfile

VERSION = 1


def load(path):
    """Return (settings, warning). settings is None when there is no usable file."""
    if not path or not os.path.isfile(path):
        return None, ""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        return None, f"cannot read {path}: {e}"
    if not isinstance(data, dict) or data.get("version") != VERSION:
        return None, f"{path} is not a settings file of this version"
    return data, ""


def save(path, data):
    # write a temp file and rename it, so a power cut never leaves a half written file
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".settings-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({**data, "version": VERSION}, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    dir_fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def reset(path):
    # factory reset: keep the last saved settings as <file>.bak
    if path and os.path.isfile(path):
        os.replace(path, path + ".bak")
