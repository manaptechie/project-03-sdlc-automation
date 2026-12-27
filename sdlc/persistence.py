"""Atomic UTF-8 JSON writes and safe identifier paths for the single-process workbench."""
import json
import os
import re
import tempfile
from pathlib import Path
from threading import RLock

_lock = RLock()


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value):
        raise ValueError("Invalid identifier")
    return value


def _write_file(path, emit, *, newline=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     newline=newline, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            emit(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json(path, data):
    # Windows readers must close the destination before an atomic replacement.
    with _lock:
        _write_file(path, lambda stream: json.dump(data, stream, ensure_ascii=False, indent=2))


def write_text(path, text):
    with _lock:
        _write_file(path, lambda stream: stream.write(text), newline="")


def read_json(path):
    with _lock:
        return json.loads(Path(path).read_text(encoding="utf-8"))
