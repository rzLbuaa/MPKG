"""Strict local interchange and atomic experiment checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value)}")


def pack(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_native
    )


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path, optional=False):
    if optional and not path.exists():
        return
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("expected an object")
                yield obj
            except ValueError as exc:
                raise ValueError(f"{path.name}:{i}: {exc}") from exc


def atomic(path: Path, parts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        try:
            stream.writelines(parts)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            os.unlink(stream.name)
            raise
    os.replace(stream.name, path)


def dump(path, obj):
    atomic(path, (pack(obj), "\n"))


def save_rows(path, records):
    atomic(path, (pack(obj) + "\n" for obj in records))


def fingerprint(data: Path, config: dict):
    """Bind cached requests to inputs. Grading files are kept outside the input tree."""
    digest = hashlib.sha256(pack(config).encode())
    for path in sorted(p for p in data.rglob("*") if p.is_file()):
        digest.update(pack(path.relative_to(data).as_posix()).encode())
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()
