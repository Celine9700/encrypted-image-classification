"""Stream image folders or a reproducible offline dataset into encrypted splits."""

import os
import secrets
from pathlib import Path

SPLITS = ("train", "val", "test")
FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def create_key(path: Path) -> None:
    """Create once. Replacing this file would make previously written shards unreadable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(secrets.token_bytes(32))


def read_key(path: Path) -> bytes:
    with path.open("rb") as stream:
        key = stream.read(33)
    if len(key) != 32:
        raise ValueError("expected a file containing 32 raw key bytes")
    return key
