"""Stream image folders or a reproducible offline dataset into encrypted splits."""

import os
import secrets
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .data import write_split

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


def digits(root: str, key: bytes, *, shard_size: int = 128, seed: int = 42) -> dict[str, int]:
    """Use the same stratified partitions across all architectures and shard layouts."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    images, targets = load_digits(return_X_y=True)
    pixels = np.rint(images.reshape(-1, 1, 8, 8) * (255 / 16)).astype(np.uint8)
    train, holdout = train_test_split(
        np.arange(len(pixels)), test_size=0.30, random_state=seed, stratify=targets
    )
    val, test = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=targets[holdout]
    )
    result = {}
    for split, indices in zip(SPLITS, (train, val, test), strict=True):
        records = ((pixels[i], int(targets[i])) for i in indices)
        result[split] = write_split(
            root, split, records, key=key, shard_size=shard_size, num_classes=10
        )
    return result


def decode(path: Path, size: int, channels: int) -> np.ndarray:
    if channels not in (1, 3) or not 8 <= size <= 2048:
        raise ValueError("expected 1 or 3 channels and an image size between 8 and 2048")
    with Image.open(path) as source:
        if source.width * source.height > 32_000_000:
            raise ValueError(f"image exceeds the 32 MP decode limit: {path.name}")
        image = ImageOps.exif_transpose(source).convert("L" if channels == 1 else "RGB")
        image = ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(array[None] if channels == 1 else array.transpose(2, 0, 1))


def _paths(folder: Path) -> Iterator[Path]:
    for directory, subdirs, names in os.walk(folder, followlinks=False, onerror=_fail):
        subdirs.sort()
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix.lower() in FORMATS and not path.is_symlink() and path.is_file():
                yield path


def _fail(error: OSError):
    raise error


def _interleaved(folder: Path, classes: list[str]) -> Iterator[tuple[Path, int]]:
    # Interleave labels so early shards do not contain just one class.
    active = deque((i, _paths(folder / name)) for i, name in enumerate(classes))
    seen = set()
    while active:
        index, paths = active.popleft()
        path = next(paths, None)
        if path is None:
            if index not in seen:
                raise ValueError(f"no supported images in {folder / classes[index]}")
            continue
        yield path, index
        active.append((index, paths))
        seen.add(index)
