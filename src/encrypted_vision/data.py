"""Authenticated encrypted shards and a rank-aware, lazy PyTorch input pipeline."""

from __future__ import annotations

import math
import os
import re
import struct
from collections.abc import Iterable

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .storage import Store

# Total rows, rows per shard, number of classes, channels, height, width.
_HEADER = struct.Struct(">QIIIII")
_LABEL = struct.Struct(">I")
_DOMAIN = b"encrypted-vision/split/v1/"
_SALT_BYTES = 32
_TAG_BYTES = 16
_MAX_SHARD_BYTES = 128 * 1024 * 1024


def _cipher(key: bytes, split: str, generation: bytes) -> AESGCM:
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("provide a 32-byte random key")
    kdf = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=generation, info=_DOMAIN + split.encode("ascii")
    )
    return AESGCM(kdf.derive(key))


def _manifest(split: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", split):
        raise ValueError("invalid split name")
    return f"{split}/manifest.bin"


def _shard(split: str, generation: bytes, index: int) -> str:
    return f"{split}/{generation.hex()}/{index:08d}.bin"


def _nonce(ordinal: int) -> bytes:
    # Every publication has a fresh key. Ordinal zero belongs to the manifest.
    return ordinal.to_bytes(12, "big")


def _row_size(shape: tuple[int, ...], shard_size: int) -> int:
    if len(shape) != 3 or shape[0] not in (1, 3) or min(shape) <= 0:
        raise ValueError("expected a nonempty CHW image with 1 or 3 channels")
    size = _LABEL.size + math.prod(shape)
    if not 1 <= size * shard_size <= _MAX_SHARD_BYTES:
        raise ValueError("shard_size must be positive and fit in 128 MiB with labels")
    return size


def write_split(
    root: str,
    split: str,
    records: Iterable[tuple[np.ndarray, int]],
    *,
    key: bytes,
    shard_size: int,
    num_classes: int,
) -> int:
    """Publish one split after all shards have been uploaded. Return the row count."""
    manifest = _manifest(split)
    if type(num_classes) is not int or not 2 <= num_classes < 2**32:
        raise ValueError("num_classes must be an integer in [2, 2**32)")
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be a positive integer")
    generation = os.urandom(_SALT_BYTES)
    cipher = _cipher(key, split, generation)
    store = Store(root)
    rows = bytearray()

    def flush(index: int) -> None:
        payload = cipher.encrypt(_nonce(index + 1), rows, _DOMAIN)
        store.put(_shard(split, generation, index), payload)
        rows.clear()

    count = 0
    shape = None
    for image, label in records:
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError("expected a uint8 NumPy image")
        if shape is None:
            shape = image.shape
            _row_size(shape, shard_size)
        if shape != image.shape:
            raise ValueError("all images in a split must have the same shape")
        if (
            isinstance(label, bool)
            or not isinstance(label, (int, np.integer))
            or not 0 <= label < num_classes
        ):
            raise ValueError("label must be an integer in [0, num_classes)")
        rows.extend(_LABEL.pack(int(label)))
        rows.extend(image.tobytes())
        count += 1
        if count % shard_size == 0:
            flush(count // shard_size - 1)

    if shape is None:
        raise ValueError("cannot publish an empty split")
    if rows:
        flush(count // shard_size)
    header = _HEADER.pack(count, shard_size, num_classes, *shape)
    store.put(manifest, generation + cipher.encrypt(_nonce(0), header, _DOMAIN))
    return count
