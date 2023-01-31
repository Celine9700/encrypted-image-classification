"""Authenticated encrypted shards and a rank-aware, lazy PyTorch input pipeline."""

from __future__ import annotations

import math
import os
import re
import struct
from collections.abc import Iterable, Iterator

import numpy as np
import torch
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from torch.utils.data import IterableDataset, get_worker_info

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


class EncryptedDataset(IterableDataset):
    """Read a fixed generation. Each rank and worker receives disjoint shards."""

    def __init__(
        self,
        root: str,
        split: str,
        *,
        key: bytes,
        shuffle: bool = False,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        super().__init__()
        if not 0 <= rank < world_size:
            raise ValueError("expected 0 <= rank < world_size")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        manifest = _manifest(split)
        self.root, self.split = os.fspath(root), split
        self.rank, self.world_size = rank, world_size
        self.shuffle, self.seed = shuffle, seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        blob = Store(root).get(manifest, _SALT_BYTES + _HEADER.size + _TAG_BYTES)
        self._generation = blob[:_SALT_BYTES]
        self._key = key
        cipher = _cipher(key, split, self._generation)
        header = cipher.decrypt(_nonce(0), blob[_SALT_BYTES:], _DOMAIN)
        self.total_count, self.shard_size, self.num_classes, c, h, w = _HEADER.unpack(header)
        self.shape = (c, h, w)
        self._row_size = _row_size(self.shape, self.shard_size)
        self.num_shards = (self.total_count + self.shard_size - 1) // self.shard_size

    def set_epoch(self, epoch: int) -> None:
        """Call before creating the next iterator, including with persistent workers."""
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self._epoch.fill_(epoch)

    def shard_indices(self) -> list[int]:
        order = np.arange(self.num_shards)
        if self.shuffle:
            # All workers generate the same order before partitioning.
            np.random.default_rng([self.seed, int(self._epoch)]).shuffle(order)
        return order[self.rank :: self.world_size].tolist()

    def shard_count(self, index: int) -> int:
        """Return the row count for one global shard index."""
        if not 0 <= index < self.num_shards:
            raise IndexError(index)
        return min(self.shard_size, self.total_count - index * self.shard_size)

    def __len__(self) -> int:
        return sum(self.shard_count(i) for i in self.shard_indices())

    def batch_count(self, batch_size: int, num_workers: int = 0) -> int:
        """Number of DataLoader batches on this rank with drop_last=False."""
        if batch_size < 1 or num_workers < 0:
            raise ValueError("invalid batch size or worker count")
        sizes = [0] * max(1, num_workers)
        for offset, index in enumerate(self.shard_indices()):
            sizes[offset % len(sizes)] += self.shard_count(index)
        return sum((size + batch_size - 1) // batch_size for size in sizes)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, int]]:
        worker = get_worker_info()
        indices = self.shard_indices()
        if worker is not None:
            indices = indices[worker.id :: worker.num_workers]
        store = Store(self.root)
        cipher = _cipher(self._key, self.split, self._generation)
        for index in indices:
            n = self.shard_count(index)
            name = _shard(self.split, self._generation, index)
            payload = store.get(name, self._row_size * n + _TAG_BYTES)
            rows = cipher.decrypt(_nonce(index + 1), payload, _DOMAIN)
            del payload
            order = np.arange(n)
            if self.shuffle:
                np.random.default_rng([self.seed, int(self._epoch), index + 1]).shuffle(order)
            for row in order:
                start = int(row) * self._row_size
                (label,) = _LABEL.unpack_from(rows, start)
                pixels = np.frombuffer(
                    rows,
                    dtype=np.uint8,
                    count=self._row_size - _LABEL.size,
                    offset=start + _LABEL.size,
                )
                # Copy only this sample. Buffered batches must not retain whole shards.
                tensor = torch.tensor(pixels.reshape(self.shape), dtype=torch.float32)
                yield tensor.div_(255.0), label
            del rows, pixels
