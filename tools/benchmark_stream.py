"""Exercise encrypted shard I/O and the loader without training on synthetic images."""

import argparse
import json
import secrets
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from encrypted_vision.data import EncryptedDataset, write_split


def measure(rows: int, shard_size: int, workers: int) -> dict:
    if rows <= 0 or workers < 0:
        raise ValueError("rows must be positive and workers nonnegative")
    shape = (3, 32, 32)
    key = secrets.token_bytes(32)
    source = np.random.default_rng(42)
    expected = np.zeros(10, dtype=np.int64)
    expected_sum = 0

    def records():
        nonlocal expected_sum
        for idx in range(rows):
            image = source.integers(256, size=shape, dtype=np.uint8)
            label = idx % 10
            expected[label] += 1
            expected_sum += int(image.sum())
            yield image, label

    with tempfile.TemporaryDirectory(prefix="encrypted-stream-") as root:
        start = time.perf_counter()
        write_split(root, "train", records(), key=key, shard_size=shard_size, num_classes=10)
        write_seconds = time.perf_counter() - start
        stored = sum(p.stat().st_size for p in Path(root).rglob("*.bin"))
        start = time.perf_counter()
        stream = EncryptedDataset(root, "train", key=key, shuffle=True, seed=23)
        counts = torch.zeros(10, dtype=torch.long)
        checksum = 0
        for images, labels in DataLoader(stream, batch_size=128, num_workers=workers):
            counts += torch.bincount(labels, minlength=10)
            checksum += int(images.mul_(255).round_().sum(dtype=torch.int64))
        read_seconds = time.perf_counter() - start
        if not np.array_equal(counts.numpy(), expected) or checksum != expected_sum:
            raise RuntimeError("pixel sum or class counts changed in transit")
    return {
        "data": "synthetic uint8 RGB, local temporary storage",
        "rows": rows,
        "shape": list(shape),
        "workers": workers,
        "shards": stream.num_shards,
        "shard_size": shard_size,
        "stored_bytes": stored,
        "max_plaintext_bytes_per_shard": min(rows, shard_size) * (4 + int(np.prod(shape))),
        "generate_and_write_rows_per_second": rows / write_seconds,
        "read_and_verify_rows_per_second": rows / read_seconds,
        "verified_pixel_sum": checksum,
        "verified_class_counts": counts.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(measure(args.rows, args.shard_size, args.workers), indent=2))
