"""Split integrity, snapshot publication and DataLoader integration tests."""

import os

import numpy as np
import pytest
import torch

from encrypted_vision.data import EncryptedDataset, write_split


@pytest.fixture
def key():
    return os.urandom(32)


def records(n):
    for i in range(n):
        yield np.full((3, 5, 7), i, dtype=np.uint8), i


def publish(root, key, split="train", n=17):
    result = write_split(root, split, records(n), key=key, shard_size=4, num_classes=32)
    assert result == n
    return EncryptedDataset(root, split, key=key)


def test_shape_and_roundtrip(tmp_path, key):
    ds = publish(tmp_path, key)
    assert ds.shape == (3, 5, 7)
    assert ds.num_classes == 32
    assert ds.shard_size == 4 and ds.num_shards == 5
    assert ds.total_count == len(ds) == 17
    for i, (image, label) in enumerate(ds):
        assert image.dtype == torch.float32
        torch.testing.assert_close(image, torch.full(ds.shape, i / 255))
        assert label == i
    assert [label for _, label in ds] == list(range(17))


def test_generation_snapshot_and_failed_write(tmp_path, key):
    old = publish(tmp_path, key, n=8)
    old_manifest = (tmp_path / "train/manifest.bin").read_bytes()
    new = publish(tmp_path, key, n=5)
    assert old_manifest != (tmp_path / "train/manifest.bin").read_bytes()

    def broken_producer():
        yield from records(7)
        raise RuntimeError("source interrupted")

    with pytest.raises(RuntimeError, match="source interrupted"):
        write_split(tmp_path, "train", broken_producer(), key=key, shard_size=4, num_classes=32)
    assert len(list(old)) == 8
    assert len(list(new)) == 5
    assert len(list(EncryptedDataset(tmp_path, "train", key=key))) == 5
    copies = list((tmp_path / "train").glob("*/00000000.bin"))
    assert len(copies) == 3
    assert len({p.read_bytes() for p in copies}) == 3
