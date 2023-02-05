"""Split integrity, snapshot publication and DataLoader integration tests."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from cryptography.exceptions import InvalidTag
from torch.utils.data import DataLoader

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


def test_authentication_and_order(tmp_path, key):
    ds = publish(tmp_path, key)
    with pytest.raises(InvalidTag):
        EncryptedDataset(tmp_path, "train", key=os.urandom(32))
    manifest = tmp_path / "train/manifest.bin"
    other = tmp_path / "other"
    other.mkdir()
    (other / "manifest.bin").write_bytes(manifest.read_bytes())
    with pytest.raises(InvalidTag):
        EncryptedDataset(tmp_path, "other", key=key)

    first, second, *_ = sorted((tmp_path / "train").glob("*/*.bin"))
    first.write_bytes(second.read_bytes())
    with pytest.raises(InvalidTag):
        next(iter(ds))
    first.write_bytes(b"short")
    with pytest.raises(ValueError, match="length"):
        next(iter(ds))
    damaged = bytearray(manifest.read_bytes())
    damaged[-1] ^= 1
    manifest.write_bytes(damaged)
    with pytest.raises(InvalidTag):
        EncryptedDataset(tmp_path, "train", key=key)


@pytest.mark.parametrize("split", ["../test", "a/b", r"x\y", "", "/root", "a:b"])
def test_invalid_split(tmp_path, key, split):
    with pytest.raises(ValueError, match="split"):
        publish(tmp_path, key, split)
    assert not list(tmp_path.iterdir())


def test_validate_records_before_publication(tmp_path, key):
    def attempt(source, **kwargs):
        params = dict(key=key, num_classes=32, shard_size=4)
        params.update(kwargs)
        with pytest.raises(ValueError):
            write_split(tmp_path, "train", source, **params)
        assert not (tmp_path / "train/manifest.bin").exists()

    attempt([])
    attempt(records(3), shard_size=0)
    attempt(records(3), key=b"short")
    attempt(records(3), num_classes=2)
    attempt([(np.zeros((1, 1, 1)), 1)])
    attempt([(np.zeros((1, 1, 1), dtype=np.uint8), -1)])
    attempt([(np.zeros((1, 0, 1), dtype=np.uint8), 0)])
    attempt([*records(1), (np.zeros((1, 1, 1), dtype=np.uint8), 1)])


def test_deterministic_rank_sharding(tmp_path, key):
    publish(tmp_path, key, n=19)
    datasets = [
        EncryptedDataset(tmp_path, "train", key=key, rank=rank, world_size=3, seed=6, shuffle=True)
        for rank in range(3)
    ]

    def collect(epoch):
        result = []
        for ds in datasets:
            ds.set_epoch(epoch)
            labels = [int(label) for _, label in ds]
            assert len(ds) == len(labels)
            assert ds.batch_count(3) == len(list(DataLoader(ds, batch_size=3)))
            result.extend(labels)
        assert sorted(result) == list(range(19))
        return result

    assert collect(0) == collect(0)
    assert collect(0) != collect(1)


def test_persistent_worker_epoch_and_batch_count(tmp_path, key):
    publish(tmp_path, key)
    ds = EncryptedDataset(tmp_path, "train", key=key, seed=1234, shuffle=True)
    loader = DataLoader(ds, num_workers=2, persistent_workers=True, batch_size=4)

    def collect(epoch):
        ds.set_epoch(epoch)
        batches = [labels.tolist() for _, labels in loader]
        assert len(batches) == ds.batch_count(4, 2)
        result = [label for labels in batches for label in labels]
        assert sorted(result) == list(range(17))
        return result

    first = collect(0)
    assert first != collect(1)
    assert first == collect(0)


def test_s3_roundtrip_and_truncation(key):
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    with moto.mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        bucket = "encrypted-vision-test"
        client.create_bucket(Bucket=bucket)
        ds = publish(f"s3://{bucket}/unit/test", key)
        assert [label for _, label in ds] == list(range(17))
        objects = client.list_objects_v2(Bucket=bucket)["Contents"]
        assert len(objects) == ds.num_shards + 1
        assert all(obj["Key"].startswith("unit/test/train/") for obj in objects)
        first = next(obj["Key"] for obj in objects if Path(obj["Key"]).name == "00000000.bin")
        client.put_object(Bucket=bucket, Key=first, Body=b"")
        with pytest.raises(ValueError, match="length"):
            next(iter(ds))
