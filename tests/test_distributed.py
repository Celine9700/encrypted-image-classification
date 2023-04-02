"""Opt in with RUN_DDP_TESTS=1 on a CPU build with Gloo transport support."""

import json
import math
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from encrypted_vision.data import EncryptedDataset, write_split
from encrypted_vision.training import Config, evaluate, train


def _worker(rank: int, root: Path, key: bytes, config: Config):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        device = torch.device("cpu")
        out = root / "run"
        report = train(str(root), key, out, config, device)
        assert report["train_samples"] == 9
        assert len(report["history"]) == 2
        for epoch in report["history"]:
            assert math.isfinite(epoch["train_loss"])
            assert epoch["validation"]["samples"] == 3
        metrics = evaluate(str(root), key, out / "best.pt", device, config)
        assert metrics["samples"] == 7
        (root / f"rank-{rank}.json").write_text(json.dumps(metrics), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.getenv("RUN_DDP_TESTS") != "1", reason="set RUN_DDP_TESTS=1 for Gloo")
def test_distributed_uneven_shards(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("PyTorch build has no Gloo backend")
    loopback = {"win32": "loopback_0", "darwin": "lo0"}.get(sys.platform, "lo")
    if sys.platform == "win32":
        # Some Windows wheels register Gloo without shipping a transport.
        try:
            dist.ProcessGroupGloo.create_device(interface=loopback)
        except RuntimeError as exc:
            if "unsupported gloo device" in str(exc):
                pytest.skip("Windows wheel lacks a Gloo transport. Run under Linux or WSL.")
            raise
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", loopback)
    key = os.urandom(32)
    config = Config(model="poly", epochs=2, batch_size=2)
    rng = np.random.default_rng(13)
    for split, count in [("train", 9), ("val", 3), ("test", 7)]:
        images = rng.integers(0, 256, size=(count, 1, 8, 8), dtype=np.uint8)
        records = ((image, i % 3) for i, image in enumerate(images))
        write_split(str(tmp_path), split, records, key=key, num_classes=3, shard_size=4)

    # One rank exhausts its training batches early and receives zero validation rows.
    ranks = [
        EncryptedDataset(
            str(tmp_path), "train", key=key, rank=rank, world_size=2, shuffle=True, seed=config.seed
        )
        for rank in range(2)
    ]
    assert ranks[0].batch_count(config.batch_size) != ranks[1].batch_count(config.batch_size)
    mp.spawn(_worker, args=(tmp_path, key, config), nprocs=2, join=True)

    # Re-evaluate the same checkpoint without sharding or distributed reductions.
    checkpoint = tmp_path / "run/best.pt"
    baseline = evaluate(str(tmp_path), key, checkpoint, torch.device("cpu"), config)
    for rank in range(2):
        result = json.loads((tmp_path / f"rank-{rank}.json").read_text(encoding="utf-8"))
        assert result == pytest.approx(baseline, rel=1e-6, abs=1e-7)
