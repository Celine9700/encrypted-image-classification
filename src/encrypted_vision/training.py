"""Supervised and teacher-guided CNN training on trusted, key-bearing workers."""

import math
from dataclasses import dataclass

import torch.distributed as dist

from .data import EncryptedDataset


@dataclass(frozen=True)
class Config:
    model: str = "dual"
    epochs: int = 12
    batch_size: int = 64
    lr: float = 0.003
    seed: int = 42
    workers: int = 0
    temperature: float = 2.0
    alpha: float = 0.35

    def __post_init__(self):
        if self.epochs < 1 or self.batch_size < 1 or self.workers < 0 or self.seed < 0:
            raise ValueError("invalid epoch count, batch size, worker count or seed")
        if not math.isfinite(self.lr) or self.lr <= 0 or not 0 <= self.alpha <= 1:
            raise ValueError("expected positive learning rate and alpha in [0, 1]")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")


def _world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def _check_split(ds: EncryptedDataset, spec: dict):
    if ds.shape != (spec["in_channels"], spec["image_size"], spec["image_size"]):
        raise ValueError("dataset dimensions disagree with model input")
    if ds.num_classes != spec["num_classes"]:
        raise ValueError("dataset and model have different class counts")
