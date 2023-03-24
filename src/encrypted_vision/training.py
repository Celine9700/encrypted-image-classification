"""Supervised and teacher-guided CNN training on trusted, key-bearing workers."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .data import EncryptedDataset
from .models import make_model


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


def _save(payload: dict, target: Path) -> None:
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        torch.save(payload, path)
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


def load_model(path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(**state["spec"])
    model.load_state_dict(state["weights"])
    return model.to(device).eval(), state["spec"]


def objective(
    logits: Tensor, labels: Tensor, teacher_logits: Tensor | None, config: Config
) -> Tensor:
    """Return a sum. Each distributed step normalizes by its global sample count."""
    hard = F.cross_entropy(logits, labels, reduction="sum")
    if teacher_logits is None:
        return hard
    t = config.temperature
    soft = F.kl_div(
        F.log_softmax(logits / t, dim=1),
        F.softmax(teacher_logits.detach() / t, dim=1),
        reduction="sum",
    )
    return (1 - config.alpha) * hard + config.alpha * (t * t) * soft


def _loader(data: EncryptedDataset, config: Config, device: torch.device) -> DataLoader:
    return DataLoader(
        data,
        batch_size=config.batch_size,
        num_workers=config.workers,
        persistent_workers=config.workers > 0,
        pin_memory=device.type == "cuda",
    )
