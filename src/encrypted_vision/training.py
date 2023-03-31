"""Supervised and teacher-guided CNN training on trusted, key-bearing workers."""

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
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


@torch.inference_mode()
def score(model: nn.Module, batches: DataLoader, device: torch.device) -> dict:
    """Accumulate O(classes) statistics and reduce once after the last batch."""
    model.eval()
    n_classes = batches.dataset.num_classes
    totals = torch.zeros((3, n_classes), dtype=torch.int64, device=device)
    loss = torch.zeros((), device=device, dtype=torch.float64)
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss += F.cross_entropy(logits, y, reduction="sum").double()
        pred = logits.argmax(1)
        for row, labels in enumerate((y, pred, y[pred == y])):
            totals[row] += torch.bincount(labels, minlength=n_classes)
    if _world()[1] > 1:
        dist.all_reduce(totals)
        dist.all_reduce(loss)
    actual, predicted, matched = totals.double()
    n = int(actual.sum())
    if n != batches.dataset.total_count or not torch.isfinite(loss):
        raise RuntimeError("incomplete evaluation or non-finite loss")
    f1 = 2 * matched / (actual + predicted).clamp_min(1)
    return {
        "samples": n,
        "accuracy": float(matched.sum() / n),
        "macro_f1": float(f1.mean()),
        "cross_entropy": float(loss / n),
    }


def _train_epoch(
    network: nn.Module,
    teacher: nn.Module | None,
    batches: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: Config,
    device: torch.device,
) -> dict:
    network.train()
    data = batches.dataset
    world = _world()[1]
    steps = torch.tensor(data.batch_count(config.batch_size, config.workers), device=device)
    if world > 1:
        dist.all_reduce(steps, op=dist.ReduceOp.MAX)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    start = time.perf_counter()
    iterator = iter(batches)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for _ in range(int(steps)):
        batch = next(iterator, None)
        if batch is None:
            # A short final shard can exhaust a rank early. Keep DDP collectives
            # and Adam moments aligned without giving a dummy sample any weight.
            x = torch.zeros(1, *data.shape, device=device)
            y = torch.zeros(1, dtype=torch.long, device=device)
            n = 0
        else:
            x, y = (v.to(device, non_blocking=True) for v in batch)
            n = len(y)
        count = torch.tensor(float(n), device=device)
        if world > 1:
            dist.all_reduce(count)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            with torch.no_grad():
                guidance = teacher(x).float() if teacher is not None else None
            logits = network(x)
        loss = objective(logits.float(), y, guidance, config) if n else logits.sum() * 0
        # DDP averages gradients across ranks, including those with partial batches.
        (loss * (world / count)).backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        totals[0] += loss.detach().double()
        totals[1] += n
    if world > 1:
        dist.all_reduce(totals)
    total_loss, samples = totals.tolist()
    if samples != data.total_count:
        raise RuntimeError("training did not consume every sample exactly once")
    return {
        "train_loss": total_loss / samples,
        "train_images_per_second": samples / (time.perf_counter() - start),
    }


def train(
    root: str,
    key: bytes,
    out: Path,
    config: Config,
    device: torch.device,
    *,
    teacher_path: Path | None = None,
) -> dict:
    """Select on validation accuracy. Test data is opened only by evaluate()."""
    rank, world = _world()
    params = {"key": key, "rank": rank, "world_size": world}
    data = EncryptedDataset(root, "train", shuffle=True, seed=config.seed, **params)
    val = EncryptedDataset(root, "val", **params)
    spec = dict(
        name=config.model,
        in_channels=data.shape[0],
        image_size=data.shape[1],
        num_classes=data.num_classes,
    )
    for ds in (data, val):
        _check_split(ds, spec)
    torch.manual_seed(config.seed)
    model = make_model(**spec).to(device)
    network = model
    if world > 1:
        ids = [device.index] if device.type == "cuda" else None
        network = DistributedDataParallel(model, device_ids=ids, broadcast_buffers=False)
    teacher = None
    if teacher_path:
        teacher, teacher_spec = load_model(teacher_path, device)
        _check_split(data, teacher_spec)
        teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.lr * 0.05
    )
    train_loader = _loader(data, config, device)
    val_loader = _loader(val, config, device)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    for epoch in range(config.epochs):
        data.set_epoch(epoch)
        metrics = _train_epoch(network, teacher, train_loader, optimizer, config, device)
        metrics.update(epoch=epoch + 1, lr=schedule.get_last_lr()[0])
        metrics["validation"] = score(model, val_loader, device)
        schedule.step()
        history.append(metrics)
        if rank == 0:
            print(json.dumps(metrics, allow_nan=False), flush=True)
        accuracy = metrics["validation"]["accuracy"]
        if accuracy > best:
            best = accuracy
            best_epoch = epoch + 1
            if rank == 0:
                _save(
                    {"spec": spec, "weights": model.state_dict(), "epoch": best_epoch},
                    out / "best.pt",
                )
    report = {
        "config": asdict(config),
        "teacher": teacher_spec["name"] if teacher else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_samples": data.total_count,
        "best_epoch": best_epoch,
        "best_val_accuracy": best,
        "history": history,
    }
    if rank == 0:
        (out / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if world > 1:
        dist.barrier()
    return report


def evaluate(root: str, key: bytes, checkpoint: Path, device: torch.device, config: Config) -> dict:
    rank, world = _world()
    data = EncryptedDataset(root, "test", key=key, rank=rank, world_size=world)
    model, spec = load_model(checkpoint, device)
    _check_split(data, spec)
    return score(model, _loader(data, config, device), device)
