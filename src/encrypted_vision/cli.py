"""CLI for data preparation, training, evaluation and client-side prediction."""

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist

from .ingest import create_key, digits, read_key
from .training import Config, evaluate, train


def experiment(work: Path, samples: int) -> dict:
    """Use fresh local artifacts so a prior run cannot affect checkpoint selection."""
    from .benchmark import compare

    if not 1 <= samples <= 270:
        raise ValueError("samples must be between 1 and 270 for the digits test set")
    work.mkdir(parents=True, exist_ok=False)
    key_file = work / "digits.key"
    create_key(key_file)
    key = read_key(key_file)
    root = str(work / "shards")
    device = torch.device("cpu")
    results = {
        "dataset": "sklearn load_digits",
        "split_seed": 42,
        "split_sizes": digits(root, key),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "threads": torch.get_num_threads(),
            **{package: version(package) for package in ("torch", "tenseal", "scikit-learn")},
        },
        "models": {},
    }
    for name, epochs in (("dual", 12), ("poly", 32), ("resnet", 12), ("poly-alone", 32)):
        cfg = Config(model=name.split("-")[0], epochs=epochs)
        teacher = work / "dual" / "best.pt" if name == "poly" else None
        run = train(root, key, work / name, cfg, device, teacher_path=teacher)
        run.pop("history")
        run["test"] = evaluate(root, key, work / name / "best.pt", device, cfg)
        results["models"][name] = run
    results["encrypted"] = compare(root, key, work / "poly" / "best.pt", samples)
    (work / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return results


def _fit_or_test(args, key: bytes) -> dict:
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        shared = dict(batch_size=args.batch_size, workers=args.workers)
        if args.action == "test":
            return evaluate(args.root, key, args.checkpoint, device, Config(**shared))
        cfg = Config(
            model=args.model,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            temperature=args.temperature,
            alpha=args.alpha,
            **shared,
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        if dist.is_initialized():
            dist.barrier()
        result = train(args.root, key, args.out, cfg, device, teacher_path=args.teacher)
        result.pop("history")
        return result
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
