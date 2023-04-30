"""CLI for data preparation, training, evaluation and client-side prediction."""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist

from .ingest import create_key, decode, digits, folders, read_key
from .models import PolyCNN
from .training import Config, evaluate, load_model, train


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="encrypted-vision", description=__doc__)
    cli.add_argument("--threads", type=int, default=4, help="PyTorch intra-op CPU threads")
    commands = cli.add_subparsers(required=True, dest="action")
    demo = commands.add_parser("demo", help="run a reproducible comparison on sklearn digits")
    demo.add_argument("--work", type=Path, default=Path("work/demo"))
    demo.add_argument("--samples", type=int, default=3, help="encrypted test subset, 1 to 270")
    keygen = commands.add_parser("keygen", help="create a new local dataset key")
    prepare = commands.add_parser("prepare", help="encrypt image folders or bundled digits")
    prepare.add_argument("--source", type=Path, help="root containing train, val and test folders")
    prepare.add_argument("--size", type=int, default=128)
    prepare.add_argument("--channels", type=int, choices=(1, 3), default=3)
    prepare.add_argument("--decoders", type=int, default=4)
    prepare.add_argument("--shard-size", type=int, default=128)
    fit = commands.add_parser("train", help="train and select by validation accuracy")
    fit.add_argument("--model", choices=("dual", "resnet", "poly"), default="dual")
    fit.add_argument("--out", type=Path, required=True, help="new run directory")
    fit.add_argument("--epochs", type=int, default=12)
    fit.add_argument("--lr", type=float, default=0.003)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--teacher", type=Path, help="optional frozen teacher checkpoint")
    fit.add_argument("--temperature", type=float, default=2.0)
    fit.add_argument("--alpha", type=float, default=0.35)
    test = commands.add_parser("test", help="score a checkpoint on the held-out split")
    compare = commands.add_parser("compare", help="benchmark CKKS against the same poly model")
    compare.add_argument("--samples", type=int, default=3)
    predict = commands.add_parser("predict", help="classify a local image")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--encrypted", action="store_true", help="use CKKS with the poly model")
    for sub in (test, compare, predict):
        sub.add_argument("--checkpoint", type=Path, required=True)
    for sub in (keygen, prepare, fit, test, compare):
        sub.add_argument("--key-file", type=Path, required=True)
    for sub in (prepare, fit, test, compare):
        sub.add_argument("--root", required=True, help="local directory or s3://bucket/prefix")
    for sub in (fit, test):
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sub.add_argument("--batch-size", type=int, default=64)
        sub.add_argument("--workers", type=int, default=0)
    return cli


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


@torch.inference_mode()
def predict(checkpoint: Path, path: Path, encrypted: bool) -> dict:
    model, spec = load_model(checkpoint, torch.device("cpu"))
    pixels = decode(path, spec["image_size"], spec["in_channels"])
    image = torch.tensor(pixels, dtype=torch.float32).div_(255)
    if encrypted:
        from .he import Client, Evaluator

        if not isinstance(model, PolyCNN):
            raise ValueError("encrypted prediction requires a poly checkpoint")
        client = Client()
        server = Evaluator(client.public_context(), model)
        scores = client.decrypt(server.evaluate(client.encrypt(image)))
    else:
        scores = model(image.unsqueeze(0))[0]
    if not torch.isfinite(scores).all():
        raise RuntimeError("non-finite prediction")
    return {"class_index": int(scores.argmax()), "scores": scores.tolist()}


def run(args) -> dict:
    if args.action == "demo":
        return experiment(args.work, args.samples)
    if args.action == "predict":
        return predict(args.checkpoint, args.image, args.encrypted)
    if args.action == "keygen":
        create_key(args.key_file)
        return {"created": True}
    key = read_key(args.key_file)
    if args.action == "prepare":
        if args.source is None:
            return digits(args.root, key, shard_size=args.shard_size)
        return folders(
            args.source,
            args.root,
            key,
            size=args.size,
            channels=args.channels,
            workers=args.decoders,
            shard_size=args.shard_size,
        )
    if args.action == "compare":
        from .benchmark import compare

        return compare(args.root, key, args.checkpoint, args.samples)
    return _fit_or_test(args, key)


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("--threads must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and args.action not in {"train", "test"}:
        cli.error("torchrun is supported for train and test only")
    torch.set_num_threads(args.threads)
    result = run(args)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(result, indent=2, allow_nan=False))
