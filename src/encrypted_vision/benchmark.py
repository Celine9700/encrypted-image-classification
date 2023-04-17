"""Compare a frozen checkpoint with the encrypted computation on identical samples."""

import math
from itertools import islice
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from .data import EncryptedDataset
from .he import Client, Evaluator
from .models import PolyCNN
from .training import load_model


@torch.inference_mode()
def compare(root: str, key: bytes, checkpoint: Path, limit: int) -> dict:
    data = EncryptedDataset(root, "test", key=key)
    model, spec = load_model(checkpoint, torch.device("cpu"))
    if not isinstance(model, PolyCNN) or data.shape != (1, 8, 8):
        raise ValueError("encrypted inference requires a poly checkpoint and 8x8 grayscale inputs")
    if data.num_classes != spec["num_classes"] or not 1 <= limit <= len(data):
        raise ValueError("check the number of classes and requested test sample count")

    start = perf_counter()
    client = Client()
    context = client.public_context()
    server = Evaluator(context, model)
    setup_seconds = perf_counter() - start
    public_bytes = len(context)
    del context
    latencies, server_times, sizes = [], [], []
    matches = plain_correct = encrypted_correct = 0
    absolute_sum = maximum = 0.0
    for image, label in islice(data, limit):
        reference = model(image.unsqueeze(0))[0]
        start = perf_counter()
        request = client.encrypt(image)
        received = perf_counter()
        response = server.evaluate(request)
        sent = perf_counter()
        logits = client.decrypt(response)
        latencies.append((perf_counter() - start) * 1000)
        server_times.append((sent - received) * 1000)
        sizes.append(len(request) + len(response))
        if logits.shape != reference.shape or not torch.isfinite(logits).all():
            raise RuntimeError("invalid decrypted logits")
        error = (logits - reference).abs()
        absolute_sum += float(error.mean())
        maximum = max(maximum, float(error.max()))
        expected, actual = int(reference.argmax()), int(logits.argmax())
        matches += int(expected == actual)
        plain_correct += int(expected == label)
        encrypted_correct += int(actual == label)
    if len(latencies) != limit:
        raise RuntimeError("test split ended before the requested number of samples")
    return {
        "samples": limit,
        "top1_matches": matches,
        "top1_agreement": matches / limit,
        "plaintext_correct": plain_correct,
        "encrypted_correct": encrypted_correct,
        "mean_absolute_logit_error": absolute_sum / limit,
        "max_absolute_logit_error": maximum,
        "setup_seconds": setup_seconds,
        "public_context_bytes": public_bytes,
        "mean_request_and_response_bytes": mean(sizes),
        "server_median_ms": median(server_times),
        "end_to_end_median_ms": median(latencies),
        "end_to_end_p95_ms": sorted(latencies)[math.ceil(limit * 0.95) - 1],
    }
