# Large-Scale Encrypted Image Classification

**McMaster University** · Original project supervised by Dr. Wenbo He

This reconstruction explores how to train a classifier on images stored in
the cloud and run predictions on encrypted inputs. The [project background](docs/project.md)
explains how the design draws on Dr. He’s [CryptoEyes research](https://experts.mcmaster.ca/scholarly-works/2088722).

The system has two privacy boundaries. Training jobs decrypt authenticated
shards in memory on approved workers. At inference time, a compact CNN
can evaluate an encrypted image while the client retains the secret key.

```mermaid
flowchart LR
  subgraph Training["Trusted training environment"]
    A["Image folders"] --> B["Decode and pad"]
    C["Authenticate and decrypt"] --> D["Dual-stream CNN"]
    C --> E["Polynomial CNN"]
    D -->|Soft targets| E
  end
  B -->|Encrypted shards| S[("S3 or disk")]
  S --> C
  E -->|Weights| F["Public-key evaluator"]
  H["Client"] -->|Encrypted patches| F
  F -->|Encrypted scores| H
```

## Run the experiment

Use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). The locked CPU
environment includes the digits dataset. After dependency installation,
the experiment needs no downloads or cloud account.

```bash
uv sync --locked --extra cloud --extra test
uv run --no-sync encrypted-vision demo --work work/demo --samples 3
```

The demo trains four configurations and compares three encrypted predictions.
For the full 270-image comparison, reuse the model from the first run.

```bash
uv run --no-sync encrypted-vision compare --root work/demo/shards --key-file work/demo/digits.key --checkpoint work/demo/poly/best.pt --samples 270
```

The demo writes a local key, encrypted shards, validation histories, selected
checkpoints and a JSON report under the new work directory. Choose a fresh
directory for a new training run. Keep key files and checkpoints private.
For individual inputs, use a bright digit on a dark background.

```bash
uv run --no-sync encrypted-vision predict --image digit.png --checkpoint work/demo/poly/best.pt --encrypted
```

## Results

On the [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html),
the dual-stream CNN made six fewer errors than the residual baseline.
Training the smaller model with the teacher's scores corrected five more
predictions in aggregate than training it on labels alone.

| Model | Parameters | Correct on 270 images | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Residual baseline | 20,858 | 262 | 97.04% | 0.9707 |
| Dual-stream teacher | 22,306 | 268 | 99.26% | 0.9924 |
| Polynomial CNN trained on labels | 1,554 | 255 | 94.44% | 0.9444 |
| Polynomial CNN with distillation | 1,554 | 260 | 96.30% | 0.9628 |

**Encrypted inference** produced the same top prediction as the distilled
PyTorch model on all 270 test images. Both predicted 260 labels correctly.
The mean absolute difference between their logits was 0.1883. The client
and evaluator ran locally in one process, with a median round trip of 724 ms
per image and a 95th percentile of 1,067 ms. These figures exclude initial
key setup, storage reads and network transit.

Only the 8×8 grayscale polynomial CNN runs on ciphertext. The larger residual
networks process grayscale or RGB images on trusted workers. This single
seed experiment measures a small classification task. It cannot establish
accuracy on a new image domain or large-scale encrypted inference capacity.

[Run metrics](results/digits.json) · [Learning curves by epoch](results/epochs.json) · [Evaluation protocol](docs/evaluation.md)

## Larger workloads

The folder importer accepts train, validation and test directories. It uses
parallel decoding, bounded queues, authenticated encryption and local or S3
storage. The distributed loader assigns disjoint shards to workers. In a
separate [storage test](results/stream.json), two local loader workers read
and checked **100,000 synthetic RGB images** across 98 shards. The measured
rate was 10,280 images per second, including the verification pass.

```bash
uv run --no-sync python tools/benchmark_stream.py --rows 100000 --workers 2
```

[Cloud setup and distributed training](docs/cloud.md) · [Data format](docs/data.md) · [Model architecture](docs/models.md) · [Encrypted inference](docs/inference.md)

## Verification

```bash
uv run --no-sync pytest -q
uv run --no-sync ruff check src tests tools
uv run --no-sync ruff format --check src tests tools
```

On Linux, run `RUN_DDP_TESTS=1 uv run --no-sync pytest -q` to include the
two-rank CPU test. It compares distributed and single-process metrics on
uneven shards. S3 tests use Moto in memory. No real AWS credentials are
needed. The [workflow](.github/workflows/test.yml) runs the checks on Linux.
