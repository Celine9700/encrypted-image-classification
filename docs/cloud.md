# Running an image workload

## Prepare a versioned dataset

A trusted preprocessing job reads a mounted image corpus. Every split needs
the same class folders. Sort names lexicographically to map class indices
back to labels. Retain the mapping in the trusted environment. Reusing a
checkpoint with another vocabulary of the same length can silently produce
incorrect labels. Split by subject or acquisition group before ingestion if
two images can represent the same subject.

```text
images/
  train/
    class_a/...
    class_b/...
  val/
    class_a/...
    class_b/...
  test/
    class_a/...
    class_b/...
```

Use a different destination prefix for each dataset release. The example
uses the AWS SDK credential chain and a file containing 32 random bytes.
Supply the file to each authorized process through a secret mount. Store it
separately from the dataset, checkpoints and container image. For local
experiments, `encrypted-vision keygen --key-file work/data.key` creates a
fresh key and refuses to overwrite an existing one.

```bash
uv sync --locked --extra cloud
source .venv/bin/activate
ROOT=s3://example-bucket/images/v001
KEY=/run/secrets/image-key
encrypted-vision prepare --source /mnt/images --root "$ROOT" --key-file "$KEY" \
  --size 128 --channels 3 --shard-size 512 --decoders 8
```

Image processing applies EXIF orientation, converts to RGB or grayscale and
resizes with black padding to preserve aspect ratio. Each decoder can queue
up to two images on average. The writer interleaves labels, authenticates
the encrypted records and uploads a split manifest last. Review
[shard sizing and recovery](data.md) before choosing concurrency.

## Run workers

A single CPU worker needs no process launcher. The Linux example below uses
two CPU ranks and two loader workers per rank. Run the commands from a
directory where the training process can create a new output folder.

```bash
torchrun --standalone --nproc-per-node=2 -m encrypted_vision --threads 2 train \
  --root "$ROOT" --key-file "$KEY" --out runs/dual-v001 --model dual \
  --epochs 30 --workers 2 --batch-size 64
encrypted-vision test --root "$ROOT" --key-file "$KEY" \
  --checkpoint runs/dual-v001/best.pt --workers 2
encrypted-vision predict --checkpoint runs/dual-v001/best.pt --image /mnt/query.png
```

The locked environment targets CPUs. For CUDA use a separate virtual
environment with a compatible PyTorch 2.9.1 CUDA build and install
`pip install -e ".[cloud]"`. Specify `--device cuda` on the training command.
Use one process per GPU on Linux with NCCL. CUDA automatically uses BF16
autocast when available. The CPU path uses full precision. The Windows
CPU wheel tested here lacked a working Gloo transport. Use WSL or Linux
for distributed training.

Each rank opens a fixed dataset generation, takes disjoint shards and
shuffles its portion deterministically per epoch. Keep the prefix immutable
throughout a run so all ranks open the same generation. An all-reduce
determines the number of real examples for each optimizer update. Ranks
that run out of batches contribute zero gradient while remaining synchronized.
Validation aggregates class counts before calculating macro F1. Only rank
zero writes the selected weights and per-epoch metrics. Use a shared
output volume if another node will read the checkpoint.

## Container option

The Docker build context excludes datasets, logs, checkpoints and key files.
Run as an unprivileged user. Mount the input read-only and make the output
volume writable by that user. A local smoke run needs no cloud credentials.

```bash
docker build -t encrypted-vision:cpu .
docker run --rm --shm-size=1g encrypted-vision:cpu demo --work /output/smoke --samples 1
```

For scheduled jobs, mount a persistent output volume, a separate read-only
secret file and the input dataset. Grant the writer permission to put
objects only under the release prefix and the training role permission
to fetch those objects. Verify the image provenance and access policies
before using sensitive material. The test suite exercises S3 using Moto.
The reference experiment uses local storage and does not provision cloud resources.
