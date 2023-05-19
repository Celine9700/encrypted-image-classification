# Evaluation protocol

## Classification

The reference run uses all 1,797 eight-by-eight digit images shipped with
scikit-learn. Scale integer intensities from 0–16 to 0–255 and round once
when writing shards. Divide by 255 on read. Two stratified splits with
seed 42 give 1,257 training, 270 validation and 270 test examples. These
are random image splits. A writer-disjoint evaluation would require
additional grouping information.

Use the same train and validation split and minibatch order for all runs.
Train the dual-stream and residual networks for 12 epochs. Train the
polynomial network for 32 epochs with and without guidance from the frozen
dual-stream checkpoint. Each run restarts the seed at 42. Use batch size
64, AdamW with weight decay 0.001, initial learning rate 0.003, cosine
decay to 5% of the initial rate and gradient clipping at norm 1.

Distillation minimizes a weighted sum of supervised cross-entropy and
the KL divergence from the teacher distribution to the student. Use
temperature 2 for both distributions, multiply the divergence by the
temperature squared and give that term a weight of 0.35.

Select the first checkpoint with the highest validation accuracy. Compute
test accuracy, cross-entropy and the unweighted mean of per-class F1 scores.
The evaluation assigns zero F1 to an absent class with no predictions.
One run cannot distinguish initialization effects from consistent model
improvements. Repeat the protocol across seeds before drawing general conclusions.

## Homomorphic evaluation

Hold the distilled weights fixed. The client encrypts one test image at a
time, sends its ciphertext to the evaluator and decrypts the returned scores.
The client compares every score with its local PyTorch reference. No test
image contributes gradients. Top-one agreement measures parity between
the two implementations. Accuracy compares each against the dataset labels.

The [reference results](../results/digits.json) cover all 270 test records.
The CPU run used four PyTorch threads, one TenSEAL client thread and four
evaluator threads. Serializing the public context required about 97.4 MB
once per session. Requests and responses together averaged about 547 kB per
image. Public context creation and evaluator setup took 8.18 seconds.
Timings include no real network or cloud services. Randomized encryption,
machine load and software versions can change timings and numeric errors.

## Storage throughput

The [stream benchmark](../tools/benchmark_stream.py) generates 100,000 RGB
images of size 32×32 with a fixed random seed. The key and each generation
salt are random. The writer emits 1,024 records per full shard. Readback
shuffles shards and samples, scales pixels to floating point, reconstructs
integer intensities and checks the aggregate pixel sum and class counts.
The [recorded run](../results/stream.json) includes worker startup. It uses
local temporary storage and may benefit from filesystem caching. It measures
ingestion and readback separately from training or ciphertext evaluation.
