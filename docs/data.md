# Training on encrypted shards

The writer accepts a stream of fixed-size grayscale or RGB images and integer labels. Use the same class mapping across splits. Pixel arrays must be channel-first `uint8`. The reader yields float32 tensors in [0, 1] and integer class indices.

```python
from torch.utils.data import DataLoader
from encrypted_vision.data import EncryptedDataset, write_split

# Supply a random 32-byte dataset key through a trusted secret store.
def prepare(root, key, records):
    return write_split(root, "train", records, key=key, shard_size=512, num_classes=10)


def batches(root, key, epoch):
    images = EncryptedDataset(root, "train", key=key, shuffle=True, seed=42)
    images.set_epoch(epoch)
    return DataLoader(images, batch_size=64, num_workers=2)
```

## Publication and recovery

A root can be a local directory or an `s3://bucket/prefix` URI. For S3, install the cloud extra and grant the writer `s3:PutObject` and the reader `s3:GetObject` on the target prefix. The AWS SDK resolves credentials in each worker. Use temporary role credentials and keep the dataset key separate from storage. A bucket listing is unnecessary.

Every call to `write_split` creates a fresh generation. It encrypts each shard before writing any bytes and publishes `<split>/manifest.bin` last. Local publication uses an atomic file replacement. S3 publication uses one object PUT per encrypted shard and one for the manifest. There is no transaction across splits. Use an immutable dataset root per release and one writer per split.

An interrupted write may leave unreachable encrypted shards. Existing readers remain pinned to the generation they opened. Retain old generations until readers finish. Remove unused generations through a separate retention process. A wrong key or altered object raises an error. Stop the job and restore the affected generation from a trusted copy.

## What is protected

The writer derives an AES-256-GCM key per split and generation via [HKDF-SHA256](https://cryptography.io/en/latest/hazmat/primitives/key-derivation-functions/#hkdf), with a fresh 32-byte salt and the versioned split name as context. Each [AES-GCM](https://cryptography.io/en/latest/hazmat/primitives/aead/#cryptography.hazmat.primitives.ciphers.aead.AESGCM) invocation uses a distinct 96-bit ordinal under that key. Zero identifies the manifest. Subsequent ordinals identify shard positions.

The manifest stores a public generation salt followed by the encrypted count, shard size, class count and image shape. Shards at `<split>/<generation>/<index>.bin` hold encrypted rows. Each row contains a big-endian four-byte label followed by the raw CHW pixels. Fixed sizes let the reader bound reads before decryption. No pickled image records or plaintext cache files are involved.

The training host and its workers have the dataset key and see plaintext in memory. Protect these processes, swap, crash dumps, source images and checkpoints separately. A storage observer can see split names, sizes, object counts and access patterns. This format does not detect rollback of an entire valid generation or prevent deletion. Use a unique key per dataset and pin trusted versions outside the storage prefix when rollback matters.

## Capacity and parallelism

Each shard holds at most 128 MiB of plaintext. For 224 × 224 RGB images, 512 rows take about 73.5 MiB. Budget for both the ciphertext and plaintext during decryption, plus prefetched float batches per worker. The reader stores a shard order and at most one shard's sample order. No full image corpus is loaded.

Set the same seed and epoch on every rank before each pass. Each rank takes a disjoint stride through the shuffled shard list, then [DataLoader workers](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.IterableDataset) divide that rank's shards. Worker shuffles are deterministic per epoch and shard. Shuffle the input upstream when records arrive sorted by class because samples from different shards are not globally interleaved within a worker.

`len(dataset)` gives the local rank's sample count. `dataset.total_count` covers all ranks. Use `dataset.batch_count(batch_size, num_workers)` with `drop_last=False` to account for partial batches on each worker. With unequal shard counts or a short final shard, distributed ranks may take different numbers of steps. Ensure equal step counts or handle uneven inputs explicitly before training.
