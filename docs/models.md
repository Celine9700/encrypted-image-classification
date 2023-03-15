# Choosing a classifier

Use `resnet` to establish a baseline. Switch to `dual` to test how much local
gradients help on the same data split. Both models need decoded pixels on a
trusted worker. Only `poly` has a corresponding encrypted evaluation path.
Training uses floating-point pixels in all three cases.

| Model | Grayscale 8×8 | RGB 32×32 | RGB 128×128 |
| --- | ---: | ---: | ---: |
| `resnet` | 20,858 | 682,538 | 2,787,882 |
| `dual` | 22,306 | 687,866 | 2,793,210 |
| `poly` | 1,554 | Unsupported | Unsupported |

Counts include all trainable parameters for ten classes. Inputs have shape
`[batch, channels, height, width]` with square images and values in [0, 1].
Each model returns raw class logits. Apply softmax only when probabilities
are needed.

## Comparing the residual models

Both trunks use residual blocks with two 3×3 convolutions. Strided blocks
double the channel count while reducing spatial resolution. Group normalization
works with uneven final batches and avoids synchronizing batch statistics
between workers. The head averages features over a 2×2 grid to retain coarse
position, then applies layer normalization and a linear classifier.

The baseline uses one learned 3×3 stem. The dual model computes two feature maps
at the same resolution.

1. The appearance branch learns local patterns directly from pixel values.
2. The contour branch starts with signed horizontal and vertical Sobel responses
   for each input channel. A 3×3 convolution mixes orientations and channels.
   A depthwise 5×5 convolution captures broader structure before a pointwise
   convolution mixes channels again.

The gate combines a global score for each channel with a local score for each
spatial position. A sigmoid maps their sum to a weight between zero and one.
Each output interpolates between appearance and contour features. Gradients and
gating add cost. Compare throughput and macro F1 at equal image sizes, data
splits, seeds and training budgets before selecting a model.

## Polynomial student

| Step | Output per image |
| --- | --- |
| Grayscale input | 1 × 8 × 8 |
| Four 3×3 filters, stride 2, no padding | 4 × 3 × 3 |
| Square and flatten in channel order | 36 |
| Dense layer followed by a square | 32 |
| Dense layer | One score per class |

The two squares give a polynomial of degree at most four. All affine layers use
biases. The valid stride-two convolution covers the first seven rows and columns.
This is a deliberate trade-off in the compact demonstration. Keep preprocessing
and patch order identical on both paths. A mismatch can produce plausible scores
for the wrong image. The patch-equivalence test in
[`test_models.py`](../tests/test_models.py) checks that ordering independently
of the encrypted evaluator.

Squared activations can amplify outliers. Check input normalization and gradient
norms if training becomes unstable. For encrypted evaluation, compare the raw
scores with the same checkpoint in PyTorch and inspect top-two margins when
predicted labels disagree.
