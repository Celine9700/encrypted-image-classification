# Encrypted inference with TenSEAL

The client sends an encrypted image to a CPU evaluator that knows the trained
weights. The evaluator returns encrypted class scores. The secret key stays on
the client, which decrypts the scores and chooses a class.

## One session, multiple images

This local example uses random weights to check the interface. Load trained
weights before creating the evaluator for meaningful predictions.

```python
import torch

from encrypted_vision.he import Client, Evaluator
from encrypted_vision.models import PolyCNN

model = PolyCNN(1, 10, 8).eval()
client = Client()
server = Evaluator(client.public_context(), model)

for image in torch.rand(2, 1, 8, 8):
    request = client.encrypt(image)
    response = server.evaluate(request)
    logits = client.decrypt(response)
    print(logits.argmax().item())
```

Use the same preprocessing as training, with one float32 grayscale image in
`[0, 1]` and shape `(1, 8, 8)` per request. The public context and both
messages are bytes. Send the context once per session. Its evaluation keys
occupy about 97 MB on the tested build. A new client generates a new key pair
and requires a new evaluator.

## How the forward pass works

The client arranges the nine overlapping 3×3 windows using stride 2 and
encrypts them together. The server applies four convolution filters, adds
their biases and squares each result. Packing the four channels in order
reproduces the 36 features of PyTorch's flatten operation. A 32-unit dense
layer, a second square and the final dense layer produce one score per class.
The evaluator encodes the hidden bias with the public key so that it repeats
across the slots used by the last matrix multiplication.

The implementation uses the CKKS parameters from
[TenSEAL tutorial 4](https://github.com/OpenMined/TenSEAL/blob/main/tutorials/Tutorial%204%20-%20Encrypted%20Convolution%20on%20MNIST.ipynb).
The polynomial modulus degree is 8192, the scale is 2²⁶ and the coefficient
modulus bit sizes are `[31, 26, 26, 26, 26, 26, 26, 31]`. CKKS arithmetic
is approximate. Large activations can exceed the available range, and close
scores can swap order. Compare logits and predictions against PyTorch on
representative examples whenever the weights or preprocessing change.

## Scope

The example assumes an evaluator that follows the protocol. Run the client
and evaluator in separate trust domains for isolation. The caller must
authenticate the endpoints and transport, validate message origins and
keep decrypted results local. The example provides no proof of correct
execution, model confidentiality or protection for request size and timing.
Training and preprocessing require access to plaintext. Only the 8×8
polynomial network supports encrypted evaluation.

Run `python -m pytest tests/test_he.py` to check key separation and numerical
agreement over multiple requests.
