"""Single-image CKKS inference for the 8x8 PolyCNN, using TenSEAL."""

import tenseal as ts
import torch

from .models import PolyCNN

# A 3x3 kernel at stride 2 gives 3x3 windows. TenSEAL pads each
# flattened 9-element kernel to the next power of two for im2col.
_WINDOWS = 9
_ENCODED_SIZE = _WINDOWS * 16


class Client:
    """Keep this object, its secret key and all decrypted outputs on the client."""

    def __init__(self) -> None:
        # TenSEAL tutorial 4 parameters. The convolution, two squares,
        # packing and two dense layers consume six multiplication levels.
        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[31] + [26] * 6 + [31],
            n_threads=1,
        )
        self._context.global_scale = 2**26
        self._context.generate_galois_keys()

    def public_context(self) -> bytes:
        """Send once per client session, including rotation and relinearization keys."""
        return self._context.serialize(save_secret_key=False)

    def encrypt(self, image: torch.Tensor) -> bytes:
        """Encrypt one preprocessed grayscale image in channel-first format."""
        if image.shape != (1, 8, 8) or image.dtype != torch.float32:
            raise ValueError("expected a float32 image of shape (1, 8, 8)")
        if not torch.isfinite(image).all():
            raise ValueError("image must contain only finite values")
        encrypted, _ = ts.im2col_encoding(self._context, image[0].tolist(), 3, 3, 2)
        return encrypted.serialize()

    def decrypt(self, result: bytes) -> torch.Tensor:
        """Return one vector of approximate class logits."""
        encrypted = ts.ckks_vector_from(self._context, result)
        return torch.tensor(encrypted.decrypt(), dtype=torch.float32)


class Evaluator:
    """Evaluate encrypted inputs with a fixed snapshot of plaintext model weights."""

    def __init__(self, public_context: bytes, model: PolyCNN) -> None:
        conv = model.conv
        if (
            conv.in_channels != 1
            or conv.kernel_size != (3, 3)
            or conv.stride != (2, 2)
            or conv.padding != (0, 0)
            or conv.dilation != (1, 1)
            or model.fc1.in_features != conv.out_channels * _WINDOWS
        ):
            raise ValueError("encrypted inference requires the 8x8 grayscale PolyCNN")

        context = ts.context_from(public_context, n_threads=4)
        if context.has_secret_key():
            raise ValueError("evaluator context must not include a secret key")
        if not (
            context.has_public_key() and context.has_galois_keys() and context.has_relin_keys()
        ):
            raise ValueError("missing public, rotation or relinearization keys")
        self._context = context
        self._filters = list(zip(conv.weight[:, 0].tolist(), conv.bias.tolist()))
        # TenSEAL multiplies a row vector on the left. PyTorch stores
        # nn.Linear weights in (outputs, inputs) order.
        self._w1 = ts.plain_tensor(model.fc1.weight.T.tolist())
        # The next matrix multiplication rotates through repeated hidden
        # vectors. Only the encrypted vector constructor repeats the bias
        # across those slots. A plain list would offset just the first copy.
        self._b1 = ts.ckks_vector(context, model.fc1.bias.tolist())
        self._w2 = ts.plain_tensor(model.fc2.weight.T.tolist())
        self._b2 = model.fc2.bias.tolist()

    def evaluate(self, request: bytes) -> bytes:
        """Evaluate one request using only homomorphic operations on the image."""
        image = ts.ckks_vector_from(self._context, request)
        if image.size() != _ENCODED_SIZE:
            raise ValueError("unexpected encoded image size")
        channels = [
            (image.conv2d_im2col(kernel, _WINDOWS) + bias).square()
            for kernel, bias in self._filters
        ]
        # Packing in filter order matches flatten(start_dim=1) in PolyCNN.
        features = ts.CKKSVector.pack_vectors(channels)
        hidden = (features.mm(self._w1) + self._b1).square()
        logits = hidden.mm(self._w2) + self._b2
        return logits.serialize()
