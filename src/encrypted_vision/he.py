"""Single-image CKKS inference for the 8x8 PolyCNN, using TenSEAL."""

import tenseal as ts
import torch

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
