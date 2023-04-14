import pytest
import tenseal as ts
import torch

from encrypted_vision.he import Client, Evaluator
from encrypted_vision.models import PolyCNN


@pytest.fixture(scope="module")
def client():
    return Client()


def test_public_evaluator_matches_torch_across_requests(client):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        model = PolyCNN(1, 10, 8).eval()
        images = torch.rand(3, 1, 8, 8)

    server = Evaluator(client.public_context(), model)
    assert server._context.is_public()
    assert not server._context.has_secret_key()
    with torch.no_grad():
        reference = model(images)
    for image, expected in zip(images, reference):
        request = client.encrypt(image)
        assert isinstance(request, bytes)
        with pytest.raises(ValueError, match="secret[_ ]key"):
            ts.ckks_vector_from(server._context, request).decrypt()
        result = server.evaluate(request)
        assert isinstance(result, bytes)
        actual = client.decrypt(result)
        # CKKS is approximate. Compare every logit, including the low scores.
        torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.006)
        assert actual.argmax() == expected.argmax()
    with pytest.raises(ValueError, match="encoded image size"):
        server.evaluate(result)


def test_reject_secret_key_on_server():
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[31] + [26] * 6 + [31],
        n_threads=1,
    )
    with pytest.raises(ValueError, match="secret key"):
        Evaluator(context.serialize(save_secret_key=True), PolyCNN(1, 10, 8))


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(8, 8),
        torch.zeros(1, 8, 8, dtype=torch.uint8),
        torch.full((1, 8, 8), float("nan")),
    ],
)
def test_reject_invalid_image(client, image):
    with pytest.raises(ValueError):
        client.encrypt(image)
