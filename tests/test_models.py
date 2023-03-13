import pytest
import torch
from torch.nn import functional as F

from encrypted_vision.models import PolyCNN, make_model


@pytest.mark.parametrize("name", ["dual", "resnet", "poly"])
def test_backward_on_singleton_training_batch(name):
    torch.manual_seed(101)
    model = make_model(name, 1, 10, 8)
    logits = model(torch.rand(1, 1, 8, 8))
    assert logits.shape == (1, 10)
    F.cross_entropy(logits, torch.tensor([7])).backward()
    for key, weight in model.named_parameters():
        assert weight.grad is not None, key
        assert torch.isfinite(weight.grad).all(), key
        assert weight.grad.abs().sum() > 0, key


@pytest.mark.parametrize("name", ["dual", "resnet"])
@pytest.mark.parametrize("size", [31, 64, 128])
def test_rgb_models_do_not_mix_batch_members(name, size):
    model = make_model(name, 3, 17, size).eval()
    x = torch.rand(2, 3, size, size)
    with torch.inference_mode():
        pred = model(x)
        assert pred.shape == (2, 17)
        torch.testing.assert_close(pred[:1], model(x[:1]), rtol=1e-4, atol=1e-5)


def test_sobel_filters_are_channel_local_and_preserve_constant_borders():
    stem = make_model("dual", 3, 10, 32).stem
    assert "sobel" in dict(stem.named_buffers())
    x = torch.full((1, 3, 32, 32), 0.5)
    x[:, 1, :, 10:] = 1
    gradients = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), stem.sobel, groups=3)
    expected = torch.zeros_like(gradients)
    expected[:, 2, :, 9:11] = 0.5
    torch.testing.assert_close(gradients, expected)


def test_poly_matches_channel_major_patch_evaluation():
    model = PolyCNN(1, 10, 8)
    x = torch.rand(3, 1, 8, 8)
    patches = F.unfold(x, kernel_size=3, stride=2)
    conv = model.conv.weight.flatten(1) @ patches + model.conv.bias[:, None]
    assert conv.shape == (3, 4, 9)
    hidden = conv.square().flatten(1) @ model.fc1.weight.T + model.fc1.bias
    logits = hidden.square() @ model.fc2.weight.T + model.fc2.bias
    torch.testing.assert_close(model(x), logits)


@pytest.mark.parametrize(
    "args",
    [
        ("unknown", 1, 10, 8),
        ("poly", 3, 10, 8),
        ("poly", 1, 10, 12),
        ("dual", 4, 10, 32),
        ("resnet", 3, 10, 7),
        ("poly", 1, 1, 8),
        ("resnet", 1, 1, 8),
    ],
)
def test_invalid_model_config(args):
    with pytest.raises(ValueError):
        make_model(*args)


def test_model_rejects_wrong_input_layout_or_dtype():
    model = make_model("dual", 3, 10, 32)
    with pytest.raises(ValueError, match="expected"):
        model(torch.rand(2, 32, 32, 3))
    with pytest.raises(TypeError, match="floating point"):
        model(torch.zeros(2, 3, 32, 32, dtype=torch.uint8))
