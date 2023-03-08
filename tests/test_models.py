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


def test_poly_matches_channel_major_patch_evaluation():
    model = PolyCNN(1, 10, 8)
    x = torch.rand(3, 1, 8, 8)
    patches = F.unfold(x, kernel_size=3, stride=2)
    conv = model.conv.weight.flatten(1) @ patches + model.conv.bias[:, None]
    assert conv.shape == (3, 4, 9)
    hidden = conv.square().flatten(1) @ model.fc1.weight.T + model.fc1.bias
    logits = hidden.square() @ model.fc2.weight.T + model.fc2.bias
    torch.testing.assert_close(model(x), logits)
