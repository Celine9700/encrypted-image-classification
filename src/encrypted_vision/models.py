"""Image classifiers for trusted training and a compact polynomial student."""

from torch import Tensor, nn
from torch.nn import functional as F


def _check_input(x: Tensor, channels: int, size: int) -> None:
    if x.ndim != 4 or x.shape[1:] != (channels, size, size):
        raise ValueError(f"expected [N, {channels}, {size}, {size}], got {tuple(x.shape)}")
    if not x.is_floating_point():
        raise TypeError("convert pixel values to floating point in [0, 1]")


class PolyCNN(nn.Module):
    """A degree-four classifier with no data-dependent operations before logits."""

    def __init__(self, in_channels: int, num_classes: int, image_size: int):
        super().__init__()
        if (in_channels, image_size) != (1, 8):
            raise ValueError("poly requires 8x8 grayscale images")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.conv = nn.Conv2d(1, 4, 3, stride=2)
        self.fc1 = nn.Linear(36, 32)
        self.fc2 = nn.Linear(32, num_classes)

        # Diversify the four filters. Small biases preserve a gradient near zero
        # and conservative dense weights keep the second square in range.
        nn.init.orthogonal_(self.conv.weight, gain=1.35)
        nn.init.constant_(self.conv.bias, 0.05)
        nn.init.xavier_uniform_(self.fc1.weight, gain=0.8)
        nn.init.constant_(self.fc1.bias, 0.05)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.7)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        _check_input(x, 1, 8)
        # The evaluator concatenates all nine positions of one channel at a time.
        features = self.conv(x).square().flatten(1)
        return self.fc2(self.fc1(features).square())


def _conv(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class _Residual(nn.Module):
    def __init__(self, channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.path = nn.Sequential(
            _conv(channels, out_channels, stride),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
        )
        self.skip = (
            nn.Identity()
            if channels == out_channels and stride == 1
            else nn.Conv2d(channels, out_channels, 1, stride=stride, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.path(x) + self.skip(x))
