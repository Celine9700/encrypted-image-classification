"""Image classifiers for trusted training and a compact polynomial student."""

import torch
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


class _DualStem(nn.Module):
    """Fuse intensities and signed gradients using channel and location gates."""

    def __init__(self, in_channels: int, width: int, stride: int):
        super().__init__()
        self.in_channels = in_channels
        dx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4
        filters = torch.stack((dx, dx.T)).unsqueeze(1).repeat(in_channels, 1, 1, 1)
        self.register_buffer("sobel", filters)
        self.appearance = _conv(in_channels, width, stride)
        self.contour = nn.Sequential(
            _conv(2 * in_channels, width, stride),
            nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(),
        )
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * width, width // 2, 1),
            nn.SiLU(),
            nn.Conv2d(width // 2, width, 1),
        )
        self.spatial = nn.Conv2d(2 * width, 1, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # Replicating border pixels prevents a spurious frame around flat inputs.
        padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gradients = F.conv2d(padded, self.sobel, groups=self.in_channels)
        color = self.appearance(x)
        edges = self.contour(gradients)
        both = torch.cat((color, edges), dim=1)
        gate = torch.sigmoid(self.channel(both) + self.spatial(both))
        return color + gate * (edges - color)


class _ResidualCNN(nn.Module):
    """Use the same residual trunk for both sides of the stem ablation."""

    def __init__(self, channels: int, classes: int, size: int, *, dual: bool):
        super().__init__()
        if channels not in (1, 3) or size < 8:
            raise ValueError("expected grayscale or RGB images at least 8x8")
        if classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.channels = channels
        self.size = size
        if size < 16:
            widths = (16, 32)
        elif size < 64:
            widths = (32, 64, 128)
        else:
            widths = (32, 64, 128, 256)
        stem = _DualStem if dual else _conv
        self.stem = stem(channels, widths[0], 2 if size >= 64 else 1)
        blocks = [_Residual(widths[0], widths[0])]
        for previous, width in zip(widths, widths[1:]):
            blocks.append(_Residual(previous, width, stride=2))
            if size >= 32:
                blocks.append(_Residual(width, width))
        self.trunk = nn.Sequential(*blocks)
        # A 2x2 grid retains coarse position even for the smallest images.
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.LayerNorm(4 * widths[-1]),
            nn.Linear(4 * widths[-1], classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check_input(x, self.channels, self.size)
        return self.head(self.trunk(self.stem(x)))


def make_model(name: str, in_channels: int, num_classes: int, image_size: int) -> nn.Module:
    """Build a model that takes normalized NCHW images and returns raw logits."""
    if name == "poly":
        return PolyCNN(in_channels, num_classes, image_size)
    if name in {"dual", "resnet"}:
        return _ResidualCNN(in_channels, num_classes, image_size, dual=name == "dual")
    raise ValueError(f"unknown model {name!r}, choose dual, resnet or poly")
