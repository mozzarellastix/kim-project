"""A compact U-Net for binary nuclei segmentation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by normalization and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))


class UNet(nn.Module):
    """Four-level U-Net that returns one raw logit per output pixel."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.input_block = DoubleConv(in_channels, c)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.down3 = DownBlock(c * 4, c * 8)
        self.down4 = DownBlock(c * 8, c * 16)
        self.up1 = UpBlock(c * 16, c * 8, c * 8)
        self.up2 = UpBlock(c * 8, c * 4, c * 4)
        self.up3 = UpBlock(c * 4, c * 2, c * 2)
        self.up4 = UpBlock(c * 2, c, c)
        self.output = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.input_block(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        bottleneck = self.down4(x4)
        x = self.up1(bottleneck, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.output(x)


class MobileNetUNet(nn.Module):
    """U-Net decoder with a small torchvision encoder and full-resolution skip."""

    def __init__(self, pretrained_encoder: bool = False) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained_encoder else None
        self.encoder = mobilenet_v3_small(weights=weights).features
        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.full_resolution = DoubleConv(3, 16)
        self.up1 = UpBlock(576, 48, 128)
        self.up2 = UpBlock(128, 24, 64)
        self.up3 = UpBlock(64, 16, 32)
        self.up4 = UpBlock(32, 16, 16)
        self.up5 = UpBlock(16, 16, 16)
        self.output = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.input_mean) / self.input_std
        full = self.full_resolution(x)
        skips = {}
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in (0, 1, 3, 8):
                skips[index] = x
        x = self.up1(x, skips[8])
        x = self.up2(x, skips[3])
        x = self.up3(x, skips[1])
        x = self.up4(x, skips[0])
        return self.output(self.up5(x, full))


def build_model(architecture: str = "classic", base_channels: int = 32,
                pretrained_encoder: bool = False) -> nn.Module:
    if architecture == "classic":
        if pretrained_encoder:
            raise ValueError("Pretrained encoder weights require mobilenet_unet architecture")
        return UNet(base_channels=base_channels)
    if architecture == "mobilenet_unet":
        return MobileNetUNet(pretrained_encoder=pretrained_encoder)
    raise ValueError(f"Unknown architecture {architecture!r}")
