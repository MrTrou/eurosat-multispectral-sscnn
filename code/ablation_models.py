#!/usr/bin/env python3
"""Comparative model architectures for EuroSAT 13-band multispectral classification.

1. Baseline2DCNN: 2D CNN on the three RGB bands.
2. Standard2DCNN: 2D CNN on all 13 bands without a spectral projection or attention.
3. Full3DCNN: Conv3d network over the (band, height, width) cube.
4. SpectralSpatialCNNNoAttention: 1x1 spectral projection and spatial blocks without the SE block.
5. SpectralSpatialCNN: the full model with spectral attention (model_spectral_spatial.py).
"""

from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_spectral_spatial import SpectralSpatialCNN, SpectralChannelAttention


class MaxPool3dEven(nn.Module):
    """Max pooling with kernel 2 and stride 2 built from strided slices, because MPS lacks max_pool3d."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, d, h, w = x.shape
        x = x[:, :, : d // 2 * 2, : h // 2 * 2, : w // 2 * 2]
        out = x[:, :, 0::2, 0::2, 0::2]
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    if (i, j, k) != (0, 0, 0):
                        out = torch.maximum(out, x[:, :, i::2, j::2, k::2])
        return out


class SingleChannelConv3d(nn.Module):
    """Conv3d with one input channel and a 3x3x3 kernel, computed as conv2d over band planes."""

    def __init__(self, out_channels: int, spatial_stride: int = 1) -> None:
        super().__init__()
        self.stride = spatial_stride
        self.weight = nn.Parameter(torch.empty(out_channels, 3, 3, 3))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x.shape
        padded = F.pad(x[:, 0], (0, 0, 0, 0, 1, 1))
        shifted = torch.stack([padded[:, i : i + d] for i in range(3)], dim=2)
        y = F.conv2d(shifted.reshape(b * d, 3, h, w), self.weight, stride=self.stride, padding=1)
        return y.reshape(b, d, -1, y.size(-2), y.size(-1)).permute(0, 2, 1, 3, 4)


class GlobalMeanPool3d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3, 4), keepdim=True)


class Baseline2DCNN(nn.Module):
    """Configuration 1: Baseline 2D CNN on 3 RGB channels."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x32x32

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),  # 128x2x2 = 512
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128 * 2 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If 13 channels are passed, extract RGB channels (B04=Red, B03=Green, B02=Blue)
        if x.size(1) == 13:
            x = x[:, [3, 2, 1], :, :]
        x = self.features(x)
        logits = self.classifier(x)
        return logits


class Standard2DCNN(nn.Module):
    """Configuration 2: Standard 2D CNN on 13 bands without spectral attention or 1x1 projection."""

    def __init__(self, in_bands: int = 13, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.in_bands = in_bands
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(in_bands, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x32x32

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 128x16x16

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # 256x1x1
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        logits = self.classifier(x)
        return logits


class Full3DCNN(nn.Module):
    """Configuration 3: Volumetric 3D CNN applying 3D spectral-spatial convolutions."""

    def __init__(self, in_bands: int = 13, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.in_bands = in_bands
        self.num_classes = num_classes

        # Input reshaped to (B, 1, D, H, W) where D = 13
        self.features3d = nn.Sequential(
            SingleChannelConv3d(16, spatial_stride=2),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            MaxPool3dEven(),  # (B, 16, 6, 16, 16)

            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            MaxPool3dEven(),  # (B, 32, 3, 8, 8)

            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            GlobalMeanPool3d(),  # (B, 64, 1, 1, 1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, 13, H, W) -> unsqueeze to (B, 1, 13, H, W)
        x = x.unsqueeze(1)
        x = self.features3d(x)
        logits = self.classifier(x)
        return logits


class SpectralSpatialCNNNoAttention(nn.Module):
    """Configuration 4: Spectral-Spatial CNN with 1x1 projection but without SE spectral attention."""

    def __init__(self, in_bands: int = 13, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.in_bands = in_bands
        self.num_classes = num_classes

        # Pointwise spectral convolution without attention
        self.spectral_conv = nn.Sequential(
            nn.Conv2d(in_bands, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.spatial_block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.spatial_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.spatial_block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spectral_conv(x)
        x = self.spatial_block1(x)
        x = self.spatial_block2(x)
        x = self.spatial_block3(x)
        logits = self.classifier(x)
        return logits


class BandSubsetCNN(nn.Module):
    """SS-CNN with attention trained on a chosen subset of the 13 input bands."""

    def __init__(self, bands: List[int], num_classes: int = 10) -> None:
        super().__init__()
        self.register_buffer("band_index", torch.tensor(bands, dtype=torch.long))
        self.net = SpectralSpatialCNN(in_bands=len(bands), num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, self.band_index])


ALL_BANDS = list(range(13))

ABLATION_CONFIGS: Dict[str, Dict[str, object]] = {
    "baseline_2d_rgb": {"name": "2D CNN, 3 канала RGB", "channels": 3, "model_class": Baseline2DCNN},
    "standard_2d_13bands": {"name": "2D CNN, 13 каналов", "channels": 13, "model_class": Standard2DCNN},
    "full_3d_cnn": {"name": "3D CNN по кубу данных", "channels": 13, "model_class": Full3DCNN},
    "sscnn_no_attention": {
        "name": "SS-CNN без модуля внимания",
        "channels": 13,
        "model_class": SpectralSpatialCNNNoAttention,
    },
    "sscnn_full": {"name": "SS-CNN с модулем внимания", "channels": 13, "model_class": SpectralSpatialCNN},
    "sscnn_rgb": {"name": "SS-CNN, каналы B04, B03, B02", "channels": 3, "bands": [3, 2, 1]},
    "sscnn_visnir": {"name": "SS-CNN, каналы B02, B03, B04, B08", "channels": 4, "bands": [1, 2, 3, 7]},
    "sscnn_noatm": {
        "name": "SS-CNN без каналов B01, B09, B10",
        "channels": 10,
        "bands": [b for b in ALL_BANDS if b not in (0, 8, 9)],
    },
    "sscnn_noswir": {
        "name": "SS-CNN без каналов B11, B12",
        "channels": 11,
        "bands": [b for b in ALL_BANDS if b not in (10, 11)],
    },
}

MAIN_MODELS = ("baseline_2d_rgb", "standard_2d_13bands", "full_3d_cnn", "sscnn_no_attention", "sscnn_full")


def get_model(name: str, in_bands: int = 13, num_classes: int = 10) -> nn.Module:
    """Factory to instantiate any of the 5 comparative models."""
    if name not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown model name '{name}'. Available: {list(ABLATION_CONFIGS.keys())}")
    spec = ABLATION_CONFIGS[name]
    if "bands" in spec:
        return BandSubsetCNN(spec["bands"], num_classes=num_classes)
    cls = spec["model_class"]
    if name == "baseline_2d_rgb":
        return cls(in_channels=3, num_classes=num_classes)
    return cls(in_bands=in_bands, num_classes=num_classes)
