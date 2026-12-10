#!/usr/bin/env python3
"""Spectral-Spatial Convolutional Neural Network (SS-CNN) for 13-band Sentinel-2 EuroSAT classification.

Architecture incorporates:
1. Channel/Spectral Squeeze-and-Excitation (SE) attention to model inter-band dependencies.
2. Point-wise 1x1 spectral convolution for cross-band fusion.
3. Multi-layer spatial convolutions with residual-like depth for spatial pattern extraction.
4. Regularization via BatchNorm and Dropout to prevent overfitting.
"""

import torch
import torch.nn as nn


class SpectralChannelAttention(nn.Module):
    """Squeeze-and-Excitation module along the spectral band dimension."""

    def __init__(self, in_channels: int = 13, reduction: int = 4) -> None:
        super().__init__()
        reduced_channels = max(4, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        return self.fc(y)


class SpectralSpatialCNN(nn.Module):
    """Combined Spectral-Spatial CNN for EuroSAT 13-band classification."""

    def __init__(self, in_bands: int = 13, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.in_bands = in_bands
        self.num_classes = num_classes

        # Phase 1: Spectral attention and cross-channel projection
        self.spectral_attention = SpectralChannelAttention(in_channels=in_bands)
        self.spectral_conv = nn.Sequential(
            nn.Conv2d(in_bands, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Phase 2: Spatial convolution blocks
        self.spatial_block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x32x32
        )

        self.spatial_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128x16x16
        )

        self.spatial_block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # 256x1x1
        )

        # Phase 3: Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, 13, H, W)
        x = self.spectral_attention(x)
        x = self.spectral_conv(x)
        x = self.spatial_block1(x)
        x = self.spatial_block2(x)
        x = self.spatial_block3(x)
        logits = self.classifier(x)
        return logits

    def extract_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        return self.spectral_attention.get_attention_weights(x)
