"""
cnn_components.py
=================
The shared building blocks used by BOTH models.

Why a shared file?
------------------
Our experiment changes exactly ONE architectural variable: the size of
the convolution kernel (3x3 in the baseline, 5x5 in the modified model).
If each model file defined its own layers, small accidental differences
(different channel counts, a missing BatchNorm, ...) could sneak in.
By building both models from the same ``SolarCellCNN`` class below, the
ONLY thing that can differ is the ``kernel_size`` argument.

Architecture (identical for both models except kernel size k)
-------------------------------------------------------------
    input: 1 x 300 x 300 grayscale image
    ConvBlock(1   -> 16,  k)   -> 16  x 150 x 150
    ConvBlock(16  -> 32,  k)   -> 32  x 75  x 75
    ConvBlock(32  -> 64,  k)   -> 64  x 37  x 37
    ConvBlock(64  -> 128, k)   -> 128 x 18  x 18
    Global Average Pooling     -> 128 numbers
    Dropout
    Linear(128 -> 2)           -> 2 scores: [non-defective, defective]

    ConvBlock = Conv2d(k x k) -> BatchNorm -> ReLU -> MaxPool(2 x 2)

"Same" padding (padding = k // 2) keeps the width and height unchanged
inside each convolution, so feature maps have the same size in both
models. That makes the feature-map visualizations directly comparable.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
from torch import nn

# Settings shared by both models. Do NOT change these per model.
DEFAULT_CHANNELS = (16, 32, 64, 128)
DEFAULT_DROPOUT = 0.5
NUM_CLASSES = 2  # 0 = non-defective, 1 = defective
IN_CHANNELS = 1  # grayscale


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> MaxPool.

    * Conv2d: slides ``out_channels`` small filters (k x k) over the image;
      each filter learns to respond to one pattern (an edge, a crack, ...).
    * BatchNorm2d: rescales the outputs so training is more stable.
    * ReLU: sets negative values to 0 (adds non-linearity).
    * MaxPool2d: halves width and height, keeping the strongest responses.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Use an odd kernel size (3, 5, ...) for 'same' padding.")
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,  # 1 for 3x3, 2 for 5x5
            bias=False,  # BatchNorm right after makes a bias redundant
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class SolarCellCNN(nn.Module):
    """Small CNN for binary solar-cell defect classification.

    The ``kernel_size`` argument is the single architectural variable
    under study. All other arguments keep their shared defaults.
    """

    def __init__(
        self,
        kernel_size: int,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        dropout: float = DEFAULT_DROPOUT,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size

        blocks: List[nn.Module] = []
        in_ch = IN_CHANNELS
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch, kernel_size))
            in_ch = out_ch
        # nn.Sequential runs the blocks one after another.
        self.features = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pooling
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)  # raw scores ("logits"), not probabilities


def count_parameters(model: nn.Module) -> int:
    """Number of trainable weights. Reported in experiments.csv because the
    5x5 model has more weights than the 3x3 model (a known side effect)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
