"""
model_baseline.py
=================
BASELINE model: 3x3 convolution kernels.

The whole architecture comes from ``SolarCellCNN`` in cnn_components.py.
The only setting chosen here is the kernel size.
Compare with model_modified.py: the files differ only in KERNEL_SIZE.
"""

from __future__ import annotations

from src.cnn_components import SolarCellCNN

MODEL_NAME = "baseline"
KERNEL_SIZE = 3  # <-- the single architectural variable


def build_model() -> SolarCellCNN:
    """Create a new, untrained baseline (3x3) model."""
    return SolarCellCNN(kernel_size=KERNEL_SIZE)
