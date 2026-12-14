"""
model_modified.py
=================
MODIFIED model: 5x5 convolution kernels.

The whole architecture comes from ``SolarCellCNN`` in cnn_components.py.
The only setting chosen here is the kernel size.
Compare with model_baseline.py: the files differ only in KERNEL_SIZE.

Research question: does a larger local view (5x5 instead of 3x3) per
convolution help detect defects, in particular those the baseline misses
(false negatives)?
"""

from __future__ import annotations

from src.cnn_components import SolarCellCNN

MODEL_NAME = "modified"
KERNEL_SIZE = 5  # <-- the single architectural variable


def build_model() -> SolarCellCNN:
    """Create a new, untrained modified (5x5) model."""
    return SolarCellCNN(kernel_size=KERNEL_SIZE)
