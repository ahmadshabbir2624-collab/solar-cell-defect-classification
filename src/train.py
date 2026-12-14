"""
train.py
========
Training script. STATUS: skeleton only. The training loop is NOT
implemented yet and nothing has been trained.

What is already here
--------------------
* ``TrainConfig``: ONE set of training settings shared by both models.
  This is how we keep "all other training conditions consistent".
* ``set_seed``: makes random choices repeatable.
* ``get_device``: uses the Colab GPU when available.
* ``get_model_builder``: picks the 3x3 or 5x5 model by name.

What will be added in the next step
-----------------------------------
* Class-weighted loss (defective cells are the minority class, so missing
  them should cost more, which targets false negatives).
* The epoch loop: train on the train split, measure on the val split.
* Saving the best checkpoint (by validation F1 of the defective class)
  to models/<name>_model.pth and a per-epoch history for training_curves.png.

Planned usage (once implemented)
--------------------------------
``--elpv-dir`` is the folder that contains ELPV's labels.csv and images/:

    python -m src.train --model baseline --elpv-dir /content/elpv-dataset/src/elpv_dataset/data --seed 0
    python -m src.train --model modified --elpv-dir /content/elpv-dataset/src/elpv_dataset/data --seed 0
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from src import model_baseline, model_modified


@dataclass(frozen=True)
class TrainConfig:
    """Training settings used for BOTH models (frozen = cannot be changed
    by accident after creation).

    The values are initial choices, NOT tuned results. If any value changes
    later, it changes for both models and is documented in the README.
    """

    splits_csv: str = "data/dataset_splits.csv"
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    use_class_weights: bool = True
    selection_metric: str = "val_f1_defective"
    decision_threshold: float = 0.5
    num_workers: int = 2  # parallel image loading in Colab
    seeds: tuple = (0, 1, 2)  # each model is trained once per seed


def set_seed(seed: int) -> None:
    """Fix all random number generators so a run can be repeated.

    Note: GPU computations may still differ very slightly between runs;
    this is normal in PyTorch and is why we use several seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use the GPU if Colab provides one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


MODEL_BUILDERS = {
    model_baseline.MODEL_NAME: model_baseline.build_model,  # "baseline" -> 3x3
    model_modified.MODEL_NAME: model_modified.build_model,  # "modified" -> 5x5
}


def get_model_builder(name: str) -> Callable[[], nn.Module]:
    """Return the function that creates the requested model."""
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}. Choose from {list(MODEL_BUILDERS)}.")
    return MODEL_BUILDERS[name]


def train(model_name: str, elpv_dir: str, seed: int, config: TrainConfig = TrainConfig()):
    """Train one model with one seed. NOT IMPLEMENTED YET."""
    raise NotImplementedError(
        "The training loop will be implemented in the next project step."
    )


if __name__ == "__main__":
    raise SystemExit(
        "train.py is a skeleton: the training loop is not implemented yet."
    )
