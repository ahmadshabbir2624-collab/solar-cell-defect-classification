"""
dataset.py
==========
Connects our CSV files to PyTorch.

PyTorch trains models by asking a "Dataset" object for one example at a
time: "give me example number 17". This file defines ``ELPVDataset``, which
answers that question by:

1. looking up row 17 in data/dataset_splits.csv,
2. opening that image from the ELPV folder,
3. applying the transforms from preprocess.py,
4. returning (image_tensor, label).

The images themselves are NOT stored in this repository. In Colab the ELPV
repository is cloned to /content/elpv-dataset, and ``elpv_dir`` must be the
folder INSIDE it that contains labels.csv and images/:

    /content/elpv-dataset/src/elpv_dataset/data

The image paths in the CSV files (e.g. "images/cell0001.png") are relative
to that folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

VALID_SPLITS = ("train", "val", "test")


class ELPVDataset(Dataset):
    """One split (train, val or test) of the main binary experiment."""

    def __init__(
        self,
        splits_csv: str | Path,
        elpv_dir: str | Path,
        split: str,
        transform: Optional[Callable] = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

        table = pd.read_csv(splits_csv)
        # Keep only this split's rows; reset the numbering to 0, 1, 2, ...
        self.records = table[table["split"] == split].reset_index(drop=True)
        self.elpv_dir = Path(elpv_dir)
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        """How many images are in this split."""
        return len(self.records)

    def __getitem__(self, index: int):
        """Return (image_tensor, label) for one image."""
        row = self.records.iloc[index]
        image = Image.open(self.elpv_dir / row["image_path"]).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["binary_label"])
        return image, label

    def get_record(self, index: int) -> pd.Series:
        """Return the metadata row (path, cell type, original probability).

        Used later for error analysis, e.g. to see which cell types the
        false negatives belong to.
        """
        return self.records.iloc[index]
