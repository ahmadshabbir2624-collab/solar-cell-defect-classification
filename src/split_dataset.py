"""
split_dataset.py
================
Step 2 of the data pipeline: divide the main-experiment images into
train / validation / test sets ONCE, and save the result to a file.

Why save the split to a file?
-----------------------------
Both models (3x3 and 5x5) must be trained and tested on EXACTLY the same
images. If we re-split randomly for each model, a difference in results
could come from luckier images instead of from the kernel size. Saving
``data/dataset_splits.csv`` once, and reading it for every run, removes
that risk.

How the split works
-------------------
* Only rows with ``in_main_experiment == True`` (probability 0 or 1) are used.
* 70% train, 15% validation, 15% test.
* "Stratified" by label AND cell type: each split keeps roughly the same
  share of defective/non-defective and mono/poly cells as the full data.
  This matters because the classes are imbalanced, and because we want to
  compare results per cell type later (results/cell_type_comparison.csv).
* A fixed random seed makes the split reproducible.

Safety checks
-------------
* Each stratification group (e.g. "defective + mono") must be large enough
  to be divided into all three splits.
* After splitting: no image appears in two splits, and every
  main-experiment image appears in exactly one split.
* Every group is present in every split.

KNOWN LIMITATION: possible module leakage
-----------------------------------------
ELPV's 2,624 cells were cut from 44 solar modules, but the dataset does
NOT say which module each cell came from. This split is therefore made at
the level of individual CELLS, so cells from the same module can end up in
both the training and the test set. Cells from one module share imaging
conditions and possibly similar damage, so test scores may be optimistic
compared with completely new modules. Both models use this identical
split, so the 3x3 vs 5x5 COMPARISON stays fair, but absolute numbers must
be reported with this limitation. We do NOT invent module IDs or assume
that the file order reveals modules; this remains an open question for
further investigation (see data/dataset_info.md).

Usage (from the repository root)
--------------------------------
    python -m src.split_dataset
"""

from __future__ import annotations

import argparse
from typing import List

import pandas as pd
from sklearn.model_selection import train_test_split

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SPLIT_SEED = 42
SPLIT_NAMES = ("train", "val", "test")

# Smallest group size we accept. A group of 10 gives roughly 7 train,
# 1-2 val and 1-2 test images; anything smaller risks a group missing from
# a split or scikit-learn refusing to stratify.
MIN_GROUP_SIZE = 10


class SplitError(ValueError):
    """Raised when the split cannot be created safely or fails a check."""


def _strata(rows: pd.DataFrame) -> pd.Series:
    """Combine label and cell type into one group name, e.g. "1_mono"."""
    return rows["binary_label"].astype(str) + "_" + rows["cell_type"].astype(str)


def select_main_experiment_rows(labels: pd.DataFrame) -> pd.DataFrame:
    """Keep only probability-0/1 rows and turn binary_label into whole numbers.

    When binary_labels.csv is read back, the empty labels of the 1/3 and 2/3
    rows make pandas read the whole column as decimals (0.0, 1.0). After
    removing those rows we convert back to integers (0, 1).

    The values are checked to be EXACTLY 0 or 1 BEFORE converting. Converting
    first would be unsafe: int(0.5) is 0, so a corrupted label of 0.5 would
    silently become "non-defective".
    """
    if labels["in_main_experiment"].dtype != bool:
        raise SplitError("Column 'in_main_experiment' must contain True/False values.")

    rows = labels[labels["in_main_experiment"]].copy()

    if rows["binary_label"].isna().any():
        raise SplitError("Some main-experiment rows have no binary label.")
    # isin() compares values, so 0.0 and 1.0 match 0 and 1, but 0.5 does not.
    invalid = ~rows["binary_label"].isin([0, 1])
    if invalid.any():
        examples = rows.loc[invalid, "binary_label"].astype(str).unique()[:5].tolist()
        raise SplitError(
            f"{int(invalid.sum())} main-experiment row(s) have a binary label "
            f"that is not exactly 0 or 1, e.g. {examples}."
        )
    rows["binary_label"] = rows["binary_label"].astype(int)  # safe now
    if rows["image_path"].duplicated().any():
        raise SplitError("Duplicate image paths among main-experiment rows.")

    return rows


def check_group_sizes(strata: pd.Series, min_size: int = MIN_GROUP_SIZE) -> None:
    """Make sure every label+cell-type group is large enough to stratify."""
    counts = strata.value_counts()
    too_small = counts[counts < min_size]
    if not too_small.empty:
        raise SplitError(
            f"These groups have fewer than {min_size} images and cannot be "
            f"split safely: {too_small.to_dict()}"
        )


def make_splits(labels: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Return the main-experiment rows with an added ``split`` column."""
    rows = select_main_experiment_rows(labels)
    strata = _strata(rows)
    check_group_sizes(strata)

    # First cut: train vs. (validation + test)
    train_idx, rest_idx = train_test_split(
        rows.index,
        train_size=TRAIN_FRACTION,
        stratify=strata,
        random_state=seed,
    )
    # Second cut: split the rest equally into validation and test
    val_share_of_rest = VAL_FRACTION / (VAL_FRACTION + TEST_FRACTION)
    val_idx, test_idx = train_test_split(
        rest_idx,
        train_size=val_share_of_rest,
        stratify=strata.loc[rest_idx],
        random_state=seed,
    )

    rows.loc[train_idx, "split"] = "train"
    rows.loc[val_idx, "split"] = "val"
    rows.loc[test_idx, "split"] = "test"

    splits = rows[
        ["image_path", "binary_label", "cell_type", "defect_probability", "split"]
    ]
    validate_splits(rows, splits)
    return splits


def validate_splits(main_rows: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Check the finished split. Raise SplitError listing ALL problems."""
    problems: List[str] = []

    # Every row has a valid split name
    if splits["split"].isna().any():
        problems.append(f"{splits['split'].isna().sum()} row(s) were not assigned a split.")
    unknown = set(splits["split"].dropna()) - set(SPLIT_NAMES)
    if unknown:
        problems.append(f"Unknown split names: {sorted(unknown)}")

    # No image path in two splits
    path_sets = {
        name: set(splits.loc[splits["split"] == name, "image_path"])
        for name in SPLIT_NAMES
    }
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            overlap = path_sets[a] & path_sets[b]
            if overlap:
                problems.append(
                    f"{len(overlap)} image(s) appear in both {a} and {b}, "
                    f"e.g. {sorted(overlap)[:5]}"
                )

    # Union = every main-experiment image, each exactly once
    if splits["image_path"].duplicated().any():
        problems.append("Some image paths appear more than once in the split table.")
    expected = set(main_rows["image_path"])
    union = set().union(*path_sets.values())
    if union != expected:
        problems.append(
            f"{len(expected - union)} main-experiment image(s) missing from the "
            f"splits; {len(union - expected)} unexpected image(s) present."
        )
    if len(splits) != len(main_rows):
        problems.append(
            f"Split table has {len(splits)} rows, expected {len(main_rows)}."
        )

    # Every label+cell-type group appears in every split
    groups_per_split = splits.assign(group=_strata(splits)).groupby("split")["group"].apply(set)
    all_groups = set(_strata(splits))
    for name in SPLIT_NAMES:
        missing = all_groups - groups_per_split.get(name, set())
        if missing:
            problems.append(f"Split '{name}' has no images from groups {sorted(missing)}.")

    if problems:
        raise SplitError("Split validation failed:\n  - " + "\n  - ".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the fixed data split.")
    parser.add_argument("--labels", default="data/binary_labels.csv")
    parser.add_argument("--output", default="data/dataset_splits.csv")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels)
    splits = make_splits(labels, seed=args.seed)
    splits.to_csv(args.output, index=False)

    print("Validation passed: group sizes, no overlap, every image exactly once.")
    print(f"Saved {len(splits)} rows to {args.output}")
    print("\nImages per split, label and cell type:")
    print(pd.crosstab([splits["split"], splits["binary_label"]], splits["cell_type"]))


if __name__ == "__main__":
    main()
