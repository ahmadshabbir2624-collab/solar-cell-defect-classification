"""
prepare_labels.py
=================
Step 1 of the data pipeline: turn ELPV's original annotations into the
binary labels used in this project, WITHOUT changing the originals.

What ELPV provides
------------------
In the official ELPV repository the annotation file is located at:

    src/elpv_dataset/data/labels.csv

and the images at ``src/elpv_dataset/data/images/``. Each line of
labels.csv has three values separated by spaces, and there is NO header row:

    images/cell0001.png  1.0  mono
    <image path>         <defect probability>  <cell type>

* The image path is relative to the folder that contains labels.csv.
* The defect probability is one of four expert-assigned values:
  0, 1/3, 2/3 or 1 (stored as decimals such as 0.3333333333333333).
* The cell type is "mono" or "poly".

(Source: ELPV README and its official loader ``src/elpv_dataset/utils.py``.
This format will also be checked against the downloaded file in
notebooks/dataset_preparation.ipynb.)

What this script produces
-------------------------
``data/binary_labels.csv`` with ONE ROW PER ORIGINAL IMAGE (nothing is
deleted), and these columns:

    image_path          path relative to the ELPV data folder (unchanged)
    defect_probability  the ORIGINAL probability value (unchanged)
    probability_class   a readable name: "0", "1/3", "2/3" or "1"
    cell_type           "mono" or "poly" (unchanged)
    binary_label        0 (non-defective), 1 (defective), or empty for 1/3, 2/3
    in_main_experiment  True only for probability 0 or 1

Why keep the uncertain rows?
----------------------------
The main experiment EXCLUDES the uncertain 1/3 and 2/3 cells, because the
experts themselves were not sure about them. But we keep them in this file,
flagged with ``in_main_experiment = False``, so that a separate later
analysis (results/uncertain_label_predictions.csv) can look at how the
trained models behave on them.

Validation
----------
Checking happens in two stages, and no output file is written unless both
stages pass. This protects against a partial download or an unexpected
change in the dataset.

Stage 1, while LOADING the file (stops at the first problem, because the
file cannot be read reliably):
* labels.csv does not exist in --elpv-dir  -> FileNotFoundError
* the file is empty, cannot be parsed, a line has MORE than three values,
  or the table does not have exactly three columns  -> AnnotationError
  (the original pandas error is kept attached, so nothing is hidden)

Stage 2, VALIDATING the loaded table (collects and lists EVERY problem):
expected row count, valid probability values, valid cell types, no
duplicate image paths, and every image file exists.

Note: a line with FEWER than three values is filled with an empty value by
pandas while loading. It is then caught in stage 2 as an invalid
probability and/or invalid cell type.

Usage (from the repository root, e.g. in Colab)
------------------------------------------------
``--elpv-dir`` is the folder that CONTAINS labels.csv, not the repository root:

    python -m src.prepare_labels --elpv-dir /content/elpv-dataset/src/elpv_dataset/data
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

# Number of images stated in the ELPV README ("2,624 samples").
EXPECTED_ROW_COUNT = 2624

# Cell types used by ELPV.
VALID_CELL_TYPES = ("mono", "poly")

# The four probability levels used by the ELPV annotators.
PROBABILITY_LEVELS = {
    "0": 0.0,
    "1/3": 1.0 / 3.0,
    "2/3": 2.0 / 3.0,
    "1": 1.0,
}

# Probabilities are stored as decimals (0.3333333...), so we never compare
# them with "==". Instead we check whether they are "close enough".
# The levels are 0.333 apart, so 0.001 can never confuse two levels.
TOLERANCE = 1e-3

# Mapping used by the MAIN experiment.
NON_DEFECTIVE = 0  # defect probability 0
DEFECTIVE = 1  # defect probability 1

ORIGINAL_COLUMNS = ["image_path", "defect_probability", "cell_type"]


class AnnotationError(ValueError):
    """Raised when ELPV's labels.csv does not look the way we expect."""


def load_elpv_labels(elpv_dir: str | Path) -> pd.DataFrame:
    """Read ELPV's original labels.csv into a table (no values are changed)."""
    labels_file = Path(elpv_dir) / "labels.csv"
    if not labels_file.exists():
        raise FileNotFoundError(
            f"Could not find {labels_file}.\n--elpv-dir must be the folder that "
            "contains labels.csv (in the ELPV repository: "
            "src/elpv_dataset/data), not the repository root."
        )
    # Read WITHOUT assigning column names first, so that a line with an
    # unexpected number of values is detected instead of silently shifted.
    try:
        table = pd.read_csv(
            labels_file,
            sep=r"\s+",  # values are separated by one or more spaces
            header=None,  # the file has no header row
        )
    except pd.errors.EmptyDataError as err:
        raise AnnotationError(f"{labels_file} is empty.") from err
    except pd.errors.ParserError as err:
        # Typically: a line with more values than the first line.
        # "from err" keeps pandas' original message (with the line number)
        # attached to our error, so the real cause is never hidden.
        raise AnnotationError(
            f"Could not parse {labels_file}: some line does not have the "
            f"expected 3 space-separated values (path, probability, type). "
            f"pandas reported: {err}"
        ) from err
    if table.shape[1] != len(ORIGINAL_COLUMNS):
        raise AnnotationError(
            f"Expected {len(ORIGINAL_COLUMNS)} columns (path, probability, type) "
            f"but found {table.shape[1]} in {labels_file}."
        )
    table.columns = ORIGINAL_COLUMNS
    return table


def probability_to_class(probability: float) -> str:
    """Convert a probability like 0.3333333 into the readable name "1/3"."""
    for name, value in PROBABILITY_LEVELS.items():
        if abs(probability - value) < TOLERANCE:
            return name
    raise AnnotationError(
        f"Unexpected defect probability {probability!r}. ELPV should only "
        "contain 0, 1/3, 2/3 and 1."
    )


def _is_valid_probability(value) -> bool:
    try:
        probability_to_class(float(value))
        return True
    except (AnnotationError, TypeError, ValueError):
        return False


def validate_original_labels(
    table: pd.DataFrame,
    elpv_dir: str | Path,
    expected_rows: int = EXPECTED_ROW_COUNT,
    check_images: bool = True,
) -> None:
    """Check the original annotations. Raise AnnotationError listing ALL problems.

    Nothing is modified here; this function only reads.
    """
    problems: List[str] = []

    # 1. Expected number of images
    if len(table) != expected_rows:
        problems.append(f"Expected {expected_rows} rows, found {len(table)}.")

    # 2. Duplicate image paths (each image must appear exactly once)
    duplicated = table.loc[table["image_path"].duplicated(keep=False), "image_path"]
    if not duplicated.empty:
        examples = sorted(duplicated.unique())[:5]
        problems.append(
            f"{duplicated.nunique()} image path(s) appear more than once, "
            f"e.g. {examples}."
        )

    # 3. Valid cell types
    bad_types = table.loc[~table["cell_type"].isin(VALID_CELL_TYPES), "cell_type"]
    if not bad_types.empty:
        problems.append(
            f"{len(bad_types)} row(s) have an invalid cell type, e.g. "
            f"{sorted(bad_types.astype(str).unique())[:5]}. "
            f"Allowed: {list(VALID_CELL_TYPES)}."
        )

    # 4. Valid original probability values (0, 1/3, 2/3, 1 only)
    valid_prob = table["defect_probability"].apply(_is_valid_probability)
    if not valid_prob.all():
        bad = table.loc[~valid_prob, "defect_probability"]
        problems.append(
            f"{len(bad)} row(s) have an invalid defect probability, e.g. "
            f"{bad.astype(str).unique()[:5].tolist()}. "
            "Allowed: 0, 1/3, 2/3, 1."
        )

    # 5. Every image file exists
    if check_images:
        root = Path(elpv_dir)
        missing = [p for p in table["image_path"] if not (root / str(p)).is_file()]
        if missing:
            problems.append(
                f"{len(missing)} image file(s) are missing under {root}, "
                f"e.g. {missing[:5]}."
            )

    if problems:
        message = "ELPV annotation validation failed:\n  - " + "\n  - ".join(problems)
        raise AnnotationError(message)


def build_binary_labels(original: pd.DataFrame) -> pd.DataFrame:
    """Add the project's binary label next to the untouched original columns."""
    table = original.copy()  # work on a copy; the original stays intact
    table["probability_class"] = table["defect_probability"].apply(
        probability_to_class
    )

    # Main experiment: only the certain cases get a binary label.
    binary_map = {"0": NON_DEFECTIVE, "1": DEFECTIVE}
    table["binary_label"] = table["probability_class"].map(binary_map)
    # "Int64" (capital I) is pandas' integer type that allows empty values,
    # which is what we want for the uncertain 1/3 and 2/3 rows.
    table["binary_label"] = table["binary_label"].astype("Int64")
    table["in_main_experiment"] = table["binary_label"].notna()

    return table[
        [
            "image_path",
            "defect_probability",
            "probability_class",
            "cell_type",
            "binary_label",
            "in_main_experiment",
        ]
    ]


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Count images per probability class and cell type (for dataset_info.md)."""
    return pd.crosstab(
        table["probability_class"], table["cell_type"], margins=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create binary labels from ELPV's original annotations."
    )
    parser.add_argument(
        "--elpv-dir",
        required=True,
        help="Folder that contains ELPV's labels.csv and images/ "
        "(in the ELPV repository: src/elpv_dataset/data).",
    )
    parser.add_argument(
        "--output",
        default="data/binary_labels.csv",
        help="Where to save the binary label table.",
    )
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=EXPECTED_ROW_COUNT,
        help="Number of images expected (ELPV README states 2,624).",
    )
    args = parser.parse_args()

    original = load_elpv_labels(args.elpv_dir)
    validate_original_labels(original, args.elpv_dir, expected_rows=args.expected_rows)
    print("Validation passed: row count, columns, probabilities, cell types, "
          "unique paths, image files.")

    table = build_binary_labels(original)
    table.to_csv(args.output, index=False)

    print(f"Saved {len(table)} rows to {args.output}")
    print("\nImages per probability class and cell type:")
    print(summarize(table))
    print(
        f"\nRows used in the main experiment: {table['in_main_experiment'].sum()}"
    )


if __name__ == "__main__":
    main()
