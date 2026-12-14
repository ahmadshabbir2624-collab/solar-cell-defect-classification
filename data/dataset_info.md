# Dataset Information: ELPV

> **Status:** the real ELPV dataset has **not** been downloaded or processed
> yet. The facts below come from the ELPV repository's README, its official
> loader code and the first lines of its `labels.csv`, read on GitHub
> (December 2026). They have **not yet been checked against the downloaded
> files**; `notebooks/dataset_preparation.ipynb` and the validation in
> `src/prepare_labels.py` will do that. All counts are *pending* and will
> be filled in only with numbers produced by that notebook.
>
> The label-preparation and split code (`src/prepare_labels.py`,
> `src/split_dataset.py`) has been **logic-tested on synthetic (made-up)
> data only**. See "Status at a glance" in the main `README.md`.

## Source

- **Name:** ELPV, electroluminescence images of photovoltaic (solar) cells
- **Repository:** https://github.com/zae-bayern/elpv-dataset
- **Approved by:** course professor
- **Distribution:** images are **not** stored in or redistributed through
  this repository. They are downloaded from the official repository in Colab.

## License (as stated in the ELPV README)

- **Images:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0). Non-commercial use only, attribution
  required, adaptations under the same license.
- **ELPV's Python code:** Apache License 2.0.
- This is an academic, non-commercial project. Any figure that shows ELPV
  images (e.g. `results/dataset_samples.png`) must credit the dataset.

## Required citations (listed in the ELPV README)

1. Buerhop-Lutz, C., Deitsch, S., Maier, A., Gallwitz, F., Berger, S.,
   Doll, B., Hauch, J., Camus, C., Brabec, C. J. *A Benchmark for Visual
   Identification of Defective Solar Cells in Electroluminescence Imagery.*
   European PV Solar Energy Conference and Exhibition (EU PVSEC), Brussels,
   Belgium, 2018. DOI: 10.4229/35thEUPVSEC20182018-5CV.3.15
   (The ELPV BibTeX does not number the conference; the DOI identifies it
   as the 35th EU PVSEC.)
2. Deitsch, S., Christlein, V., Berger, S., Buerhop-Lutz, C., Maier, A.,
   Gallwitz, F., Riess, C. *Automatic classification of defective
   photovoltaic module cells in electroluminescence images.* Solar Energy
   185 (2019) 455–468. DOI: 10.1016/j.solener.2019.02.067
3. Deitsch, S., Buerhop-Lutz, C., Sovetkin, E., Steland, A., Maier, A.,
   Gallwitz, F., Riess, C. *Segmentation of photovoltaic module cells in
   uncalibrated electroluminescence images.* Machine Vision and
   Applications 32(4), 2021. DOI: 10.1007/s00138-021-01191-9

The final report should copy the BibTeX entries from the ELPV README
to avoid transcription errors in author lists.

## What the images show

Electroluminescence (EL) imaging makes a solar cell glow under electric
current. Intact areas glow brightly; cracks, broken fingers and inactive
regions appear **dark**. Each image is one cropped cell from a larger
solar module.

As stated in the ELPV README:
- **2,624** cell images,
- **300 × 300** pixels, **8-bit grayscale**,
- extracted from **44** different solar modules,
- two cell types: monocrystalline (`mono`) and polycrystalline (`poly`),
- "normalized with respect to size and perspective", with camera lens
  distortion removed before the cells were extracted.

## Annotation file format

| Property | Value |
|---|---|
| Location in ELPV repo | `src/elpv_dataset/data/labels.csv` |
| Images | `src/elpv_dataset/data/images/` |
| Separator | one or more spaces (not commas) |
| Header row | none |
| Columns (in order) | image path, defect probability, cell type |
| Example line | `images/cell0001.png  1.0  mono` |
| Image paths | relative to the folder that contains `labels.csv` |

The official loader (`src/elpv_dataset/utils.py`) reads it with
`np.genfromtxt(fname, dtype=['|S19', '<f8', '|S4'], names=['path', 'probability', 'type'])`.
Our `src/prepare_labels.py` reads the same three columns with pandas.

**Important for running the code:** `--elpv-dir` must point to the folder
that contains `labels.csv`. If ELPV is cloned to `/content/elpv-dataset`,
that folder is `/content/elpv-dataset/src/elpv_dataset/data`.

## Original annotations (kept unchanged)

Each image has an expert-assigned **defect probability**:

| Defect probability | Stored as | Meaning |
|---|---|---|
| 0 | `0.0` | functional (no defect) |
| 1/3 | `0.3333333333333333` | probably functional, uncertain |
| 2/3 | `0.6666666666666666` | probably defective, uncertain |
| 1 | `1.0` | defective |

These original values are copied **unchanged** into `data/binary_labels.csv`
(column `defect_probability`). Our binary label is added as a separate column.

## Binary labels used in this project

| Original probability | `binary_label` | `in_main_experiment` |
|---|---|---|
| 0 | 0 (non-defective) | True |
| 1/3 | empty | **False** |
| 2/3 | empty | **False** |
| 1 | 1 (defective) | True |

### Why the intermediate labels are excluded from the main experiment

The 1/3 and 2/3 labels mean the experts themselves were unsure. Forcing them
into "defective" or "non-defective" would add label noise and make it unclear
what the models are learning. The main experiment therefore uses only the
confident cases (0 and 1).

The uncertain cells are **not deleted**: they stay in `binary_labels.csv` and
are used only in a separate, clearly labelled secondary analysis
(`results/uncertain_label_predictions.csv`).

## Validation performed by the code (when it is run)

These checks have been tested on synthetic data only; they have not yet
been run on the real ELPV files.

`src/prepare_labels.py` stops without writing anything if any check fails.

While loading (stops at the first problem):
- `labels.csv` exists in the given folder,
- the file is not empty and can be parsed,
- exactly three space-separated values per line (path, probability, type).

After loading (lists every problem found):
- exactly 2,624 rows (the number stated in the ELPV README),
- every probability is 0, 1/3, 2/3 or 1,
- every cell type is `mono` or `poly`,
- no image path appears twice,
- every listed image file exists.

`src/split_dataset.py` additionally checks:
- every main-experiment binary label is exactly 0 or 1 (checked before
  converting to whole numbers, so a value such as 0.5 is rejected),
- every label + cell-type group has at least 10 images,
- no image appears in two splits,
- every main-experiment image appears in exactly one split,
- every group is present in train, validation and test.

## Data split (planned)

- Only main-experiment images (probability 0 or 1).
- 70% train / 15% validation / 15% test.
- Stratified by binary label **and** cell type.
- Split at the level of individual **cells** (see the module limitation below).
- Fixed random seed (42), created once and saved to `data/dataset_splits.csv`.
  Both models use this identical split.

## Rule: statistics from training data only

If any value is calculated from the images or labels and then used for
training (for example normalization mean / standard deviation, or class
weights for the loss), it must be calculated from the **training split
only**. Using validation or test data for this would leak information about
the evaluation images into the model.

## Statistics

*Pending: to be filled in from the output of `dataset_preparation.ipynb`.*

| Probability class | mono | poly | total |
|---|---|---|---|
| 0 | pending | pending | pending |
| 1/3 | pending | pending | pending |
| 2/3 | pending | pending | pending |
| 1 | pending | pending | pending |
| **total** | pending | pending | pending (README states 2,624) |

| Split | non-defective | defective | total |
|---|---|---|---|
| train | pending | pending | pending |
| val | pending | pending | pending |
| test | pending | pending | pending |

## Known limitations (to discuss in the report)

### Module leakage (confirmed risk, open question)

- The ELPV README states that the cells come from **44 solar modules**.
- The dataset does **not** provide a module ID for each cell. File names
  (`cell0001.png`, `cell0002.png`, ...) contain no module information, and
  `labels.csv` has no module column.
- Our split is therefore made at the **cell** level, and cells from the same
  module can appear in both training and test sets.
- **Why it matters:** cells from one module share imaging conditions and
  may share similar damage, so the model may partly recognize the module
  rather than the defect. Test scores can then be **optimistic** compared
  with completely unseen modules.
- **Effect on our research question:** both models use the identical split,
  so the 3×3 vs 5×5 **comparison** remains fair. The **absolute** scores must
  be reported together with this limitation.
- **What we do NOT do:** we do not invent module IDs, and we do not treat
  the order of the files as proof of module membership.
- **Further investigation needed:** whether module membership can be
  recovered reliably (e.g. from the ELPV publications or by contacting the
  dataset authors). Until then, the cell-level split is used and this
  limitation is stated.

### Other limitations

- **Class imbalance:** the dataset is expected to contain more functional
  than defective cells; to be confirmed by the counts above.
- **Annotation subjectivity:** defect probabilities are human expert
  judgments.
