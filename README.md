# Solar Cell Defect Classification

CNN-based binary classification of defective and non-defective solar cells
using the ELPV electroluminescence dataset.

> **Project status: setup phase.** The project structure and initial code
> exist. **The real ELPV dataset has not been processed, no model has been
> trained and no results exist yet.** Every output in the checklist below
> is pending.

### Status at a glance

| Stage | Status |
|---|---|
| Code written and syntax-checked | **Done** for all files in `src/`. The three notebooks pass Jupyter's format validation but have not been run. |
| Logic tested with synthetic (made-up) data | **Done only for** `src/prepare_labels.py` and `src/split_dataset.py`, using fake labels and empty placeholder image files. These tests ran locally and are not part of the repository. |
| Real ELPV dataset processing | **Not yet performed.** ELPV has not been downloaded; no labels or splits exist. |
| Model code (`dataset.py`, `preprocess.py`, `cnn_components.py`, both model files) | Written and syntax-checked only; **not yet executed** (PyTorch was not available locally). |
| Training and evaluation | **Not yet implemented and not performed** (`train.py`, `evaluate.py`, `predict.py` are skeletons). |

---

## 1. Goal

Train convolutional neural networks (CNNs) to decide, from an
electroluminescence image of a single solar cell, whether the cell is:

- **0 = non-defective**, or
- **1 = defective**.

We compare **two CNN architectures that differ in exactly one variable:
the convolution kernel size (3×3 vs 5×5)**, and pay special attention to
**false negatives**: defective cells wrongly classified as healthy.

## 2. Dataset

**ELPV dataset:** https://github.com/zae-bayern/elpv-dataset (approved by the professor).
Full details are in [`data/dataset_info.md`](data/dataset_info.md).

According to the ELPV README and its official loader (read on GitHub; not
yet checked against the downloaded files):

| Property | Value |
|---|---|
| Images | 2,624 solar cells, 300 × 300 px, 8-bit grayscale |
| Source | cells extracted from 44 solar modules (mono- and polycrystalline) |
| Preprocessing by ELPV | normalized for size and perspective; lens distortion removed |
| Annotation file | `src/elpv_dataset/data/labels.csv` in the ELPV repository |
| Annotation format | space-separated, no header: `image path`, `defect probability`, `cell type` |
| Example line | `images/cell0001.png  1.0  mono` |
| Defect probabilities | 0, 1/3, 2/3, 1 (expert assessments) |
| Module ID per cell | **not provided** (see Limitations) |
| License | images: CC BY-NC-SA 4.0 (non-commercial); ELPV code: Apache 2.0 |

The ELPV authors ask that three publications be cited (Buerhop-Lutz et al.,
EU PVSEC 2018; Deitsch et al., Solar Energy 2019; Deitsch et al., Machine
Vision and Applications 2021); full references are in `data/dataset_info.md`.
The images are **not** redistributed in this repository.

### Labels for the main experiment

| Original probability | Binary label | Main experiment |
|---|---|---|
| 0 | 0 (non-defective) | ✅ included |
| 1/3 | none | ❌ excluded (uncertain) |
| 2/3 | none | ❌ excluded (uncertain) |
| 1 | 1 (defective) | ✅ included |

The original probability values are **kept unchanged** in
`data/binary_labels.csv`; the binary label is an extra column.
Intermediate (uncertain) labels are **excluded from the main experiment**
because even the experts were unsure about them. They are kept in
`data/binary_labels.csv` and used only in a separate secondary analysis.

### Data validation

`src/prepare_labels.py` refuses to write any output unless the original
annotations pass these checks: the file can be parsed with three
space-separated values per line, 2,624 rows, valid probability values, valid
cell types (`mono`/`poly`), no duplicate paths, and every image file present.
`src/split_dataset.py` checks that every binary label is exactly 0 or 1, that
every label + cell-type group has at least 10 images, that no image is in two
splits, that every main-experiment image is in exactly one split, and that
every group appears in train, validation and test.

These checks have been tested on synthetic data only; they have not yet been
run on the real ELPV files.

## 3. Methodology

### 3.1 Architectures

Both models are built from the same class, `SolarCellCNN`, in
[`src/cnn_components.py`](src/cnn_components.py):

```
Input 1×300×300 → 4 × [Conv(k×k) → BatchNorm → ReLU → MaxPool]
                (16 → 32 → 64 → 128 channels)
               → Global Average Pooling → Dropout → Linear → 2 classes
```

| | Baseline | Modified |
|---|---|---|
| File | `src/model_baseline.py` | `src/model_modified.py` |
| Kernel size | **3×3** | **5×5** |
| Everything else | shared | shared |

"Same" padding keeps the feature-map sizes identical in both models, so
filters and feature maps can be compared layer by layer.

**Known side effect:** a 5×5 kernel has 25 weights per filter vs 9 for 3×3,
so the modified model has more parameters and sees a larger area of the
image per layer. Parameter counts will be measured with
`count_parameters()` and reported for both models.

### 3.2 Controlled conditions (identical for both models)

| Condition | How it is kept identical |
|---|---|
| Data split | one fixed `data/dataset_splits.csv`, created once (code written; file not yet created) |
| Preprocessing & augmentation | shared functions in `src/preprocess.py` (written) |
| Training settings | one shared `TrainConfig` in `src/train.py` (written) |
| Loss | same class-weighted cross-entropy (planned) |
| Model selection | same rule (best validation F1 of the defective class, planned) |
| Random seeds | same set of seeds for both models (planned: 0, 1, 2) |
| Evaluation | same `src/evaluate.py`, same test set, same 0.5 threshold (planned) |
| Software | `requirements.txt`; exact versions recorded at run time (planned) |

Training each model with several seeds lets us see whether a difference
between the models is larger than ordinary run-to-run variation.

### 3.3 Statistics from training data only

Any value calculated from the data and used during training (for example
normalization mean and standard deviation, or class weights) must be
calculated from the **training split only**. Validation and test images are
never used for this, so no information about them leaks into the model.
The test set is used only for the final evaluation.

### 3.4 Evaluation (planned)

- Precision, recall and F1-score per class
- Confusion matrices
- Results per cell type (mono / poly)
- **False-negative analysis:** every missed defective cell is inspected
  (cell type, model confidence, whether both models miss it)
- Learned first-layer filters and intermediate feature maps
- Secondary: predictions on the excluded uncertain (1/3, 2/3) cells

## 4. Project structure

```
solar-cell-defect-classification/
├── README.md                 project overview (this file)
├── requirements.txt          Python dependencies
├── .gitignore                files Git should ignore (dataset, caches, ...)
├── src/
│   ├── dataset.py            PyTorch Dataset reading images + split CSV
│   ├── preprocess.py         shared image transforms
│   ├── prepare_labels.py     original ELPV labels -> binary labels (+ validation)
│   ├── split_dataset.py      fixed stratified train/val/test split (+ validation)
│   ├── cnn_components.py     shared CNN building blocks
│   ├── model_baseline.py     3×3 model
│   ├── model_modified.py     5×5 model
│   ├── train.py              training (skeleton)
│   ├── evaluate.py           evaluation (skeleton)
│   └── predict.py            inference (skeleton)
├── notebooks/
│   ├── dataset_preparation.ipynb
│   ├── experiments.ipynb
│   └── cnn_mechanisms.ipynb
├── data/                     small label/split CSVs + dataset docs (no images)
├── models/                   final trained models (pending)
├── results/                  figures, reports, CSVs (pending)
└── docs/                     proposal and final report PDFs (pending)
```

The empty `models/`, `results/` and `docs/` folders contain a `.gitkeep`
file only so Git keeps the folder; it is not a result.

## 5. Workflow (GitHub + Google Colab)

- **GitHub** holds the code, the notebooks and the final outputs.
- **Google Colab** provides the GPU. Each notebook starts by cloning this
  repository, installing `requirements.txt`, and cloning ELPV into
  `/content/elpv-dataset` (outside this repo, so images are never committed).
- The scripts need the folder **inside** ELPV that contains `labels.csv`:
  `/content/elpv-dataset/src/elpv_dataset/data`. The notebooks find this
  folder automatically. When running a script by hand, pass it as
  `--elpv-dir`, for example:

  ```bash
  python -m src.prepare_labels --elpv-dir /content/elpv-dataset/src/elpv_dataset/data
  python -m src.split_dataset
  ```

- Logic lives in `src/`; notebooks only call it and display results.
- Notebook order: `dataset_preparation` → `experiments` → `cnn_mechanisms`.

## 6. Reproducibility

Mechanisms already written in the code (not yet run on ELPV):
- **Fixed data split:** `src/split_dataset.py` uses a fixed seed (42), so the
  same input always gives the same split (confirmed on synthetic data). The
  resulting file `data/dataset_splits.csv` **does not exist yet**; it will be
  created once in Colab and then committed, so every run uses exactly the
  same images.
- **Shared settings:** one `TrainConfig` and one set of transforms for both models.
- **Seeds:** `set_seed()` in `src/train.py` fixes the Python, NumPy and PyTorch
  random generators.

Planned (not implemented yet):
- Record the exact library versions (`pip freeze`) and the Colab GPU type
  for each experiment run.
- Stricter GPU determinism (cuDNN settings and seeded data loading).
- Repeat each model with several seeds (0, 1, 2) and report mean ± standard
  deviation, because small differences between GPU runs can remain even
  with fixed seeds.

`requirements.txt` uses minimum versions (`>=`) rather than exact pins so that
installing it in Colab does not replace Colab's GPU build of PyTorch; the
exact versions actually used are what will be recorded.

## 7. Output checklist

Legend for outputs: ⏳ pending · ✅ produced by a real run on the ELPV dataset

So far, **no output is ✅**.

**Data**
- ⏳ `data/binary_labels.csv`
- ⏳ `data/dataset_splits.csv`
- ⏳ real statistics in `data/dataset_info.md`

**Models**
- ⏳ `models/baseline_model.pth` (3×3)
- ⏳ `models/modified_model.pth` (5×5)

**Results**
- ⏳ `results/dataset_samples.png`
- ⏳ `results/class_distribution.png`
- ⏳ `results/training_curves.png`
- ⏳ `results/confusion_matrices.png`
- ⏳ `results/classification_reports.txt`
- ⏳ `results/learned_filters.png`
- ⏳ `results/feature_maps.png`
- ⏳ `results/prediction_examples.png`
- ⏳ `results/false_positives.png`
- ⏳ `results/false_negatives.png`
- ⏳ `results/cell_type_comparison.csv`
- ⏳ `results/uncertain_label_predictions.csv`
- ⏳ `results/experiments.csv`

**Documents**
- ⏳ `docs/project_proposal.pdf`
- ⏳ `docs/final_report.pdf`

**Code** (separate legend, because code status is not an output):
📝 written and syntax-checked · 🧪 also logic-tested on synthetic data ·
⏳ not yet implemented. **No code has been run on the real ELPV dataset.**

- 🧪 `src/prepare_labels.py`: label preparation and validation
- 🧪 `src/split_dataset.py`: 70/15/15 stratified split and validation
- 📝 `src/dataset.py`, `src/preprocess.py`: data loading and transforms
- 📝 `src/cnn_components.py`, `src/model_baseline.py`, `src/model_modified.py`: model definitions
- 📝 `notebooks/*.ipynb`: valid notebook files, not yet run
- ⏳ training loop (`src/train.py`)
- ⏳ evaluation (`src/evaluate.py`)
- ⏳ prediction (`src/predict.py`)
- ⏳ filter and feature-map visualization

## 8. Results

*No results yet. This section will only contain numbers produced by real
runs of the code in this repository.*

## 9. Known limitations (to be discussed in the report)

- **Module leakage (open question).** ELPV's cells come from 44 modules, but
  the dataset does not say which module each cell belongs to. Our split is
  made per cell, so cells from the same module can appear in both training
  and test sets, which may make absolute test scores optimistic. Both models
  share the identical split, so the 3×3 vs 5×5 comparison stays fair. We do
  not invent module IDs or treat file order as evidence of modules; whether
  module membership can be recovered needs further investigation.
- Class imbalance between functional and defective cells (to be quantified).
- The 5×5 model has more parameters than the 3×3 model.
- Expert annotations are subjective.
