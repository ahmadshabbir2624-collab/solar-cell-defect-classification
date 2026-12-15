
# Solar Cell Defect Classification

CNN-based binary classification of defective and non-defective solar cells using the ELPV dataset.

## Research Objective

Compare two CNN architectures to investigate the effect of convolution kernel size:

- Baseline: 3×3 kernels
- Modified: 5×5 kernels

## Dataset

Source: [ELPV Dataset](https://github.com/zae-bayern/elpv-dataset)

- Total images: 2,624
- Image size: 300 × 300 grayscale
- Cell types: mono and poly

Original defect probability annotations:

| Probability | Images | Treatment |
|---|---:|---|
| 0 | 1,508 | Non-defective |
| 1/3 | 295 | Excluded as uncertain |
| 2/3 | 106 | Excluded as uncertain |
| 1 | 715 | Defective |

The main experiment uses 2,223 images. The 401 uncertain images are excluded.

## Dataset Split

Stratified split using seed 42:

| Split | Total | Non-defective | Defective |
|---|---:|---:|---:|
| Training | 1,556 | 1,056 | 500 |
| Validation | 333 | 226 | 107 |
| Test | 334 | 226 | 108 |

## Preprocessing

- Grayscale images resized to 300 × 300.
- Random horizontal and vertical flips during training.
- Tensor conversion.
- Normalization using training-set statistics:
  - Mean: 0.593547
  - Standard deviation: 0.161286

Class-weighted cross-entropy was used.

## CNN Architecture

Both models use four convolution blocks with 16, 32, 64 and 128 channels, followed by global average pooling, dropout and a two-class linear classifier.

The only intended architectural change is kernel size.

| Property | Baseline | Modified |
|---|---:|---:|
| Kernel | 3×3 | 5×5 |
| Parameters | 97,650 | 269,938 |

## Training Configuration

| Setting | Value |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Epochs | 30 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Seed | 42 |
| Loss | Weighted cross-entropy |
| Decision threshold | 0.5 |

One seed was used for each architecture.

## Validation Results

| Model | Best epoch | Best validation F1 |
|---|---:|---:|
| Baseline 3×3 | 30 | 0.6585 |
| Modified 5×5 | 13 | 0.6774 |

## Test Results

Defective-class metrics:

| Metric | Baseline 3×3 | Modified 5×5 |
|---|---:|---:|
| Accuracy | 77% | 75% |
| Precision | 0.6096 | 0.5878 |
| Recall | 0.8241 | 0.8056 |
| F1-score | 0.7008 | 0.6797 |

### Confusion Matrices

Rows are actual classes; columns are predicted classes.

Baseline 3×3:

| | Predicted non-defective | Predicted defective |
|---|---:|---:|
| Actual non-defective | 169 | 57 |
| Actual defective | 19 | 89 |

Modified 5×5:

| | Predicted non-defective | Predicted defective |
|---|---:|---:|
| Actual non-defective | 165 | 61 |
| Actual defective | 21 | 87 |

### False Negatives

- Baseline: 19
- Modified: 21

The baseline model performed better on the test set across the reported metrics.

The 5×5 model achieved a higher best validation F1, but this did not translate into better test performance.

## Visualizations

Generated outputs include:

- Learned filters for both models.
- Intermediate feature maps for both models.
- Confusion matrices.
- False-positive and false-negative records.
- Training histories and test predictions.

See the `results/` directory.

## Limitations

- Only one random seed was used for each model.
- The split is performed at cell level. Module-level leakage cannot be ruled out because module IDs are not available in the current split.
- The comparison uses one fixed test set.
- Uncertain annotation samples were excluded from the main experiment.
- Further experiments are needed to assess result stability.

## Repository Structure

- `src/`: dataset, preprocessing, models, training and evaluation code.
- `notebooks/`: Colab research notebooks.
- `data/`: binary labels and dataset splits.
- `models/`: trained model checkpoints.
- `results/`: metrics, predictions, visualizations and training histories.
- `docs/`: project documentation.

## Dataset Reference

ELPV Dataset: https://github.com/zae-bayern/elpv-dataset

The dataset is distributed under CC BY-NC-SA 4.0. Original images are not included in this repository.
