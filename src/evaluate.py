"""
evaluate.py
===========
Evaluation of trained models on the TEST split. STATUS: skeleton only.
Nothing has been evaluated yet; no results exist.

Planned outputs (created only after real models have been trained)
------------------------------------------------------------------
results/classification_reports.txt   precision, recall, F1 per class
results/confusion_matrices.png       one matrix per model, side by side
results/experiments.csv              one row per (model, seed) run
results/cell_type_comparison.csv     metrics separately for mono / poly
results/prediction_examples.png      correct predictions with confidences
results/false_positives.png          healthy cells predicted as defective
results/false_negatives.png          defective cells predicted as healthy

Why false negatives get special attention
-----------------------------------------
A false negative is a DEFECTIVE cell that the model calls healthy. In a
real inspection this damaged cell would stay in service unnoticed, which
is usually worse than a false alarm. So for each false negative we plan to
record the image path, cell type, original defect probability and the
model's confidence, and to compare which defects each model misses.

Key metric reminder
-------------------
* Precision (defective) = of the cells flagged defective, how many really are
* Recall (defective)    = of the truly defective cells, how many were found
                          (low recall = many false negatives)
* F1                    = balance between precision and recall
"""

from __future__ import annotations

# Class names in label order: index 0 and index 1.
CLASS_NAMES = ("non-defective", "defective")
DEFECTIVE_LABEL = 1


def predict_split(model, loader, device):
    """Run the model on a data split; return true labels, predicted labels
    and predicted probability of 'defective'. NOT IMPLEMENTED YET."""
    raise NotImplementedError


def compute_metrics(y_true, y_pred) -> dict:
    """Precision, recall, F1 and confusion matrix. NOT IMPLEMENTED YET."""
    raise NotImplementedError


def find_false_negatives(records, y_true, y_pred, probabilities):
    """Return metadata of every defective cell predicted as healthy.
    NOT IMPLEMENTED YET."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit("evaluate.py is a skeleton: evaluation is not implemented yet.")
