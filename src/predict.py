"""
predict.py
==========
Use a trained model to classify images. STATUS: skeleton only.
No model has been trained yet, so no predictions exist.

Two planned uses
----------------
1. Classify a single solar-cell image (for demonstration).
2. Secondary analysis: run both trained models on the UNCERTAIN cells
   (original defect probability 1/3 or 2/3) that were EXCLUDED from the
   main experiment, and save results/uncertain_label_predictions.csv.
   This shows how the models behave on borderline cases. These numbers
   are reported separately and are never mixed into the main metrics.
"""

from __future__ import annotations


def load_trained_model(model_name: str, checkpoint_path: str, device):
    """Build the 3x3 or 5x5 model and load trained weights. NOT IMPLEMENTED YET."""
    raise NotImplementedError


def predict_image(model, image_path: str, device) -> dict:
    """Return the predicted label and probability of 'defective' for one
    image. NOT IMPLEMENTED YET."""
    raise NotImplementedError


def predict_uncertain_cells(model, labels_csv: str, elpv_dir: str, device):
    """Predict every row of binary_labels.csv where in_main_experiment is
    False (probability 1/3 or 2/3). NOT IMPLEMENTED YET."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit("predict.py is a skeleton: prediction is not implemented yet.")
