import numpy as np
import torch
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    classification_report
)

CLASS_NAMES = ("non-defective", "defective")
DEFECTIVE_LABEL = 1


def predict_split(model, loader, device):
    model.eval()
    y_true, y_pred, probabilities = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            predictions = (probs >= 0.5).long()

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())
            probabilities.extend(probs.cpu().numpy().tolist())

    return (
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(probabilities)
    )


def compute_metrics(y_true, y_pred):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true, y_pred,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    }


def find_false_negatives(records, y_true, y_pred, probabilities):
    results = []

    for index, (true_label, predicted_label, probability) in enumerate(
        zip(y_true, y_pred, probabilities)
    ):
        if int(true_label) == 1 and int(predicted_label) == 0:
            record = records[index]
            if hasattr(record, "to_dict"):
                record = record.to_dict()
            else:
                record = dict(record)

            record["predicted_defective_probability"] = float(probability)
            results.append(record)

    return results
