from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import model_baseline, model_modified
from src.dataset import ELPVDataset
from src.preprocess import get_train_transforms, get_eval_transforms
from src.evaluate import compute_metrics


@dataclass(frozen=True)
class TrainConfig:
    splits_csv: str = "data/dataset_splits.csv"
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    use_class_weights: bool = True
    selection_metric: str = "val_f1_defective"
    decision_threshold: float = 0.5
    num_workers: int = 0
    seeds: tuple = (42,)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


MODEL_BUILDERS = {
    model_baseline.MODEL_NAME: model_baseline.build_model,
    model_modified.MODEL_NAME: model_modified.build_model,
}


def get_model_builder(name: str):
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}. Choose from {list(MODEL_BUILDERS)}.")
    return MODEL_BUILDERS[name]


def train(model_name: str, elpv_dir: str, seed: int, config: TrainConfig = TrainConfig()):
    set_seed(seed)
    device = get_device()

    train_dataset = ELPVDataset(
        config.splits_csv, elpv_dir, "train", get_train_transforms()
    )
    val_dataset = ELPVDataset(
        config.splits_csv, elpv_dir, "val", get_eval_transforms()
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=(device.type == "cuda")
    )

    # Calculate class weights using TRAINING labels only.
    labels = train_dataset.records["binary_label"].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both classes must be present in the training split.")

    weights = torch.tensor(
        len(labels) / (2.0 * counts),
        dtype=torch.float32,
        device=device
    ) if config.use_class_weights else None

    model = get_model_builder(model_name)().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    if config.optimizer.lower() != "adam":
        raise ValueError("This implementation currently supports Adam only.")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    checkpoint_path = output_dir / f"{model_name}_seed{seed}_model.pth"
    history = []
    best_f1 = -1.0
    best_epoch = 0

    print(f"\nTraining {model_name} | seed={seed} | device={device}")
    print(f"Training class counts: {counts.tolist()}")
    print(f"Class weights: {weights.tolist() if weights is not None else 'None'}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        # Validation: no gradient updates.
        model.eval()
        val_loss_total = 0.0
        val_true, val_pred = [], []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets_device = targets.to(device)
                logits = model(images)
                loss = criterion(logits, targets_device)

                val_loss_total += loss.item() * targets.size(0)
                probs = torch.softmax(logits, dim=1)[:, 1]
                predictions = (
                    probs >= config.decision_threshold
                ).long()

                val_true.extend(targets.numpy().tolist())
                val_pred.extend(predictions.cpu().numpy().tolist())

        val_loss = val_loss_total / len(val_dataset)
        metrics = compute_metrics(val_true, val_pred)
        val_f1 = metrics["f1"]

        row = {
            "model": model_name,
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_precision_defective": metrics["precision"],
            "val_recall_defective": metrics["recall"],
            "val_f1_defective": val_f1,
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_precision={metrics['precision']:.4f} | "
            f"val_recall={metrics['recall']:.4f} | "
            f"val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save({
                "model_name": model_name,
                "seed": seed,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_f1_defective": best_f1,
                "config": config.__dict__,
            }, checkpoint_path)

    history_path = results_dir / f"{model_name}_seed{seed}_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    print(f"\nBest validation F1: {best_f1:.4f} at epoch {best_epoch}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {history_path}")

    return {
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
    }
