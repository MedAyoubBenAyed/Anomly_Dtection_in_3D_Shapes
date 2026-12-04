"""Training, validation, class-weighting, checkpointing, and CSV logging utilities."""

import csv
import os
from collections import Counter

import torch
from tqdm import tqdm

from src.data.dataset import extract_labels, get_class


def compute_weights(
    files: list[tuple[str, str, str]], class_to_idx: dict[str, int]
) -> torch.Tensor:
    # Give rare classes higher weight so the model doesn't ignore them
    counts = Counter(get_class(extract_labels(os.path.basename(p))) for p, _, _ in files)
    total = sum(counts.values())
    num_classes = len(class_to_idx)
    weights = [total / (num_classes * counts[cls]) for cls in sorted(class_to_idx.keys())]
    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(model, loader, optimizer, criterion, device) -> tuple[float, float]:
    # Run one full pass over the training data and update model weights
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for points, labels in tqdm(loader, desc="Train", leave=False):
        points, labels = points.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(points)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * points.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device) -> tuple[float, float]:
    # Check model loss and accuracy without updating weights
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for points, labels in tqdm(loader, desc="Val", leave=False):
        points, labels = points.to(device), labels.to(device)
        outputs = model(points)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * points.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, 100.0 * correct / total


def save_checkpoint(path: str, model, optimizer, scheduler, epoch: int, best_val_acc: float, history: list) -> None:
    # Save model and training state to disk so we can resume later
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "history": history,
        },
        path,
    )


def load_checkpoint(path: str, model, optimizer, scheduler, device):
    # Restore model and training state from a saved checkpoint
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = ckpt["epoch"] + 1
    best_val_acc = ckpt["best_val_acc"]
    history = ckpt.get("history", [])
    print(f"Resumed from {path} (epoch {start_epoch}, best_val_acc={best_val_acc:.2f}%)")
    return start_epoch, best_val_acc, history


def append_history_csv(history_path: str, row: dict) -> None:
    # Add one epoch's metrics as a new row in history.csv
    file_exists = os.path.exists(history_path)
    with open(history_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
