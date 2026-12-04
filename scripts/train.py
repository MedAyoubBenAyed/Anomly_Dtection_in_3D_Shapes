"""CLI entry point for training and evaluating point-cloud dental classifiers."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (
    DentalDataset,
    H5Dataset,
    build_class_mapping,
    build_h5_cache,
    build_manifest,
    collect_files,
    compute_norm_scale,
    stratified_split,
)
from src.models import build_model
from src.training import (
    append_history_csv,
    compute_weights,
    load_checkpoint,
    save_checkpoint,
    train_epoch,
    validate,
)
from src.utils import seed_worker, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train PointNet / PointTransformer / PCT on dental crops.")
    parser.add_argument("--config", type=str, default="configs/train_pct.yaml", help="Path to YAML config.")
    parser.add_argument("--root-dir", type=str, default=None, help="Override root_dir from config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output_dir from config.")
    parser.add_argument("--model-type", type=str, default=None, choices=["pointnet", "point_transformer", "pct"])
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    root_dir = args.root_dir or cfg["root_dir"]
    model_type = args.model_type or cfg.get("model_type", "pct")
    output_dir = args.output_dir or cfg.get("output_dir", f"outputs/dental_{model_type}_run")
    n_samples = cfg.get("n_samples", 1024)
    batch_size = cfg.get("batch_size", 32)
    num_epochs = cfg.get("num_epochs", 50)
    lr = cfg.get("lr", 0.001)
    weight_decay = cfg.get("weight_decay", 1e-4)
    num_workers = cfg.get("num_workers", 2)
    split_cfg = cfg.get("split", {"train": 0.70, "val": 0.15, "test": 0.15})

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "manifest.json")
    norm_path = os.path.join(output_dir, "normalization.json")
    class_mapping_path = os.path.join(output_dir, "class_to_idx.json")
    best_ckpt = os.path.join(output_dir, "best_checkpoint.pth")
    last_ckpt = os.path.join(output_dir, "last_checkpoint.pth")
    history_csv = os.path.join(output_dir, "history.csv")

    set_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_files = collect_files(root_dir)
    if not all_files:
        raise FileNotFoundError(f"No .obj or .ply files found under {root_dir}")

    class_to_idx = build_class_mapping(all_files)
    num_classes = len(class_to_idx)

    train_files, val_files, test_files = stratified_split(
        all_files,
        class_to_idx,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=seed,
    )
    print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

    build_manifest(
        train_files,
        val_files,
        test_files,
        class_to_idx,
        seed,
        (split_cfg["train"], split_cfg["val"], split_cfg["test"]),
        manifest_path,
    )
    with open(class_mapping_path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    train_dataset_raw = DentalDataset(train_files, class_to_idx, n_samples=n_samples, norm_scale=None, split_name="train")
    norm_scale = compute_norm_scale(train_dataset_raw)
    with open(norm_path, "w", encoding="utf-8") as f:
        json.dump({"scale": norm_scale, "fitted_on": "train"}, f, indent=2)

    h5_dir = os.path.join(output_dir, "h5_cache")
    os.makedirs(h5_dir, exist_ok=True)
    train_h5 = os.path.join(h5_dir, "train.h5")
    val_h5 = os.path.join(h5_dir, "val.h5")
    test_h5 = os.path.join(h5_dir, "test.h5")

    build_h5_cache(train_files, class_to_idx, norm_scale, n_samples, train_h5, desc="train")
    build_h5_cache(val_files, class_to_idx, norm_scale, n_samples, val_h5, desc="val")
    build_h5_cache(test_files, class_to_idx, norm_scale, n_samples, test_h5, desc="test")

    train_loader = DataLoader(
        H5Dataset(train_h5),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        worker_init_fn=seed_worker,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(H5Dataset(val_h5), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(H5Dataset(test_h5), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = build_model(model_type, num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_type} ({n_params:,} parameters)")

    weights = compute_weights(train_files, class_to_idx).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    start_epoch, best_val_acc, history = 0, 0.0, []
    if os.path.exists(last_ckpt):
        start_epoch, best_val_acc, history = load_checkpoint(last_ckpt, model, optimizer, scheduler, device)

    for epoch in range(start_epoch, num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(best_ckpt, model, optimizer, scheduler, epoch, best_val_acc, history)
            print(f"Best checkpoint updated at epoch {epoch + 1} (val_acc={val_acc:.2f}%)")

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        append_history_csv(history_csv, row)
        save_checkpoint(last_ckpt, model, optimizer, scheduler, epoch, best_val_acc, history)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {row['lr']:.6f}"
        )

    print(f"\nBest Val Accuracy: {best_val_acc:.2f}%")
    best_state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")


if __name__ == "__main__":
    main()
