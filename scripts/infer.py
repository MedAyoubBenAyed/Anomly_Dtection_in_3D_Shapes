"""CLI entry point for running inference on the held-out test HDF5 cache."""

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import H5Dataset
from src.models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on test.h5 using a trained checkpoint.")
    parser.add_argument("--run-dir", type=str, required=True, help="Training output directory (contains best_checkpoint.pth, class_to_idx.json, h5_cache/test.h5).")
    parser.add_argument("--model-type", type=str, default="pct", choices=["pointnet", "point_transformer", "pct"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-csv", type=str, default=None, help="Where to save predictions CSV (defaults to <run-dir>/test_predictions.csv).")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_map_path = os.path.join(args.run_dir, "class_to_idx.json")
    ckpt_path = os.path.join(args.run_dir, "best_checkpoint.pth")
    test_h5_path = os.path.join(args.run_dir, "h5_cache", "test.h5")
    output_csv = args.output_csv or os.path.join(args.run_dir, "test_predictions.csv")

    with open(class_map_path, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model = build_model(args.model_type, num_classes=len(class_to_idx)).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = DataLoader(H5Dataset(test_h5_path), batch_size=args.batch_size, shuffle=False)
    all_preds, all_targets, all_confs = [], [], []

    for points, labels in loader:
        points = points.to(device)
        logits = model(points)
        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.tolist())
        all_confs.extend(confs.cpu().tolist())

    acc = accuracy_score(all_targets, all_preds) * 100.0
    print(f"Test Accuracy: {acc:.2f}% ({len(all_targets)} samples)")
    target_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    print(classification_report(all_targets, all_preds, target_names=target_names, digits=4))

    df = pd.DataFrame(
        {
            "true_idx": all_targets,
            "pred_idx": all_preds,
            "true_class": [idx_to_class[i] for i in all_targets],
            "pred_class": [idx_to_class[i] for i in all_preds],
            "confidence": all_confs,
            "correct": [t == p for t, p in zip(all_targets, all_preds)],
        }
    )
    df.to_csv(output_csv, index=False)
    print(f"Saved predictions to {output_csv}")


if __name__ == "__main__":
    main()
