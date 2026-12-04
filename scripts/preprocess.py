"""CLI entry point for spherical 3D dental mesh cropping."""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import run_cropping


def parse_args():
    parser = argparse.ArgumentParser(description="Crop 3D dental meshes into fixed-size PLY point clouds.")
    parser.add_argument("--config", type=str, default="configs/cropping.yaml", help="Path to YAML config.")
    parser.add_argument("--input-dir", type=str, default=None, help="Override input_dir from config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output_dir from config.")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_cropping(
        input_dir=args.input_dir or cfg["input_dir"],
        output_dir=args.output_dir or cfg["output_dir"],
        crop_radius=cfg.get("crop_radius", 3.0),
        min_teeth=cfg.get("min_teeth", 1),
        max_teeth=cfg.get("max_teeth", 2),
        gencive_threshold=cfg.get("gencive_threshold", 0.05),
        n_samples=cfg.get("n_samples", 1024),
        seed=cfg.get("seed", 42),
        n_workers=cfg.get("n_workers", 4),
    )


if __name__ == "__main__":
    main()
