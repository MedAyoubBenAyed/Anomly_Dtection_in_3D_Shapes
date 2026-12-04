# 3D Dental Point Cloud Classification

End-to-end, reproducible pipeline for **3D dental mesh cropping, point-cloud classification, and inference**

The pipeline takes raw intraoral 3D dental arch meshes (`.obj` + per-vertex FDI `.json` labels), extracts local spherical tooth/gingiva crops as fixed-size point clouds (`.ply`), and trains/evaluates 3D deep learning classifiers (**PointNet**, **Point Transformer**, and **Point Cloud Transformer (PCT)**) to classify local crop composition (e.g., `dent`, `dent_gencive`, `dent_dent`, `dent_dent_gencive`).

---

## Project Structure

```text
3D_Anomalie/
├── configs/
│   ├── cropping.yaml               # Mesh cropping hyperparameters & paths
│   └── train_pct.yaml              # Training, split, and model hyperparameters
├── notebooks/                      # Original Kaggle notebooks preserved for reference
│   ├── cropping.ipynb
│   ├── pointcloud-transformer.ipynb
│   └── inference-for-pointcloud-transformer.ipynb
├── scripts/
│   ├── preprocess.py               # Step 1: Spherical mesh cropping -> .ply point clouds
│   ├── train.py                    # Step 2: Split, normalize, cache HDF5, train & evaluate
│   └── infer.py                    # Step 3: Run inference on test.h5 & export predictions CSV
├── src/
│   ├── data/
│   │   ├── dataset.py              # File collection, label parsing, class mapping, DentalDataset
│   │   ├── split.py                # Stratified train/val/test split & manifest.json
│   │   └── h5_cache.py             # Train-only normalization fitting & HDF5 caching
│   ├── models/
│   │   ├── pointnet.py             # PointNet baseline
│   │   ├── point_transformer.py    # Lightweight self-attention Point Transformer
│   │   └── pct.py                  # Full Point Cloud Transformer (Guo et al., 2021)
│   ├── preprocessing/
│   │   └── crop_meshes.py          # Spherical cropping, KNN label transfer, island cleanup, FPS
│   ├── training/
│   │   └── engine.py               # Class weighting, train/val loops, checkpointing, CSV logging
│   └── utils/
│       └── seed.py                 # Deterministic seeding (Python, NumPy, PyTorch, DataLoader)
├── requirements.txt
└── .gitignore
```

---

## Pipeline Overview

### 1. Preprocessing (`scripts/preprocess.py`)
Converts full-arch 3D dental meshes into clean, fixed-size (`1024` points) binary `.ply` point clouds:
- **Farthest Point Sampling (FPS)** orders tooth vertices so spherical crop centers (`radius = 3.0 mm`) are evenly distributed across the dental arch.
- **KNN Label Transfer & Island Cleanup**: transfers per-vertex FDI labels (`0` = gingiva, `11–48` = tooth FDI) from the original mesh and merges small isolated label islands (`< 5%` or `< 10` vertices) into their surrounding majority label.
- **Validation**: filters out pure-gingiva crops (`min_teeth = 1`) and overly crowded crops (`max_teeth = 2`), and removes negligible gingiva (`< 5%`).
- **Export**: samples `1024` points via FPS and writes binary `.ply` files under `<output_dir>/<jaw>/<patient_id>/`.

### 2. Training & Evaluation (`scripts/train.py`)
- **Stratified Split** (`70% / 15% / 15%` train/val/test) with a fixed seed (`42`).
- **Train-Only Normalization**: computes the global max L2 norm on centered training point clouds only (preventing data leakage).
- **HDF5 Caching**: precomputes normalized point clouds into `h5_cache/{train,val,test}.h5` for fast epoch iteration.
- **Models** (selectable via `model_type` in config or `--model-type`):
  - `pointnet`: per-point MLP + global max pooling.
  - `point_transformer`: multi-head self-attention encoder + mean/max pooling.
  - `pct`: Point Cloud Transformer with `sample_and_group`, `Local_op`, and 4 `SA_Layer` Offset-Attention blocks.
- **Class Imbalance**: uses inverse-frequency `CrossEntropyLoss` weights computed from the training split only.
- **Resumable Training**: saves `last_checkpoint.pth` every epoch and `best_checkpoint.pth` whenever validation accuracy improves.

### 3. Inference (`scripts/infer.py`)
Loads `best_checkpoint.pth`, `class_to_idx.json`, and `h5_cache/test.h5` from a training run directory, prints overall accuracy and per-class precision/recall/F1, and exports `test_predictions.csv` with true/predicted labels and confidence scores.

---

## Traceability & Reproducibility

Every training run writes a self-contained output directory (e.g. `outputs/dental_pct_run/`) containing:

| Artifact | Purpose |
| :--- | :--- |
| `manifest.json` | Exact train/val/test file lists, random seed, split ratios, and class distributions |
| `normalization.json` | Global scale factor and confirmation that it was fit on `train` only |
| `class_to_idx.json` | Deterministic mapping between structural class names and integer indices |
| `history.csv` | Per-epoch `train_loss`, `train_acc`, `val_loss`, `val_acc`, and `lr` |
| `best_checkpoint.pth` | Model, optimizer, and scheduler state at highest validation accuracy |
| `last_checkpoint.pth` | Latest epoch state for resuming interrupted runs |
| `h5_cache/` | Precomputed `train.h5`, `val.h5`, and `test.h5` |
| `test_predictions.csv` | Per-sample test predictions, ground truth, and confidence scores |

---

## Setup & Usage

### Installation
```bash
pip install -r requirements.txt
```
> **Note:** `pytorch3d` requires a CUDA-compatible PyTorch installation (e.g. on Linux/Kaggle/Colab with `gcc`/`nvcc`).

### 1. Preprocess Raw Meshes
Edit `configs/cropping.yaml` or pass overrides:
```bash
python scripts/preprocess.py --config configs/cropping.yaml --input-dir data/raw --output-dir data/cropped_dataset
```

### 2. Train a Model
Edit `configs/train_pct.yaml` or pass overrides:
```bash
python scripts/train.py --config configs/train_pct.yaml --model-type pct
```

### 3. Run Inference on the Test Set
```bash
python scripts/infer.py --run-dir outputs/dental_pct_run --model-type pct
```
