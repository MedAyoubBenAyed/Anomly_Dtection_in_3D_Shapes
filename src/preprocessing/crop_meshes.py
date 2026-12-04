"""Spherical mesh cropping, label transfer, island cleanup, and PLY point-cloud export."""

import json
import os
from multiprocessing import Pool

import numpy as np
import torch
import trimesh
from pytorch3d.ops import sample_farthest_points
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


def load_data(obj_path: str, json_path: str):
    # Load the 3D jaw mesh and the tooth label for each vertex
    mesh = trimesh.load_mesh(obj_path, process=False)
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    labels = np.array(data["labels"])

    assert len(labels) == len(mesh.vertices), (
        f"MISMATCH in {obj_path}: {len(labels)} labels vs "
        f"{len(mesh.vertices)} vertices -- mesh/label indices are NOT aligned."
    )
    return mesh, labels


def build_knn(vertices: np.ndarray) -> NearestNeighbors:
    # Build a fast nearest-neighbor lookup to copy labels onto cropped points
    knn = NearestNeighbors(n_neighbors=3)
    knn.fit(vertices)
    return knn


def fps_order(points: np.ndarray, k: int | None = None) -> list[int]:
    # Pick crop centers spread far apart across the teeth instead of clumping together
    n = len(points)
    k = n if k is None else min(k, n)
    pts = torch.tensor(points, dtype=torch.float32).unsqueeze(0)
    _, idx = sample_farthest_points(pts, K=k)
    return idx.squeeze(0).tolist()


def mesh_to_pointcloud(mesh: trimesh.Trimesh, n_samples: int = 1024) -> np.ndarray:
    # Turn a cropped 3D mesh into a fixed number of evenly spaced points
    points = mesh.sample(n_samples * 4)
    points_t = torch.tensor(points, dtype=torch.float32).unsqueeze(0)
    pointcloud, _ = sample_farthest_points(points_t, K=n_samples)
    return pointcloud.squeeze(0).numpy().astype("float32")


def crop_mesh(
    mesh: trimesh.Trimesh,
    triangle_centers: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> trimesh.Trimesh | None:
    # Cut out a small ball-shaped piece of the mesh around a center point
    distances = np.sqrt(np.sum((triangle_centers - center) ** 2, axis=1))
    mask = distances < radius
    if mask.sum() == 0:
        return None
    result = mesh.submesh([mask])
    if len(result) == 0:
        return None
    crop = result[0]
    return crop if len(crop.vertices) >= 10 else None


def clean_small_islands(
    crop: trimesh.Trimesh,
    vertex_labels: np.ndarray,
    min_fraction: float = 0.05,
    min_absolute: int = 10,
    max_passes: int = 3,
) -> np.ndarray:
    # Fix tiny stray label spots by giving them the label of their neighbors
    vertex_labels = vertex_labels.copy()
    n = len(vertex_labels)
    edges = crop.edges_unique
    min_size = max(min_absolute, int(min_fraction * n))

    for _ in range(max_passes):
        same_label = vertex_labels[edges[:, 0]] == vertex_labels[edges[:, 1]]
        same_edges = edges[same_label]
        data = np.ones(len(same_edges))
        adj = coo_matrix((data, (same_edges[:, 0], same_edges[:, 1])), shape=(n, n))
        adj = adj + adj.T
        _, comp_ids = connected_components(adj, directed=False)

        unique_comps, comp_sizes = np.unique(comp_ids, return_counts=True)
        small_comps = unique_comps[comp_sizes < min_size]
        if len(small_comps) == 0:
            break

        changed = False
        for comp_id in small_comps:
            comp_mask = comp_ids == comp_id
            neighbor_labels = [
                vertex_labels[nb]
                for v in np.where(comp_mask)[0]
                for nb in crop.vertex_neighbors[v]
                if not comp_mask[nb]
            ]
            if neighbor_labels:
                new_label = np.bincount(neighbor_labels).argmax()
                if new_label != vertex_labels[comp_mask][0]:
                    changed = True
                vertex_labels[comp_mask] = new_label

        if not changed:
            break

    return vertex_labels


def is_valid_crop(
    vertex_labels: np.ndarray, min_teeth: int = 1, max_teeth: int = 2
) -> bool:
    # Keep only crops that have between min_teeth and max_teeth distinct teeth
    tooth_labels = [lbl for lbl in np.unique(vertex_labels) if lbl != 0]
    return min_teeth <= len(tooth_labels) <= max_teeth


def label_crop(
    crop: trimesh.Trimesh,
    labels: np.ndarray,
    knn: NearestNeighbors,
    min_fraction: float = 0.05,
    min_absolute: int = 10,
) -> np.ndarray:
    # Copy tooth labels onto the crop and clean up tiny stray spots
    _, indices = knn.kneighbors(crop.vertices)
    vertex_labels = labels[indices[:, 0]]
    return clean_small_islands(crop, vertex_labels, min_fraction, min_absolute)


def write_ply_points(points: np.ndarray, path: str) -> None:
    # Save the point cloud as a compact binary .ply file
    cloud = trimesh.points.PointCloud(points)
    cloud.export(path, file_type="ply", encoding="binary")


def process_patient(args: tuple) -> None:
    # Crop one patient's jaw into valid point clouds and save them as .ply files
    (
        jaw,
        patient_id,
        input_dir,
        output_dir,
        crop_radius,
        min_teeth,
        max_teeth,
        gencive_threshold,
        n_samples,
    ) = args

    obj_path = os.path.join(input_dir, jaw, patient_id, f"{patient_id}_{jaw}.obj")
    json_path = os.path.join(input_dir, jaw, patient_id, f"{patient_id}_{jaw}.json")

    if not os.path.exists(obj_path) or not os.path.exists(json_path):
        print(f"[WARN] Missing: {patient_id} ({jaw}), skipping.")
        return

    mesh, labels = load_data(obj_path, json_path)
    knn = build_knn(mesh.vertices)
    patient_dir = os.path.join(output_dir, jaw, patient_id)
    os.makedirs(patient_dir, exist_ok=True)

    triangle_centers = mesh.triangles_center
    teeth_mask = labels != 0
    teeth_points = mesh.vertices[teeth_mask]

    if len(teeth_points) == 0:
        print(f"[WARN] No teeth found: {patient_id} ({jaw}), skipping.")
        return

    teeth_tree = cKDTree(teeth_points)
    order = fps_order(teeth_points)

    uncovered = set(range(len(teeth_points)))
    crop_id = 0

    for i in order:
        if i not in uncovered:
            continue

        crop_center = teeth_points[i]
        crop = crop_mesh(mesh, triangle_centers, crop_center, crop_radius)
        if crop is None:
            uncovered.discard(i)
            continue

        vertex_labels = label_crop(crop, labels, knn)

        gencive_mask = vertex_labels == 0
        gencive_ratio = gencive_mask.sum() / len(vertex_labels)

        if 0 < gencive_ratio < gencive_threshold:
            tooth_labels = vertex_labels[~gencive_mask]
            if len(tooth_labels) > 0:
                most_common_tooth = np.bincount(tooth_labels).argmax()
                vertex_labels = vertex_labels.copy()
                vertex_labels[gencive_mask] = most_common_tooth

        if not is_valid_crop(vertex_labels, min_teeth=min_teeth, max_teeth=max_teeth):
            uncovered.discard(i)
            continue

        pointcloud = mesh_to_pointcloud(crop, n_samples)
        covered_idx = teeth_tree.query_ball_point(crop_center, crop_radius)

        crop_id += 1
        filename = f"{crop_id:04d}_" + "_".join(map(str, np.unique(vertex_labels)))
        write_ply_points(pointcloud, os.path.join(patient_dir, f"{filename}.ply"))
        uncovered.difference_update(covered_idx)


def run_cropping(
    input_dir: str,
    output_dir: str,
    crop_radius: float = 3.0,
    min_teeth: int = 1,
    max_teeth: int = 2,
    gencive_threshold: float = 0.05,
    n_samples: int = 1024,
    seed: int = 42,
    n_workers: int = 4,
) -> None:
    # Run mesh cropping across all patients using multiple CPU workers
    torch.manual_seed(seed)

    tasks = []
    for jaw in ["lower", "upper"]:
        jaw_dir = os.path.join(input_dir, jaw)
        if not os.path.exists(jaw_dir):
            print(f"[WARN] {jaw_dir} not found, skipping.")
            continue
        for patient_id in os.listdir(jaw_dir):
            tasks.append(
                (
                    jaw,
                    patient_id,
                    input_dir,
                    output_dir,
                    crop_radius,
                    min_teeth,
                    max_teeth,
                    gencive_threshold,
                    n_samples,
                )
            )

    print(f"Total patients: {len(tasks)}")
    with Pool(processes=n_workers) as pool:
        list(tqdm(pool.imap(process_patient, tasks), total=len(tasks), desc="Cropping"))

    print(f"\n[DONE] -> {output_dir}")
