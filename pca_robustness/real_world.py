"""
Chamfer Distance on Real PLY Point Clouds (RAW vs Centered vs PCA, with optional PCA sign search)

Usage:
  python chamfer_real_ply_signsearch.py --input_dir /path/to/plys --output_dir chamfer_real_out \
      --voxel_size 0.02 --fps_n 4096 --pca_sign_search 1

Expectations:
- The folder contains multiple .ply point clouds of the SAME scene captured from different poses.
- One file MUST be named "default.ply": this is the baseline for comparisons.
- All other .ply files in the folder will be compared against default.ply.

What it does:
- Loads all .ply files from --input_dir (xyz only).
- Preprocesses baseline and each target with voxel -> FPS (fixed n).
- Produces three normalizations per cloud:
    RAW      : no normalization
    Centered : subtract centroid
    PCA      : centroid + PCA rotation (majority-side sign disambiguation)
- Optionally: searches over all 2^3 sign flips on the TARGET PCA axes to minimize Chamfer.
- Computes bidirectional squared Chamfer distances (RAW, Centered, PCA) to the baseline.
- Saves:
    - CSV: chamfer_metrics.csv
    - Overlays per file: {raw|center|pca}.png (baseline vs file)
    - If sign search on: {pca_signbest}.png (best sign flip overlay)
    - Grouped bar chart across files: plots/chamfer_by_file.png

Dependencies:
- numpy, matplotlib
- open3d (preferred) OR plyfile (fallback)
"""

import os
import argparse
import glob
import math
import csv
import numpy as np
import matplotlib.pyplot as plt

# ---------- (Optional) diagnostics for sign disambiguation ----------
def line_distance_sums(centered_points, direction):
    """
    centered_points : (N,3) zero-mean
    direction       : (3,)
    Returns (pos_sum, neg_sum) of squared radial distances to the axis,
    split by sign of projection onto 'direction'.
    """
    v_hat = direction / (np.linalg.norm(direction) + 1e-12)
    dots  = centered_points @ v_hat
    r2 = np.sum(centered_points**2, axis=1) - dots**2
    r2 = np.clip(r2, 0.0, np.inf)
    pos_mask = dots > 0
    neg_mask = dots < 0
    return float(r2[pos_mask].sum()), float(r2[neg_mask].sum())

def squared_distance_sums(centered_points, direction):

    """
    centered_points : (N,3) zero-mean
    direction       : (3,)
    Returns (pos_sum, neg_sum) of squared radial distances to the axis,
    split by sign of projection onto 'direction'.
    """

    v_hat = direction / (np.linalg.norm(direction) + 1e-12)
    dots  = centered_points @ v_hat
    r2 = np.sum(centered_points**2, axis=1)
    r2 = np.clip(r2, 0.0, np.inf)
    pos_mask = dots > 0
    neg_mask = dots < 0

    return float(r2[pos_mask].sum()), float(r2[neg_mask].sum())

# ---------- PLY loading (Open3D -> plyfile fallback) ----------

def load_ply_points(path):
    """
    Load Nx3 XYZ points from a .ply file.
    Tries Open3D first; falls back to plyfile if not installed.
    """
    # Try Open3D
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(path)
        P = np.asarray(pcd.points, dtype=np.float64)
        if P.ndim == 2 and P.shape[1] >= 3:
            return P[:, :3]
    except Exception:
        pass

    # Fallback: plyfile
    try:
        from plyfile import PlyData
        ply = PlyData.read(path)
        v = ply['vertex']
        x = np.array(v['x'], dtype=np.float64)
        y = np.array(v['y'], dtype=np.float64)
        z = np.array(v['z'], dtype=np.float64)
        P = np.stack([x, y, z], axis=1)
        return P
    except Exception as e:
        raise RuntimeError(f"Failed to load PLY: {path}\n{e}")

# ---------- Downsampling (voxel -> FPS) ----------

def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0 or points.shape[0] == 0:
        return points
    grid = np.floor(points / voxel_size).astype(np.int64)
    keys, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((keys.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inv, points)
    return (sums / counts[:, None]).astype(points.dtype)

def fps_numpy(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    N = points.shape[0]
    if N == 0:
        return points
    n_samples = min(n_samples, N)
    selected = np.zeros(n_samples, dtype=np.int64)
    c = points.mean(axis=0)
    d0 = np.sum((points - c)**2, axis=1)
    idx0 = int(np.argmax(d0)); selected[0] = idx0
    dists = np.sum((points - points[idx0])**2, axis=1)
    for i in range(1, n_samples):
        idx = int(np.argmax(dists)); selected[i] = idx
        dists = np.minimum(dists, np.sum((points - points[idx])**2, axis=1))
    return points[selected]

def voxel_then_fps(points: np.ndarray, voxel_size: float, n_samples: int, seed: int = 0) -> np.ndarray:
    P = voxel_downsample(points, voxel_size)
    # Prefer Open3D FPS if available
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        P2 = np.asarray(pcd.farthest_point_down_sample(n_samples).points)
        return P2
    except Exception:
        return fps_numpy(P, n_samples, seed=seed)

# ---------- PCA canonicalization ----------

def pca_majority_sign(points: np.ndarray):
    if points.shape[0] < 3:
        c = points.mean(axis=0) if points.size else np.zeros(3)
        R = np.eye(3)
        return c, R
    c = points.mean(axis=0)
    X = points - c
    C = (X.T @ X) / max(len(points) - 1, 1)
    vals, vecs = np.linalg.eigh(C)      # ascending
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]               # v1,v2,v3 (columns)

    # majority-side sign disambiguation for v1, v2
    for k in range(2):
        v = vecs[:, k]
        pos, neg = line_distance_sums(X, v)
        if pos < neg:
            vecs[:, k] = -v

    # v3 via cross to improve orthogonality & determinism
    vecs[:, 2] = np.cross(vecs[:, 0], vecs[:, 1])
    vecs[:, 2] /= (np.linalg.norm(vecs[:, 2]) + 1e-12)

    # Enforce right-handedness: det>0
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] = -vecs[:, 2]

    return c, vecs

def canonicalize_none(P: np.ndarray): return P
def canonicalize_center(P: np.ndarray): return P - (P.mean(axis=0) if P.size else 0.0)
def canonicalize_pca(P: np.ndarray):
    c, R = pca_majority_sign(P)
    return (P - c) @ R, (c, R)

# ---------- Chamfer distance (squared) ----------

def chamfer_distance_sq(P: np.ndarray, Q: np.ndarray, batch: int = 10000) -> float:
    if P.size == 0 or Q.size == 0:
        return float('nan')
    def nn_sq(A, B):
        N = A.shape[0]
        mins = np.empty(N, dtype=np.float64)
        for i in range(0, N, batch):
            a = A[i:i+batch]
            a2 = np.sum(a*a, axis=1, keepdims=True)
            b2 = np.sum(B*B, axis=1, keepdims=True).T
            d2 = a2 + b2 - 2.0 * (a @ B.T)
            mins[i:i+len(a)] = np.min(d2, axis=1)
        return float(np.mean(mins))
    return 0.5 * (nn_sq(P, Q) + nn_sq(Q, P))

# ---------- Sign search helpers ----------

_SIGN_CODES = [
    ("+++",( 1,  1,  1)),
    ("++-",( 1,  1, -1)),
    ("+-+",( 1, -1,  1)),
    ("+--",( 1, -1, -1)),
    ("-++",(-1,  1,  1)),
    ("-+-",(-1,  1, -1)),
    ("--+",(-1, -1,  1)),
    ("---",(-1, -1, -1)),
]

def best_pca_sign_flip(P0_can: np.ndarray, Pi_can: np.ndarray):
    """
    Given canonicalized baseline and target (both in their *own* PCA frames),
    try sign flips on the TARGET axes only, pick the one that minimizes Chamfer.
    Returns: (best_dist, best_code, Pi_can_best)
    """
    best = (float('inf'), "+++", Pi_can)
    for code, (sx, sy, sz) in _SIGN_CODES:
        S = np.diag([sx, sy, sz])
        Pi_alt = Pi_can @ S
        d = chamfer_distance_sq(P0_can, Pi_alt)
        if d < best[0]:
            best = (d, code, Pi_alt)
    return best

# ---------- Visualization ----------

def overlay_save(path, P_ref, P_tgt, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111, projection='3d')
    if P_ref.size: ax.scatter(P_ref[:,0], P_ref[:,1], P_ref[:,2], s=1, label="baseline")
    if P_tgt.size: ax.scatter(P_tgt[:,0], P_tgt[:,1], P_tgt[:,2], s=1, label="target")
    ax.set_title(title); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    try:
        allp = np.vstack([P_ref, P_tgt]) if (P_ref.size and P_tgt.size) else (P_ref if P_ref.size else P_tgt)
        ranges = np.ptp(allp, axis=0); mr = ranges.max(); m = allp.mean(axis=0)
        ax.set_xlim(m[0]-mr/2, m[0]+mr/2)
        ax.set_ylim(m[1]-mr/2, m[1]+mr/2)
        ax.set_zlim(m[2]-mr/2, m[2]+mr/2)
    except Exception:
        pass
    ax.legend(loc='upper right')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

# ---------- Main experiment ----------

def run(
    input_dir: str,
    output_dir: str = "chamfer_real_out",
    voxel_size: float = 0.02,
    fps_n: int = 500,
    pca_sign_search: bool = False,
    seed: int = 0
):
    import time
    t0 = time.time()

    ply_files = sorted(glob.glob(os.path.join(input_dir, "*.ply")))
    if not ply_files:
        raise SystemExit(f"No .ply files found in {input_dir}")
    base_path = os.path.join(input_dir, "default.ply")
    if not os.path.exists(base_path):
        raise SystemExit(f'Baseline "default.ply" not found in {input_dir}')

    # Prepare dirs
    plots_dir = os.path.join(output_dir, "plots")
    by_file_dir = os.path.join(output_dir, "by_file")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(by_file_dir, exist_ok=True)

    # Load baseline and preprocess
    P0_full = load_ply_points(base_path)
    if P0_full.shape[0] < 10:
        raise SystemExit(f"Baseline has too few points: {base_path}")

    def preprocess(P):
        return voxel_then_fps(P, voxel_size, fps_n, seed=seed)

    P0p = preprocess(P0_full)

    # Build baseline views
    P0_raw = P0p.copy()
    P0_ctr = canonicalize_center(P0p)
    P0_pca, (c0, R0) = canonicalize_pca(P0p)

    # Process each non-default file
    rows = []
    for path in ply_files:
        if os.path.abspath(path) == os.path.abspath(base_path):
            continue
        name = os.path.splitext(os.path.basename(path))[0]

        P_full = load_ply_points(path)
        if P_full.shape[0] < 10:
            rows.append({"file": name, "N": int(P_full.shape[0]),
                         "ch_raw": np.nan, "ch_center": np.nan,
                         "ch_pca": np.nan, "ch_pca_signbest": np.nan,
                         "pca_signbest_code": ""})
            continue

        Pp = preprocess(P_full)

        # Canonical forms
        Pi_raw = Pp.copy()
        Pi_ctr = canonicalize_center(Pp)
        Pi_pca, (ci, Ri) = canonicalize_pca(Pp)

        # Chamfers
        ch_raw = chamfer_distance_sq(P0_raw, Pi_raw)
        ch_ctr = chamfer_distance_sq(P0_ctr, Pi_ctr)
        ch_pca = chamfer_distance_sq(P0_pca, Pi_pca)

        row = {"file": name, "N": int(Pp.shape[0]),
               "ch_raw": ch_raw, "ch_center": ch_ctr, "ch_pca": ch_pca,
               "ch_pca_signbest": np.nan, "pca_signbest_code": ""}

        # Optional sign search on TARGET PCA axes only
        if pca_sign_search:
            best_d, code, Pi_best = best_pca_sign_flip(P0_pca, Pi_pca)
            row["ch_pca_signbest"] = best_d
            row["pca_signbest_code"] = code
            # Save overlay for best sign
            overlay_save(os.path.join(by_file_dir, f"{name}_pca_signbest.png"),
                         P0_pca, Pi_best, f"{name} — PCA signbest ({code})")

        rows.append(row)

        # Standard overlays
        overlay_save(os.path.join(by_file_dir, f"{name}_raw.png"),
                     P0_raw, Pi_raw, f"{name} — RAW")
        overlay_save(os.path.join(by_file_dir, f"{name}_center.png"),
                     P0_ctr, Pi_ctr, f"{name} — Centered")
        overlay_save(os.path.join(by_file_dir, f"{name}_pca.png"),
                     P0_pca, Pi_pca, f"{name} — PCA")

    # Save CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "chamfer_metrics.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # Grouped bar plot across files
    files = [r["file"] for r in rows]
    ch_raw = [r["ch_raw"] for r in rows]
    ch_ctr = [r["ch_center"] for r in rows]
    ch_pca = [r["ch_pca"] for r in rows]

    x = np.arange(len(files)); width = 0.22
    fig = plt.figure(figsize=(max(8, len(files)*0.7), 4.8))
    ax = fig.add_subplot(111)
    ax.bar(x - width, ch_raw, width, label="RAW")
    ax.bar(x,         ch_ctr, width, label="Centered")
    ax.bar(x + width, ch_pca, width, label="PCA")

    # If sign search, add the extra series
    if any(np.isfinite([r.get("ch_pca_signbest", np.nan) for r in rows])):
        ch_best = [r.get("ch_pca_signbest", np.nan) for r in rows]
        ax.bar(x + 2*width, ch_best, width, label="PCA (sign-best)")

    ax.set_xticks(x); ax.set_xticklabels(files, rotation=30, ha="right")
    ax.set_ylabel("Squared Chamfer distance")
    ax.set_title("Chamfer vs baseline (default.ply) — lower is better")
    ax.legend()
    fig.tight_layout()
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    fig.savefig(os.path.join(plots_dir, "chamfer_by_file.png"), dpi=160)
    plt.close(fig)

    print(f"CSV: {csv_path}")
    print(f"Overlays: {os.path.join(output_dir, 'by_file')}")
    print(f"Plot: {os.path.join(plots_dir, 'chamfer_by_file.png')}")
    print("Done in {:.2f}s".format(time.time() - t0))

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder containing .ply files; must include default.ply")
    ap.add_argument("--output_dir", default="chamfer_real_out", help="Output directory")
    ap.add_argument("--voxel_size", type=float, default=0.02, help="Voxel size in meters")
    ap.add_argument("--fps_n", type=int, default=4096, help="Target number of points after FPS")
    ap.add_argument("--pca_sign_search", type=int, default=0, help="Set 1 to try all 2^3 sign flips on target PCA")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run(args.input_dir, args.output_dir, args.voxel_size, args.fps_n, bool(args.pca_sign_search), args.seed)
