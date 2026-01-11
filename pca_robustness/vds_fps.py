"""
FOV-vs-Frame-Drift Experiment with Visualizations

- Simulates scenes, renders synthetic depth at multiple FOVs,
  back-projects to point clouds.
- Compares RAW vs Voxel->FPS (fixed-size) representations.
- Measures centroid shift and PCA-frame rotation relative to a baseline FOV.
- Saves visualizations with PCA axes (using per-axis majority-side sign disambiguation).
- Produces aggregate plots (mean±std vs FOV) for both metrics.

Requirements: numpy, matplotlib (open3d optional)
"""

import os
import math
import csv
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict

# ========== Optional Open3D for accelerated FPS ==========
try:
    import open3d as o3d
    O3D_AVAILABLE = True
except Exception:
    O3D_AVAILABLE = False

# ================= Scene generation ======================

def sample_box(center, extents, n_points, rng):
    ex, ey, ez = np.array(extents) / 2.0
    pts = []
    areas = np.array([ (2*ex*2*ey), (2*ex*2*ey), (2*ex*2*ez), (2*ex*2*ez), (2*ey*2*ez), (2*ey*2*ez) ], dtype=float)
    probs = areas / areas.sum()
    for _ in range(n_points):
        f = rng.choice(6, p=probs)
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)
        if f == 0:  # +z
            p = np.array([u*ex, v*ey, ez])
        elif f == 1:  # -z
            p = np.array([u*ex, v*ey, -ez])
        elif f == 2:  # +y
            p = np.array([u*ex, ey, v*ez])
        elif f == 3:  # -y
            p = np.array([u*ex, -ey, v*ez])
        elif f == 4:  # +x
            p = np.array([ex, u*ey, v*ez])
        else:        # -x
            p = np.array([-ex, u*ey, v*ez])
        pts.append(p + center)
    return np.asarray(pts)

def sample_sphere(center, radius, n_points, rng):
    u = rng.uniform(0, 1, size=n_points)
    v = rng.uniform(0, 1, size=n_points)
    theta = 2 * np.pi * u
    phi = np.arccos(2*v - 1)
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return np.stack([x,y,z], axis=1) + center

def make_random_scene(rng, n_objs=5, base_extent=1.0):
    pts = []
    for _ in range(n_objs):
        kind = rng.choice(["box","sphere"])
        center = rng.uniform([-1.5, -1.0, 2.0], [1.5, 1.0, 6.0])
        if kind == "box":
            extents = rng.uniform(0.3, 1.0, size=3) * base_extent
            n = rng.integers(1500, 4000)
            pts.append(sample_box(center, extents, n, rng))
        else:
            radius = rng.uniform(0.2, 0.7) * base_extent
            n = rng.integers(1500, 4000)
            pts.append(sample_sphere(center, radius, n, rng))
    # Ground patch
    gx = rng.uniform(-2.5, 2.5, size=6000)
    gy = rng.uniform(-2.0, 2.0, size=6000)
    gz = np.full_like(gx, 0.0)
    pts.append(np.stack([gx, gy, gz], axis=1))
    return np.concatenate(pts, axis=0)

# ================= Camera & depth ========================

def intrinsics_from_fov(fov_deg: float, width: int, height: int):
    f = (width / 2) / math.tan(math.radians(fov_deg) / 2)
    return f, f, width/2, height/2

def make_camera_pose(eye=(0,0.5,0), lookat=(0,0.5,3.0), up=(0,1,0)):
    eye = np.array(eye, float)
    lookat = np.array(lookat, float)
    up = np.array(up, float)
    z = lookat - eye; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    T = -R @ eye
    M = np.eye(4); M[:3,:3] = R; M[:3,3] = T
    return M

def render_depth_zbuffer(P_world, cam_T_world, width, height, fov_deg, z_near=0.1, z_far=20.0):
    fx, fy, cx, cy = intrinsics_from_fov(fov_deg, width, height)
    Pw = np.concatenate([P_world, np.ones((P_world.shape[0], 1))], axis=1)
    Pc = (cam_T_world @ Pw.T).T[:, :3]
    z = Pc[:, 2]
    mask = (z > z_near) & (z < z_far)
    Pc = Pc[mask]; z = z[mask]
    u = (fx * (Pc[:, 0] / z)) + cx
    v = (fy * (Pc[:, 1] / z)) + cy
    ui = np.round(u).astype(int); vi = np.round(v).astype(int)
    inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui = ui[inside]; vi = vi[inside]; z = z[inside]
    depth = np.full((height, width), np.nan, dtype=np.float32)
    lin = vi * width + ui
    order = np.argsort(lin, kind="mergesort")
    lin_sorted = lin[order]; z_sorted = z[order]
    i = 0
    while i < lin_sorted.size:
        j = i + 1
        while j < lin_sorted.size and lin_sorted[j] == lin_sorted[i]:
            j += 1
        min_z = np.min(z_sorted[i:j])
        pix = lin_sorted[i]; r = pix // width; c = pix % width
        depth[r, c] = min_z
        i = j
    return depth

def backproject_depth(depth, fov_deg):
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics_from_fov(fov_deg, w, h)
    js, is_ = np.meshgrid(np.arange(w), np.arange(h))
    z = depth; mask = ~np.isnan(z)
    xs = ((js[mask] - cx) * z[mask]) / fx
    ys = ((is_[mask] - cy) * z[mask]) / fy
    return np.stack([xs, ys, z[mask]], axis=1)

# ========== PCA with requested disambiguation ============

def pca_majority_sign(points: np.ndarray):
    """
    Return centroid c and PCA frame R (3x3) with columns v1,v2,v3 (descending eigenvalues).
    Sign disambiguation rule (no cross product, no stability order):
      For EACH axis independently, count points on +/- half-spaces through centroid;
      flip axis so '+' side has more points. Eigenvector ORDER is preserved.
    """
    c = points.mean(axis=0)
    X = points - c
    C = (X.T @ X) / max(len(points) - 1, 1)
    vals, vecs = np.linalg.eigh(C)              # ascending
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]                       # columns v1,v2,v3
    for k in range(2):
        v = vecs[:, k]
        proj = X @ v
        pos = np.count_nonzero(proj >= 0)
        neg = np.count_nonzero(proj < 0)
        if pos < neg:
            vecs[:, k] = -v

    vecs[:, 2] = np.cross(vecs[:, 0], vecs[:, 1])
    vecs[:, 2] = vecs[:, 2] / np.linalg.norm(vecs[:, 2])
    return c, vecs

def frame_delta_angle(R0: np.ndarray, R: np.ndarray) -> float:
    M = R0.T @ R
    tr = np.trace(M)
    x = max(-1.0, min(1.0, (tr - 1.0) / 2.0))
    return math.acos(x)

# ================= Downsampling ==========================

def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0:
        return points
    grid = np.floor(points / voxel_size).astype(np.int64)
    keys, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((keys.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inv, points)
    return (sums / counts[:, None]).astype(points.dtype)

def fps_numpy(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    N = points.shape[0]
    n_samples = min(n_samples, N)
    selected = np.zeros(n_samples, dtype=np.int64)
    c = points.mean(axis=0)
    d0 = np.sum((points - c)**2, axis=1)
    idx0 = int(np.argmax(d0))
    selected[0] = idx0
    dists = np.sum((points - points[idx0])**2, axis=1)
    for i in range(1, n_samples):
        idx = int(np.argmax(dists))
        selected[i] = idx
        dists = np.minimum(dists, np.sum((points - points[idx])**2, axis=1))
    return points[selected]

def voxel_then_fps(points: np.ndarray, voxel_size: float, n_samples: int, seed: int = 0) -> np.ndarray:
    P = voxel_downsample(points, voxel_size)
    if O3D_AVAILABLE:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        try:
            return np.asarray(pcd.farthest_point_down_sample(n_samples).points)
        except Exception:
            pass
    return fps_numpy(P, n_samples, seed=seed)

# ================= Visualization =========================

def draw_triad(ax, origin, R, scale=0.5, prefix=""):
    o = origin
    for name, axis in zip(["x","y","z"], [R[:,0], R[:,1], R[:,2]]):
        p = o + axis * scale
        ax.plot([o[0], p[0]], [o[1], p[1]], [o[2], p[2]])
        ax.text(p[0], p[1], p[2], f"{prefix}{name}", fontsize=8)

def scatter3(ax, P, title="", max_points=12000):
    Q = P
    if P.shape[0] > max_points:
        idx = np.linspace(0, P.shape[0]-1, max_points).astype(int)
        Q = P[idx]
    ax.scatter(Q[:,0], Q[:,1], Q[:,2], s=1)
    ax.set_title(title); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    try:
        ranges = np.ptp(Q, axis=0)
        mr = ranges.max()
        m = Q.mean(axis=0)
        ax.set_xlim(m[0]-mr/2, m[0]+mr/2)
        ax.set_ylim(m[1]-mr/2, m[1]+mr/2)
        ax.set_zlim(m[2]-mr/2, m[2]+mr/2)
    except Exception:
        pass

def save_cloud_with_pca(path, P, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111, projection='3d')
    scatter3(ax, P, title)
    if P.shape[0] >= 10:
        c, R = pca_majority_sign(P)
        draw_triad(ax, c, R, scale=0.5, prefix="PCA ")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

# ================= Experiment driver =====================

def intrinsics_from_fov_cached(fov, w, h): return intrinsics_from_fov(fov, w, h)

def run_experiment(
    output_dir="fov_experiment",
    n_scenes=10,
    width=640, height=480,
    fov_base=60.0,
    fov_list=(40.0, 50.0, 60.0, 70.0, 80.0),
    voxel_size=0.02,
    fps_n=4096,
    seed=0
):
    rng = np.random.default_rng(42)
    cam_T_world = make_camera_pose()

    by_fov_dir   = os.path.join(output_dir, "by_fov")
    by_scene_dir = os.path.join(output_dir, "by_scene")
    os.makedirs(by_fov_dir, exist_ok=True); os.makedirs(by_scene_dir, exist_ok=True)

    rows = []
    for sidx in range(n_scenes):
        P_world = make_random_scene(rng, n_objs=rng.integers(4,8))
        # Baseline
        depth0 = render_depth_zbuffer(P_world, cam_T_world, width, height, fov_base)
        P0 = backproject_depth(depth0, fov_base)
        if P0.shape[0] < 10:
            continue

        c0_raw, R0_raw = pca_majority_sign(P0)
        P0_df = voxel_then_fps(P0, voxel_size, fps_n, seed=seed)
        c0_df, R0_df = pca_majority_sign(P0_df)

        # Save baseline images
        save_cloud_with_pca(
            os.path.join(by_scene_dir, f"scene{sidx:02d}", f"FOV_{int(fov_base)}_raw.pdf"),
            P0, f"Scene {sidx} — RAW (FOV {int(fov_base)}°)"
        )
        save_cloud_with_pca(
            os.path.join(by_scene_dir, f"scene{sidx:02d}", f"FOV_{int(fov_base)}_downsampled.pdf"),
            P0_df, f"Scene {sidx} — Voxel→FPS (FOV {int(fov_base)}°)"
        )
        save_cloud_with_pca(
            os.path.join(by_fov_dir, f"FOV_{int(fov_base)}", f"scene{sidx:02d}_raw.pdf"),
            P0, f"Scene {sidx} — RAW (FOV {int(fov_base)}°)"
        )
        save_cloud_with_pca(
            os.path.join(by_fov_dir, f"FOV_{int(fov_base)}", f"scene{sidx:02d}_downsampled.pdf"),
            P0_df, f"Scene {sidx} — Voxel→FPS (FOV {int(fov_base)}°)"
        )

        for fov in fov_list:
            depth = render_depth_zbuffer(P_world, cam_T_world, width, height, fov)
            P = backproject_depth(depth, fov)
            if P.shape[0] < 10:
                rows.append({
                    "scene": sidx, "fov": fov,
                    "centroid_shift_raw": np.nan, "pca_angle_deg_raw": np.nan,
                    "centroid_shift_df": np.nan, "pca_angle_deg_df": np.nan,
                    "N_raw": P.shape[0], "N0_raw": P0.shape[0],
                    "N_df": np.nan, "N0_df": P0_df.shape[0],
                })
                continue

            # RAW metrics
            c_raw, R_raw = pca_majority_sign(P)
            shift_raw = float(np.linalg.norm(c_raw - c0_raw))
            theta_raw = float(math.degrees(frame_delta_angle(R0_raw, R_raw)))

            # Downsampled metrics
            P_df = voxel_then_fps(P, voxel_size, fps_n, seed=seed)
            c_df, R_df = pca_majority_sign(P_df)
            shift_df = float(np.linalg.norm(c_df - c0_df))
            theta_df = float(math.degrees(frame_delta_angle(R0_df, R_df)))

            rows.append({
                "scene": sidx, "fov": fov,
                "centroid_shift_raw": shift_raw, "pca_angle_deg_raw": theta_raw,
                "centroid_shift_df": shift_df, "pca_angle_deg_df": theta_df,
                "N_raw": P.shape[0], "N0_raw": P0.shape[0],
                "N_df": P_df.shape[0], "N0_df": P0_df.shape[0],
            })

            # Save images (both navigations)
            save_cloud_with_pca(
                os.path.join(by_scene_dir, f"scene{sidx:02d}", f"FOV_{int(fov)}_raw.pdf"),
                P, f"Scene {sidx} — RAW (FOV {int(fov)}°)"
            )
            save_cloud_with_pca(
                os.path.join(by_scene_dir, f"scene{sidx:02d}", f"FOV_{int(fov)}_downsampled.pdf"),
                P_df, f"Scene {sidx} — Voxel→FPS (FOV {int(fov)}°)"
            )
            save_cloud_with_pca(
                os.path.join(by_fov_dir, f"FOV_{int(fov)}", f"scene{sidx:02d}_raw.pdf"),
                P, f"Scene {sidx} — RAW (FOV {int(fov)}°)"
            )
            save_cloud_with_pca(
                os.path.join(by_fov_dir, f"FOV_{int(fov)}", f"scene{sidx:02d}_downsampled.pdf"),
                P_df, f"Scene {sidx} — Voxel→FPS (FOV {int(fov)}°)"
            )

    # Save CSV
    csv_path = os.path.join(output_dir, "fov_pca_centroid_shifts.csv")
    os.makedirs(output_dir, exist_ok=True)
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # Aggregate plots (one chart per figure; default colors; no subplots)
    def agg(vals):
        a = np.array([v for v in vals if v == v])  # drop NaNs
        if a.size == 0: return np.nan, np.nan
        return float(a.mean()), float(a.std())

    fovs_sorted = sorted(set([r["fov"] for r in rows]))
    def series(metric):
        return [agg([r[metric] for r in rows if r["fov"]==f]) for f in fovs_sorted]

    # Centroid shift plot
    means_raw, stds_raw = zip(*series("centroid_shift_raw"))
    means_df,  stds_df  = zip(*series("centroid_shift_df"))
    fig = plt.figure(figsize=(6,4))
    ax = fig.add_subplot(111)
    ax.plot(fovs_sorted, means_raw, label="RAW")
    ax.fill_between(fovs_sorted, np.array(means_raw)-np.array(stds_raw), np.array(means_raw)+np.array(stds_raw), alpha=0.2)
    ax.plot(fovs_sorted, means_df, label="Voxel→FPS")
    ax.fill_between(fovs_sorted, np.array(means_df)-np.array(stds_df), np.array(means_df)+np.array(stds_df), alpha=0.2)
    ax.set_xlabel("FOV (deg)"); ax.set_ylabel("Centroid shift (m)")
    ax.set_title("Centroid shift vs FOV")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "centroid_shift_vs_fov.pdf"), dpi=300)
    plt.close(fig)

    # PCA angle plot
    means_raw, stds_raw = zip(*series("pca_angle_deg_raw"))
    means_df,  stds_df  = zip(*series("pca_angle_deg_df"))
    fig = plt.figure(figsize=(6,4))
    ax = fig.add_subplot(111)
    ax.plot(fovs_sorted, means_raw, label="RAW")
    ax.fill_between(fovs_sorted, np.array(means_raw)-np.array(stds_raw), np.array(means_raw)+np.array(stds_raw), alpha=0.2)
    ax.plot(fovs_sorted, means_df, label="Voxel→FPS")
    ax.fill_between(fovs_sorted, np.array(means_df)-np.array(stds_df), np.array(means_df)+np.array(stds_df), alpha=0.2)
    ax.set_xlabel("FOV (deg)"); ax.set_ylabel("PCA rotation (deg)")
    ax.set_title("PCA-frame rotation vs FOV")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "pca_rotation_vs_fov.pdf"), dpi=300)
    plt.close(fig)

    print(f"Saved images and CSV under: {output_dir}")

# ======== Run with your preferred settings =========
if __name__ == "__main__":
    run_experiment(
        output_dir="fov_experiment",
        n_scenes=10,            # set higher/lower as needed
        width=480, height=480,
        fov_base=60.0,
        fov_list=(40, 45, 50, 55, 60.0, 65, 70, 75, 80),
        voxel_size=0.08,        # meters
        fps_n=200,             # final fixed cardinality
        seed=0
    )

