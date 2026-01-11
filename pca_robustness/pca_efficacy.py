"""
Chamfer Distance Experiment (Frustum-safe + Infinite Floor + Camera Orbit)

Adds a new set of pose perturbations that ORBIT the camera around the same lookat
point (changing xyz and orientation), in addition to the previous translations and rolls.

- Objects are guaranteed to be fully inside the baseline frustum (no new objects appear).
- An "infinite" floor (y=0) covers the baseline frustum to z_far.
- Preprocessing: voxel -> FPS applied identically to baseline and perturbed clouds.
- Compare squared Chamfer distances between baseline and perturbed clouds under:
    RAW (none), Centered (centroid-only), PCA (centroid+PCA with majority-side disambiguation).
- Saves CSV, grouped bar plot, and overlays.

Outputs: ./chamfer_experiment_orbit/
"""

import os
import math
import csv
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List

# Optional Open3D
try:
    import open3d as o3d
    O3D_AVAILABLE = True
except Exception:
    O3D_AVAILABLE = False

# ---------------- Camera & intrinsics ----------------

def intrinsics_from_fov(fov_deg: float, width: int, height: int):
    f = (width / 2) / math.tan(math.radians(fov_deg) / 2)
    return f, f, width/2, height/2

def make_camera_pose(eye=(0,0.5,0), lookat=(0,0.5,3.0), up=(0,1,0)):
    eye = np.array(eye, float); lookat = np.array(lookat, float); up = np.array(up, float)
    z = lookat - eye; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0); T = -R @ eye
    M = np.eye(4); M[:3,:3] = R; M[:3,3] = T
    return M

def cam_inv(Tcw):
    R = Tcw[:3,:3]; t = Tcw[:3,3]
    Twc = np.eye(4); Twc[:3,:3] = R.T; Twc[:3,3] = -R.T @ t
    return Twc

# ---------------- Frustum-safe object sampling ----------------

def frustum_safe_center_radius_samples(
    n_objs, fov_deg, z_near, z_far, cam_height,
    r_min=0.15, r_max=0.5,
    margin=0.85,
    rng=None,
    # >>> new cluster controls <<<
    cluster_xy_half=0.35,     # small XY window (meters) around optical axis
    z_band_center=3.5,        # where you want the cluster in depth (meters)
    z_band_half=0.5,          # half-width of the z band (meters)
    min_sep_scale=0.7,        # >=0: enforce ||ci-cj|| >= min_sep_scale*(ri+rj)
):
    """
    Sample object centers (camera coords) so each sphere of radius r is inside the
    baseline frustum, *and* all centers lie within a tight cluster box around the
    optical axis and a narrow depth band. Optional soft non-overlap via min_sep_scale.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    centers = []
    radii   = []

    tan_half = math.tan(math.radians(fov_deg)/2.0)
    eps = 0.02
    tries = 0
    max_tries = n_objs * 400

    # clamp z band to frustum
    z_lo = max(z_near + 0.6, z_band_center - z_band_half)
    z_hi = min(z_far  - 0.6, z_band_center + z_band_half)

    while len(centers) < n_objs and tries < max_tries:
        tries += 1

        # radius & depth from tight band
        r = float(rng.uniform(r_min, r_max))
        z = float(rng.uniform(z_lo, z_hi))

        # frustum half-width at depth z (for margin), but we’ll also clamp by a small cluster_xy_half
        half = tan_half * z * margin
        lim = min(half - r, cluster_xy_half)   # enforce cluster window
        if lim <= r:
            continue  # too tight; try again

        x = float(rng.uniform(-lim + r, lim - r))
        y = float(rng.uniform(-lim + r, lim - r))

        # keep above floor
        if (cam_height + y) < (r + eps):
            continue

        c = np.array([x, y, z], float)

        # optional soft non-overlap
        ok = True
        if min_sep_scale > 0 and centers:
            for cj, rj in zip(centers, radii):
                if np.linalg.norm(c - cj) < min_sep_scale * (r + rj):
                    ok = False; break
        if not ok:
            continue

        centers.append(c); radii.append(r)

    return centers, radii

# def frustum_safe_center_radius_samples(n_objs, fov_deg, z_near, z_far, cam_height,
#                                        r_min=0.15, r_max=0.5,
#                                        margin=0.85, rng=None):
#     if rng is None:
#         rng = np.random.default_rng(0)
#     centers = []; radii = []
#     tan_half = math.tan(math.radians(fov_deg)/2.0)
#     eps = 0.02
#     tries = 0
#     while len(centers) < n_objs and tries < n_objs * 200:
#         tries += 1
#         z = rng.uniform(z_near+0.6, z_far-0.6)
#         r = float(rng.uniform(r_min, r_max))
#         half = tan_half * z * margin
#         x = rng.uniform(-half + r, half - r)
#         y = rng.uniform(-half + r, half - r)
#         if (cam_height + y) < (r + eps):
#             continue
#         centers.append(np.array([x, y, z], float))
#         radii.append(r)
#     return centers, radii

# ---------------- Scene generation ----------------

def sample_box_surface(center_world, extents, n_points, rng):
    ex, ey, ez = np.array(extents) / 2.0
    pts = []
    areas = np.array([ (2*ex*2*ey), (2*ex*2*ey), (2*ex*2*ez), (2*ex*2*ez), (2*ey*2*ez), (2*ey*2*ez) ], dtype=float)
    probs = areas / areas.sum()
    for _ in range(n_points):
        f = rng.choice(6, p=probs)
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)
        if f == 0:  p = np.array([u*ex, v*ey, ez])
        elif f == 1: p = np.array([u*ex, v*ey, -ez])
        elif f == 2: p = np.array([u*ex, ey, v*ez])
        elif f == 3: p = np.array([u*ex, -ey, v*ez])
        elif f == 4: p = np.array([ex, u*ey, v*ez])
        else:        p = np.array([-ex, u*ey, v*ez])
        pts.append(p + center_world)
    return np.asarray(pts)

def sample_sphere_surface(center_world, radius, n_points, rng):
    u = rng.uniform(0, 1, size=n_points)
    v = rng.uniform(0, 1, size=n_points)
    theta = 2 * np.pi * u
    phi = np.arccos(2*v - 1)
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return np.stack([x,y,z], axis=1) + center_world

def make_scene_world(rng, cam_T_world, n_objs, fov_deg, width, height, z_near, z_far):
    cam_height = 0.5  # from default camera eye
    centers_cam, radii = frustum_safe_center_radius_samples(
        n_objs, fov_deg, z_near, z_far, cam_height, rng=rng
    )
    Twc = cam_inv(cam_T_world)
    pts = []
    for c_cam, r in zip(centers_cam, radii):
        c_cam_h = np.array([c_cam[0], c_cam[1], c_cam[2], 1.0])
        c_world = (Twc @ c_cam_h)[:3]
        kind = rng.choice(["box","sphere"])
        if kind == "box":
            base = rng.uniform(0.3, 1.0, size=3)
            scale = (2*r) / (np.linalg.norm(base))
            extents = base * scale
            n = rng.integers(1500, 3500)
            pts.append(sample_box_surface(c_world, extents, n, rng))
        else:
            n = rng.integers(1500, 3500)
            pts.append(sample_sphere_surface(c_world, r, n, rng))

    # floor = True
    #
    # if floor:
    #
    #     # Infinite floor over baseline frustum
    #     tan_half = math.tan(math.radians(fov_deg)/2.0)
    #     half_width_far = tan_half * z_far * 1.2
    #     X = rng.uniform(-half_width_far, half_width_far, size=60000)
    #     Z = rng.uniform(0.0, z_far*1.2, size=60000)
    #     Y = np.zeros_like(X)
    #     floor = np.stack([X, Y, Z], axis=1)
    #     pts.append(floor)

    return np.concatenate(pts, axis=0)

# ---------------- Depth & backprojection ----------------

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

# ---------------- Preprocessing (voxel -> FPS) ----------------

def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0: return points
    grid = np.floor(points / voxel_size).astype(np.int64)
    keys, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((keys.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inv, points)
    return (sums / counts[:, None]).astype(points.dtype)

def fps_numpy(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    N = points.shape[0]; n_samples = min(n_samples, N)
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
    if O3D_AVAILABLE:
        try:
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
            return np.asarray(pcd.farthest_point_down_sample(n_samples).points)
        except Exception:
            pass
    return fps_numpy(P, n_samples, seed=seed)

# ---------------- PCA canonicalization ----------------

def pca_majority_sign(points: np.ndarray):
    c = points.mean(axis=0)
    X = points - c
    C = (X.T @ X) / max(len(points) - 1, 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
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

def canonicalize_none(P: np.ndarray): return P
def canonicalize_center(P: np.ndarray): return P - P.mean(axis=0)
def canonicalize_pca(P: np.ndarray):
    c, R = pca_majority_sign(P)
    return (P - c) @ R

# ---------------- Chamfer (squared) ----------------

def chamfer_distance_sq(P: np.ndarray, Q: np.ndarray, batch: int = 10000) -> float:
    def nn_sq(A, B):
        N = A.shape[0]; mins = np.empty(N, dtype=np.float64)
        for i in range(0, N, batch):
            a = A[i:i+batch]
            a2 = np.sum(a*a, axis=1, keepdims=True)
            b2 = np.sum(B*B, axis=1, keepdims=True).T
            d2 = a2 + b2 - 2.0 * (a @ B.T)
            mins[i:i+len(a)] = np.min(d2, axis=1)
        return float(np.mean(mins))
    return 0.5 * (nn_sq(P, Q) + nn_sq(Q, P))

# ---------------- Pose perturbations ----------------

def apply_camera_translation(cam_T_world, dx, dy, dz):
    R = cam_T_world[:3,:3]; t = cam_T_world[:3,3]
    eye = -R.T @ t
    delta_world = R.T @ np.array([dx, dy, dz])
    eye_new = eye + delta_world
    z_cam = R[2,:]
    lookat_new = eye_new + z_cam
    up_world = R[1,:]
    return make_camera_pose(tuple(eye_new), tuple(lookat_new), tuple(up_world))

def apply_camera_roll(cam_T_world, roll_deg):
    R = cam_T_world[:3,:3]; t = cam_T_world[:3,3]
    th = math.radians(roll_deg)
    Rz = np.array([[ math.cos(th), -math.sin(th), 0],
                   [ math.sin(th),  math.cos(th), 0],
                   [ 0,             0,            1]], float)
    R_world = R.T @ Rz @ R
    R_new = R_world @ R
    M = np.eye(4); M[:3,:3] = R_new; M[:3,3] = t
    return M

def apply_camera_orbit(cam_T_world, lookat_world, az_deg, el_deg, radius_scale=1.0):
    """
    Move the camera on a sphere around 'lookat_world', keeping lookat fixed.
    az_deg: yaw around world Y (degrees).
    el_deg: elevation (pitch) in degrees; positive = up.
    radius_scale: multiply the baseline radius (eye->lookat distance).
    """
    R = cam_T_world[:3,:3]; t = cam_T_world[:3,3]
    eye0 = -R.T @ t
    lookat_world = np.array(lookat_world, float)
    radius0 = np.linalg.norm(eye0 - lookat_world)
    r = radius0 * float(radius_scale)

    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # Direction from lookat to eye in world coords
    # Baseline direction is (0,0,-1) (eye behind lookat along -Z)
    dir_vec = np.array([math.cos(el)*math.sin(az),
                        math.sin(el),
                        -math.cos(el)*math.cos(az)], float)  # az=0,el=0 -> (0,0,-1)
    eye_new = lookat_world + r * dir_vec

    # Build pose that looks at the same lookat point, with world-up as up
    return make_camera_pose(tuple(eye_new), tuple(lookat_world), (0,1,0))

# ---------------- Visualization ----------------

def overlay_save(path, P_ref, P_tgt, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(P_ref[:,0], P_ref[:,1], P_ref[:,2], s=1, label="baseline")
    ax.scatter(P_tgt[:,0], P_tgt[:,1], P_tgt[:,2], s=1, label="perturbed")
    ax.set_title(title); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    try:
        allp = np.vstack([P_ref, P_tgt])
        ranges = np.ptp(allp, axis=0); mr = ranges.max(); m = allp.mean(axis=0)
        ax.set_xlim(m[0]-mr/2, m[0]+mr/2)
        ax.set_ylim(m[1]-mr/2, m[1]+mr/2)
        ax.set_zlim(m[2]-mr/2, m[2]+mr/2)
    except Exception:
        pass
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

# ---------------- Experiment ----------------

def run_experiment(
    output_dir="chamfer_experiment_orbit",
    n_scenes=10,
    width=640, height=480,
    fov_deg=60.0,
    z_near=0.1, z_far=20.0,
    trans_deltas=(
        ("left",  -0.5,  0.0,  0.0),
        ("right",  0.5,  0.0,  0.0),
        ("down",   0.0, -0.5,  0.0),
        ("up",     0.0,  0.5,  0.0),
        ("back",   0.0,  0.0, -0.5),
        ("forward",0.0,  0.0,  0.5),
    ),
    roll_degs=(("roll30", 30.0), ("roll90", 90.0)),
    orbit_params=(
        ("orbit_az+30",  30.0,  0.0, 1.0),
        ("orbit_az-30", -30.0,  0.0, 1.0),
        ("orbit_az+60",  60.0,  0.0, 1.0),
        ("orbit_az-60", -60.0,  0.0, 1.0),
        ("orbit_el+15",   0.0, 15.0, 1.0),
        ("orbit_el-15",   0.0,-15.0, 1.0),
        ("orbit_az+30_el+15", 30.0, 15.0, 1.0),
        ("orbit_az-30_el-15",-30.0,-15.0, 1.0),
    ),
    voxel_size=0.02,
    fps_n=2048,
    seed=42
):
    rng = np.random.default_rng(seed)

    # Baseline camera and lookat (must match make_camera_pose default)
    lookat_world = np.array([0.0, 0.5, 3.0])
    cam0 = make_camera_pose(eye=(0.0,0.5,0.0), lookat=tuple(lookat_world), up=(0,1,0))

    # Build scenes frustum-safe wrt baseline
    scenes = [ make_scene_world(rng, cam0, n_objs=int(rng.integers(4,8)), fov_deg=fov_deg,
                                width=width, height=height, z_near=z_near, z_far=z_far)
               for _ in range(n_scenes) ]

    by_scene_dir = os.path.join(output_dir, "by_scene")
    by_transform_dir = os.path.join(output_dir, "by_transform")
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(by_scene_dir, exist_ok=True)
    os.makedirs(by_transform_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    rows = []

    def preprocess(P):
        return voxel_then_fps(P, voxel_size, fps_n, seed=seed)

    for sidx, P_world in enumerate(scenes):
        depth0 = render_depth_zbuffer(P_world, cam0, width, height, fov_deg, z_near=z_near, z_far=z_far)
        P0 = backproject_depth(depth0, fov_deg)
        if P0.shape[0] < 10: continue
        P0p = preprocess(P0)

        P0_raw = canonicalize_none(P0p)
        P0_ctr = canonicalize_center(P0p)
        P0_pca = canonicalize_pca(P0p)

        # Baseline previews
        overlay_save(os.path.join(by_scene_dir, f"scene{sidx:02d}", "baseline_raw.png"),    P0_raw, P0_raw, "Baseline RAW")
        overlay_save(os.path.join(by_scene_dir, f"scene{sidx:02d}", "baseline_center.png"), P0_ctr, P0_ctr, "Baseline Centered")
        overlay_save(os.path.join(by_scene_dir, f"scene{sidx:02d}", "baseline_pca.png"),    P0_pca, P0_pca, "Baseline PCA")

        # Build full transform list (translations + rolls + orbits)
        transforms = []
        transforms += list(trans_deltas)
        transforms += list(roll_degs)
        transforms += list(orbit_params)

        for tf in transforms:
            name, *params = tf

            if len(params) == 3 and isinstance(params[2], float) and not isinstance(params[1], float):
                # Translation signature (dx,dy,dz) — safeguard parsing; but simpler to check len==3 and type
                pass

            # Dispatch
            if len(params) == 3 and all(isinstance(p, (int, float)) for p in params):
                # Could be translation (dx,dy,dz) or orbit (az,el,scale). Distinguish by name prefix.
                if name.startswith("orbit_"):
                    az, el, scale = params
                    cam_i = apply_camera_orbit(cam0, lookat_world, az, el, scale)
                else:
                    dx, dy, dz = params
                    cam_i = apply_camera_translation(cam0, dx, dy, dz)
            elif len(params) == 1:
                # roll
                deg = params[0]
                cam_i = apply_camera_roll(cam0, deg)
            else:
                raise ValueError(f"Unrecognized transform spec: {tf}")

            depth_i = render_depth_zbuffer(P_world, cam_i, width, height, fov_deg, z_near=z_near, z_far=z_far)
            Pi = backproject_depth(depth_i, fov_deg)
            if Pi.shape[0] < 10:
                rows.append({
                    "scene": sidx, "transform": name,
                    "ch_raw": np.nan, "ch_center": np.nan, "ch_pca": np.nan,
                    "N0": P0p.shape[0], "Ni": Pi.shape[0]
                })
                continue

            Pip = preprocess(Pi)
            Pi_raw = canonicalize_none(Pip)
            Pi_ctr = canonicalize_center(Pip)
            Pi_pca = canonicalize_pca(Pip)

            ch_raw = chamfer_distance_sq(P0_raw, Pi_raw)
            ch_ctr = chamfer_distance_sq(P0_ctr, Pi_ctr)
            ch_pca = chamfer_distance_sq(P0_pca, Pi_pca)

            # ch_raw = math.sqrt(ch_raw)
            # ch_ctr = math.sqrt(ch_ctr)
            # ch_pca = math.sqrt(ch_pca)

            rows.append({
                "scene": sidx, "transform": name,
                "ch_raw": ch_raw, "ch_center": ch_ctr, "ch_pca": ch_pca,
                "N0": P0p.shape[0], "Ni": Pip.shape[0]
            })

            # Overlays
            overlay_save(os.path.join(by_transform_dir, name, f"scene{sidx:02d}_raw.png"),
                         P0_raw, Pi_raw, f"{name} — RAW overlay")
            overlay_save(os.path.join(by_transform_dir, name, f"scene{sidx:02d}_center.png"),
                         P0_ctr, Pi_ctr, f"{name} — Centered overlay")
            overlay_save(os.path.join(by_transform_dir, name, f"scene{sidx:02d}_pca.png"),
                         P0_pca, Pi_pca, f"{name} — PCA overlay")

    # Save CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "chamfer_metrics.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # Aggregate plot
    def agg(vals):
        a = np.array([v for v in vals if v == v])
        if a.size == 0: return np.nan, np.nan
        return float(a.mean()), float(a.std())

    transforms = sorted(set(r["transform"] for r in rows))
    x = np.arange(len(transforms)); width_bar = 0.26

    series = lambda key: [agg([r[key] for r in rows if r["transform"]==t]) for t in transforms]
    m_raw, s_raw = zip(*series("ch_raw"))
    m_ctr, s_ctr = zip(*series("ch_center"))
    m_pca, s_pca = zip(*series("ch_pca"))

    fig = plt.figure(figsize=(12,4))
    ax = fig.add_subplot(111)
    ax.bar(x - width_bar, m_raw, width_bar, yerr=s_raw, capsize=4, label="RAW")
    ax.bar(x,             m_ctr, width_bar, yerr=s_ctr, capsize=4, label="Centered")
    ax.bar(x + width_bar, m_pca, width_bar, yerr=s_pca, capsize=4, label="PCA")
    ax.set_xticks(x); ax.set_xticklabels(transforms, rotation=30, ha="right")
    ax.set_ylabel("Chamfer distance")
    ax.set_title("Stability vs camera pose")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(plots_dir, "chamfer_by_transform.png"), dpi=160); plt.close(fig)

    print(f"Saved outputs under: {output_dir}\nCSV: {csv_path}")

if __name__ == "__main__":
    run_experiment(
        output_dir="chamfer_experiment_orbit",
        n_scenes=10,
        width=640, height=480,
        fov_deg=90.0,
        z_near=0.1, z_far=20.0,
        voxel_size=0.02,
        fps_n=500,
        seed=42
    )
