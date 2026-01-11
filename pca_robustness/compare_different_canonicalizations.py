#!/usr/bin/env python3
"""
Axis-orientation + Chamfer benchmark for real point-cloud folders.

Folder layout per scene:
  /path/to/Scene_001/
      default.ply or default.npy
      perturb1.ply/.npy
      ...

Run:
  python axis_align_benchmark.py --roots Scene_*/ \
      --estimators pca,mcd,tyler,signcov,huber \
      --disamb count,sum_line,r2,r4 \
      --voxel 0.01 --fps 2048 --out axis_results.csv

Outputs (per pair + method):
- chamfer
- angle_deg_0, angle_deg_1, angle_deg_2 between corresponding axes (after sign-disambiguation)
- dot_00, dot_11, dot_22 (cosines)
- also prints mean Chamfer per estimator+disamb and the best one.

Dependencies:
- numpy (required)
- open3d (optional; needed for .ply/.pcd/.xyz)
- scikit-learn (optional; needed for MCD)
"""

import argparse
import csv
import glob
import math
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


class Timer:
    __slots__ = ("t",)

    def __init__(self):
        self.t = time.perf_counter()

    def reset(self):
        self.t = time.perf_counter()

    def elapsed_ms(self) -> float:
        return 1000.0 * (time.perf_counter() - self.t)


# -------- Optional Open3D for PLY I/O --------
try:
    import open3d as o3d

    O3D = True
except Exception:
    O3D = False

# -------- Optional sklearn for MCD --------
try:
    from sklearn.covariance import MinCovDet

    SKLEARN = True
except Exception:
    SKLEARN = False


# =========================
# I/O
# =========================


def load_points(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        P = np.load(path)
        P = np.asarray(P, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] < 3:
            raise ValueError(f"{path}: expected (N,3+) array")
        return P[:, :3]
    if ext in (".ply", ".pcd", ".xyz"):
        if not O3D:
            raise RuntimeError(
                f"Open3D not available to read {ext} files. pip install open3d"
            )
        pcd = o3d.io.read_point_cloud(path)
        P = np.asarray(pcd.points, dtype=np.float64)
        if P.size == 0:
            raise ValueError(f"{path}: no points")
        return P
    raise ValueError(f"Unsupported file type: {path}")


# =========================
# Preprocessing
# =========================


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return v
    return v / n


def enumerate_right_handed_frames(
    R: np.ndarray,
) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
    """
    Given an orthonormal eigenbasis R (columns), return the 4 right-handed frames:
      (s0, s1) in {(+1,+1), (+1,-1), (-1,+1), (-1,-1)}
      v2 is set by cross(v0, v1) to enforce right-handedness.
    Returns: list of (Frame, (s0, s1))
    """
    frames = []
    for s0 in (+1, -1):
        for s1 in (+1, -1):
            v0 = float(s0) * R[:, 0]
            v1 = float(s1) * R[:, 1]

            # Re-orthonormalize v1 against v0 (numerical safety)
            v0 = _normalize(v0)
            v1 = v1 - (v1 @ v0) * v0
            v1 = _normalize(v1)

            v2 = np.cross(v0, v1)
            if np.linalg.norm(v2) < 1e-12:
                # Degenerate: fall back to third eigenvector, then orthonormalize
                v2 = R[:, 2].copy()
                v2 = v2 - (v2 @ v0) * v0 - (v2 @ v1) * v1
                v2 = _normalize(v2)
            else:
                v2 = _normalize(v2)

            F = np.stack([v0, v1, v2], axis=1)

            # Ensure right-handed det +1 (should already be, but guard numerical drift)
            if np.linalg.det(F) < 0:
                F[:, 2] *= -1.0

            frames.append((F, (s0, s1)))
    return frames


def rotation_angle_deg(Rrel: np.ndarray) -> float:
    """
    Angle of rotation from relative rotation matrix:
      theta = acos((tr(R)-1)/2)
    (Valid for R in SO(3); clamp for numeric safety.)
    """
    tr = float(np.trace(Rrel))
    c = (tr - 1.0) * 0.5
    c = max(-1.0, min(1.0, c))
    return float(np.degrees(np.arccos(c)))


def axis_angles_deg(Fref: np.ndarray, Ftgt: np.ndarray) -> Tuple[float, float, float]:
    def ang(u, v):
        c = float(np.dot(u, v))
        c = max(-1.0, min(1.0, c))
        return float(np.degrees(np.arccos(c)))

    return (
        ang(Fref[:, 0], Ftgt[:, 0]),
        ang(Fref[:, 1], Ftgt[:, 1]),
        ang(Fref[:, 2], Ftgt[:, 2]),
    )


def choose_best_frame_by_chamfer(
    Xref: np.ndarray,
    Rref: np.ndarray,
    Xtgt: np.ndarray,
    Rtgt: np.ndarray,
    sqrt_out: bool,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    float,
    Tuple[int, int],
    Tuple[int, int],
    Tuple[float, float, float],
    float,
]:
    """
    Enumerate 4 frames for ref and tgt (16 combos). Pick the pair minimizing Chamfer.
    Return: (Fref_best, Ftgt_best, best_chamfer, ref_signs, tgt_signs, (a0,a1,a2), rot_angle)
    """
    ref_frames = enumerate_right_handed_frames(Rref)
    tgt_frames = enumerate_right_handed_frames(Rtgt)

    best = None
    for Fref, ref_s in ref_frames:
        Pref_c = Xref @ Fref
        for Ftgt, tgt_s in tgt_frames:
            Ptgt_c = Xtgt @ Ftgt
            d = chamfer_distance_sq(Pref_c, Ptgt_c)
            if sqrt_out:
                d = math.sqrt(max(d, 0.0))
            if (best is None) or (d < best[0]):
                # angles for reporting
                a0, a1, a2 = axis_angles_deg(Fref, Ftgt)
                Rrel = Fref.T @ Ftgt
                rot = rotation_angle_deg(Rrel)
                best = (d, Fref, Ftgt, ref_s, tgt_s, (a0, a1, a2), rot)

    assert best is not None
    _, Fref_b, Ftgt_b, ref_s, tgt_s, angs, rot = best
    return Fref_b, Ftgt_b, float(best[0]), ref_s, tgt_s, angs, float(rot)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size is None or voxel_size <= 0:
        return points
    grid = np.floor(points / voxel_size).astype(np.int64)
    keys, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((keys.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inv, points)
    return (sums / counts[:, None]).astype(np.float64)


def fps_numpy(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    N = points.shape[0]
    if n_samples is None or n_samples <= 0 or n_samples >= N:
        return points
    # NOTE: deterministic farthest-point selection (seed only affects tie behavior if you modify it)
    sel = np.zeros(n_samples, dtype=np.int64)
    c = points.mean(axis=0)
    d0 = np.sum((points - c) ** 2, axis=1)
    idx0 = int(np.argmax(d0))
    sel[0] = idx0
    dists = np.sum((points - points[idx0]) ** 2, axis=1)
    for i in range(1, n_samples):
        j = int(np.argmax(dists))
        sel[i] = j
        dists = np.minimum(dists, np.sum((points - points[j]) ** 2, axis=1))
    return points[sel]


def preprocess(P: np.ndarray, voxel: float, fps: int, seed: int) -> np.ndarray:
    P2 = voxel_downsample(P, voxel)
    return fps_numpy(P2, fps, seed=seed)


# =========================
# Robust center: geometric median (Weiszfeld)
# =========================


def geometric_median(
    P: np.ndarray, eps: float = 1e-6, max_iter: int = 200
) -> np.ndarray:
    """
    Weiszfeld algorithm for geometric median (spatial median).
    Robust + rotation-equivariant; good default center for robust scatter.
    """
    y = P.mean(axis=0)  # start
    for _ in range(max_iter):
        d = np.linalg.norm(P - y[None, :], axis=1)
        # If we land exactly on a point, return it.
        if np.any(d < eps):
            return P[np.argmin(d)].copy()
        w = 1.0 / np.maximum(d, eps)
        y_new = (P * w[:, None]).sum(axis=0) / w.sum()
        if np.linalg.norm(y_new - y) < eps:
            return y_new
        y = y_new
    return y


# =========================
# Scatter / covariance estimators -> eigenbasis
# Each returns (center c, eigenvectors R with columns sorted by descending eigenvalue)
# =========================


def _eigh_sorted(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # symmetric eigendecomposition, descending
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def basis_pca(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = P.mean(axis=0)
    X = P - c
    C = (X.T @ X) / max(len(P) - 1, 1)
    _, R = _eigh_sorted(C)
    return c, R


def basis_pca_normalized(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(P, axis=0)
    std = np.std(P, axis=0)
    P = (P - mean) / std

    c, R = basis_pca(P)

    return mean, R 


def basis_mcd(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Minimum Covariance Determinant (requires sklearn).
    Falls back to PCA covariance if sklearn isn't available.
    """
    if not SKLEARN:
        return basis_pca(P)
    mcd = MinCovDet().fit(P)
    c = np.asarray(mcd.location_, dtype=np.float64)
    C = np.asarray(mcd.covariance_, dtype=np.float64)
    # Ensure symmetry
    C = 0.5 * (C + C.T)
    _, R = _eigh_sorted(C)
    return c, R


def basis_signcov(
    P: np.ndarray, center: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spatial sign covariance: S = (1/n) sum u_i u_i^T where u_i = x_i / ||x_i||.
    """
    c = geometric_median(P) if center is None else center
    X = P - c
    n = X.shape[0]
    r = np.linalg.norm(X, axis=1)
    # discard near-zero points from sign computation (keep them as zero)
    mask = r > 1e-12
    U = np.zeros_like(X)
    U[mask] = X[mask] / r[mask, None]
    S = (U.T @ U) / max(n, 1)
    S = 0.5 * (S + S.T)
    _, R = _eigh_sorted(S)
    return c, R


def basis_tyler(
    P: np.ndarray,
    center: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    reg: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tyler's M-estimator (shape matrix) with trace normalization.
    Fixed-point iteration:
      S <- (d/n) sum (x x^T) / (x^T S^{-1} x), then normalize tr(S)=d.
    """
    d = 3
    c = geometric_median(P) if center is None else center
    X = P - c
    n = X.shape[0]

    # init with (regularized) covariance
    C0 = (X.T @ X) / max(n - 1, 1)
    S = C0 + reg * np.eye(d)
    S *= d / np.trace(S)

    for _ in range(max_iter):
        Sinv = np.linalg.inv(S)
        # q_i = x^T S^{-1} x
        q = np.einsum("ni,ij,nj->n", X, Sinv, X)
        q = np.maximum(q, 1e-12)

        # weighted sum
        W = d / q  # (n,)
        S_new = (X.T * W) @ X / max(n, 1)
        S_new += reg * np.eye(d)
        S_new *= d / np.trace(S_new)

        if np.linalg.norm(S_new - S, ord="fro") / np.linalg.norm(S, ord="fro") < tol:
            S = S_new
            break
        S = S_new

    S = 0.5 * (S + S.T)
    _, R = _eigh_sorted(S)
    return c, R


def basis_huber_scatter(
    P: np.ndarray,
    center: Optional[np.ndarray] = None,
    c_huber: float = 1.5,
    max_iter: int = 50,
    tol: float = 1e-6,
    reg: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple orthogonally-equivariant M-scatter via IRLS using Mahalanobis distances:
      w_i = min(1, c / d_i) where d_i = sqrt(x^T S^{-1} x)
      S <- sum w_i x x^T / sum w_i, then normalize tr(S)=d.
    This is not the only/best M-estimator, but it's robust + easy + rotation-equivariant.
    """
    d = 3
    c0 = geometric_median(P) if center is None else center
    X = P - c0
    n = X.shape[0]

    # init
    S = (X.T @ X) / max(n - 1, 1)
    S = S + reg * np.eye(d)
    S *= d / np.trace(S)

    for _ in range(max_iter):
        Sinv = np.linalg.inv(S)
        md2 = np.einsum("ni,ij,nj->n", X, Sinv, X)
        md = np.sqrt(np.maximum(md2, 1e-12))
        w = np.minimum(1.0, c_huber / np.maximum(md, 1e-12))
        wsum = float(np.sum(w))
        if wsum < 1e-12:
            break
        S_new = (X.T * w) @ X / wsum
        S_new += reg * np.eye(d)
        S_new *= d / np.trace(S_new)

        if np.linalg.norm(S_new - S, ord="fro") / np.linalg.norm(S, ord="fro") < tol:
            S = S_new
            break
        S = S_new

    S = 0.5 * (S + S.T)
    _, R = _eigh_sorted(S)
    return c0, R


ESTIMATORS: Dict[str, Callable[..., Tuple[np.ndarray, np.ndarray]]] = {
    "pca": basis_pca,
    "pca_normalized": basis_pca_normalized,
    "mcd": basis_mcd,
    "signcov": basis_signcov,
    "tyler": basis_tyler,
    "huber": basis_huber_scatter,
}


# =========================
# Sign-disambiguation scoring (your style)
# score_fn(X_centered, v) -> (score_pos, score_neg)
# Flip v if score_pos < score_neg
# =========================


def _score_count(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    return float((proj >= 0).sum()), float((proj < 0).sum())


def _score_sum_line_distance(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    # squared distance to line along v: ||x - (x·v)v||^2
    proj = X @ v
    perp = X - proj[:, None] * v
    d2 = np.sum(perp * perp, axis=1)
    return float(d2[proj >= 0].sum()), float(d2[proj < 0].sum())


def _score_r2(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    r2 = np.sum(X * X, axis=1)
    return float(r2[proj >= 0].sum()), float(r2[proj < 0].sum())


def _score_r4(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    r2 = np.sum(X * X, axis=1)
    r4 = r2 * r2
    return float(r4[proj >= 0].sum()), float(r4[proj < 0].sum())


def disambiguate_basis(
    X: np.ndarray,
    R: np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray], Tuple[float, float]],
) -> np.ndarray:
    """
    Given centered data X and an eigenbasis R (columns), flip signs of first two axes
    deterministically; set third as cross to enforce right-handedness.
    """
    v0 = R[:, 0].copy()
    v1 = R[:, 1].copy()

    s_pos, s_neg = score_fn(X, v0)
    if s_pos < s_neg:
        v0 = -v0

    s_pos, s_neg = score_fn(X, v1)
    if s_pos < s_neg:
        v1 = -v1

    v2 = np.cross(v0, v1)
    n2 = np.linalg.norm(v2)
    if n2 < 1e-12:
        # fallback: keep the original 3rd eigenvector, but re-orthonormalize
        v2 = R[:, 2].copy()
        # make v2 orthogonal to v0,v1
        v2 = v2 - (v2 @ v0) * v0 - (v2 @ v1) * v1
        n2 = np.linalg.norm(v2)
        if n2 < 1e-12:
            # final fallback: arbitrary orthogonal
            v2 = np.cross(v0, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(v2) < 1e-12:
                v2 = np.cross(v0, np.array([0.0, 1.0, 0.0]))
            v2 /= np.linalg.norm(v2)
        else:
            v2 /= n2
    else:
        v2 /= n2

    Rm = np.stack([v0, v1, v2], axis=1)
    return Rm


# =========================
# Chamfer (squared)
# =========================


def chamfer_distance_sq(P: np.ndarray, Q: np.ndarray, batch: int = 65536) -> float:
    def nn_sq(A, B):
        N = A.shape[0]
        mins = np.empty(N, dtype=np.float64)
        BT = B.T
        b2 = np.sum(B * B, axis=1, keepdims=True).T  # (1,M)
        for i in range(0, N, batch):
            a = A[i : i + batch]
            a2 = np.sum(a * a, axis=1, keepdims=True)  # (k,1)
            d2 = a2 + b2 - 2.0 * (a @ BT)  # (k,M)
            mins[i : i + len(a)] = np.min(d2, axis=1)
        return float(np.mean(mins))

    return 0.5 * (nn_sq(P, Q) + nn_sq(Q, P))


# =========================
# Scene helpers
# =========================


def list_scene_dirs(roots: List[str]) -> List[str]:
    dirs = []
    for r in roots:
        if any(ch in r for ch in "*?[]"):
            dirs.extend([p for p in glob.glob(r) if os.path.isdir(p)])
        elif os.path.isdir(r):
            dirs.append(r)
    good = []
    for d in sorted(set(dirs)):
        has_default = any(
            os.path.isfile(os.path.join(d, f"default{ext}")) for ext in (".ply", ".npy")
        )
        if has_default:
            good.append(d)
    return good


def gather_perturbations(scene_dir: str) -> List[str]:
    files = sorted(
        glob.glob(os.path.join(scene_dir, "*.ply"))
        + glob.glob(os.path.join(scene_dir, "*.npy"))
    )
    return [f for f in files if os.path.basename(f).split(".")[0] != "default"]


# =========================
# Main experiment
# =========================


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = float(np.dot(u, v))
    c = max(-1.0, min(1.0, c))
    return float(np.degrees(math.acos(c)))


def run(
    roots: List[str],
    estimators: List[str],
    voxel: float,
    fps: int,
    seed: int,
    sqrt_out: bool,
    out_csv: str,
):
    scenes = list_scene_dirs(roots)
    if not scenes:
        print(
            "No valid scene directories found (each needs default.ply or default.npy).",
            file=sys.stderr,
        )
        sys.exit(1)

    rows = []

    for sdir in scenes:
        # locate default
        default_path = None
        for ext in (".ply", ".npy"):
            p = os.path.join(sdir, "default" + ext)
            if os.path.isfile(p):
                default_path = p
                break
        if default_path is None:
            continue

        try:
            Pref = load_points(default_path)
        except Exception as e:
            print(f"[WARN] {sdir}: failed to load default: {e}", file=sys.stderr)
            continue

        Pref = preprocess(Pref, voxel, fps, seed)
        perts = gather_perturbations(sdir)
        if not perts:
            print(f"[INFO] {sdir}: no perturbations; skipping.", file=sys.stderr)
            continue

        for ppath in perts:
            try:
                P = load_points(ppath)
            except Exception as e:
                print(f"[WARN] {ppath}: failed to load: {e}", file=sys.stderr)
                continue
            P = preprocess(P, voxel, fps, seed)

            for est_name in estimators:
                if est_name not in ESTIMATORS:
                    raise KeyError(
                        f"Unknown estimator '{est_name}'. Available: {list(ESTIMATORS.keys())}"
                    )

                # Estimate basis on ref and tgt
                # (Some estimators optionally accept center param; we keep API simple by calling with one arg.)
                t0 = time.perf_counter()
                cref, Rref = ESTIMATORS[est_name](Pref)
                t_est_ref_ms = 1000.0 * (time.perf_counter() - t0)

                t0 = time.perf_counter()
                ctgt, Rtgt = ESTIMATORS[est_name](P)
                t_est_tgt_ms = 1000.0 * (time.perf_counter() - t0)

                Xref = Pref - cref
                Xtgt = P - ctgt

                Fref, Ftgt, d, ref_s, tgt_s, (a0, a1, a2), rot = (
                    choose_best_frame_by_chamfer(Xref, Rref, Xtgt, Rtgt, sqrt_out)
                )

                Pref_c = Xref @ Fref
                Ptgt_c = Xtgt @ Ftgt

                rows.append(
                    {
                        "scene": os.path.basename(sdir),
                        "perturbation": os.path.basename(ppath),
                        "estimator": est_name,
                        "ref_s0": ref_s[0],
                        "ref_s1": ref_s[1],
                        "tgt_s0": tgt_s[0],
                        "tgt_s1": tgt_s[1],
                        "N_ref": int(Pref_c.shape[0]),
                        "N_tgt": int(Ptgt_c.shape[0]),
                        "chamfer": float(d),
                        "angle_deg_0": float(a0),
                        "angle_deg_1": float(a1),
                        "angle_deg_2": float(a2),
                        "rot_angle_deg": float(rot),
                        "t_basis_ref_ms": float(t_est_ref_ms),
                        "t_basis_tgt_ms": float(t_est_tgt_ms),
                    }
                )

    if not rows:
        print("No distances computed.", file=sys.stderr)
        sys.exit(2)

    # Write CSV
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[OK] Wrote CSV: {out_csv}")
    # -------------------------
    # Global summary (group by estimator only)
    # -------------------------
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(r["estimator"], []).append(r)

    print("\n=== Global means (lower Chamfer is better) ===")
    best = None
    for est, rs in sorted(groups.items()):
        cham = np.array([x["chamfer"] for x in rs], dtype=float)
        a0 = np.array([x["angle_deg_0"] for x in rs], dtype=float)
        a1 = np.array([x["angle_deg_1"] for x in rs], dtype=float)
        a2 = np.array([x["angle_deg_2"] for x in rs], dtype=float)
        rot = np.array([x["rot_angle_deg"] for x in rs], dtype=float)

        mean_cham = float(np.mean(cham))
        mean_axis_ang = float(np.mean((a0 + a1 + a2) / 3.0))
        mean_rot = float(np.mean(rot))

        print(
            f"  {est:8s} : mean Chamfer = {mean_cham:.6f} | mean axis angle = {mean_axis_ang:.3f} deg | mean rot = {mean_rot:.3f} deg"
        )

        if best is None or mean_cham < best[0]:
            best = (mean_cham, est)

    if best is not None:
        print(f"\n[BEST] estimator={best[1]} with mean Chamfer={best[0]:.6f}")

    # -------------------------
    # Per-scene best (by mean Chamfer)
    # -------------------------
    scenes = sorted(set(r["scene"] for r in rows))
    print("\n=== Per-scene best by mean Chamfer ===")
    for s in scenes:
        sub = [r for r in rows if r["scene"] == s]
        if not sub:
            continue

        g2: Dict[str, List[dict]] = {}
        for r in sub:
            g2.setdefault(r["estimator"], []).append(r)

        best_s = None
        for est, rs in g2.items():
            mean_cham = float(np.mean([x["chamfer"] for x in rs]))
            if best_s is None or mean_cham < best_s[0]:
                best_s = (mean_cham, est)

        if best_s:
            print(f"  {s:20s} best={best_s[1]} mean Chamfer={best_s[0]:.6f}")

    print("\n=== Basis build time (ms) ===")
    for est, rs in sorted(groups.items()):
        ref = np.array([r["t_basis_ref_ms"] for r in rs], dtype=float)
        tgt = np.array([r["t_basis_tgt_ms"] for r in rs], dtype=float)
        both = np.concatenate([ref, tgt], axis=0)

        def pct(a, p):
            return float(np.percentile(a, p))

        print(
            f"  {est:8s} : mean={both.mean():.3f}  p50={pct(both,50):.3f}  p90={pct(both,90):.3f}  p99={pct(both,99):.3f}  (n={both.size})"
        )


# =========================
# CLI
# =========================


def parse_args():
    ap = argparse.ArgumentParser(
        description="Compare axis estimators by axis-angle + Chamfer after canonicalization."
    )
    ap.add_argument(
        "--roots",
        nargs="+",
        required=True,
        help="Scene dirs or globs (each must contain default.ply/.npy and perturbation .ply/.npy files).",
    )
    ap.add_argument(
        "--estimators",
        type=str,
        default="pca,pca_normalized,tyler,signcov,huber",
        help=f"Comma-separated estimators. Available: {','.join(ESTIMATORS.keys())}",
    )
    ap.add_argument("--voxel", type=float, default=0.0, help="Voxel size (0 disables).")
    ap.add_argument(
        "--fps", type=int, default=2048, help="Farthest-point samples (<=0 disables)."
    )
    ap.add_argument(
        "--seed", type=int, default=0, help="Seed (used only if you modify FPS)."
    )
    ap.add_argument(
        "--sqrt",
        action="store_true",
        help="Report sqrt of Chamfer (instead of squared).",
    )
    ap.add_argument(
        "--out", type=str, default="axis_results.csv", help="Output CSV path."
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    estimators = [e.strip() for e in args.estimators.split(",") if e.strip()]
    run(
        roots=args.roots,
        estimators=estimators,
        voxel=args.voxel,
        fps=args.fps,
        seed=args.seed,
        sqrt_out=args.sqrt,
        out_csv=args.out,
    )
