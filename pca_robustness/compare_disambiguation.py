#!/usr/bin/env python3
"""
Chamfer vs. PCA-disambiguation benchmark on real point-cloud folders.

Folder layout per scene:
  /path/to/Scene_001/
      default.ply            <-- baseline (required)
      perturb1.ply
      perturb2.ply
      ...
  /path/to/Scene_002/
      default.ply
      *.ply

Run:
  python disamb_chamfer.py --roots Scene_*/ --methods count,sum_line,r2 --canon pca \
      --voxel 0.01 --fps 2048 --out results.csv

Notes:
- Requires Open3D for .ply IO (pip install open3d). If you store .npy, those are supported too.
- Chamfer here is squared by default; use --sqrt to report sqrt distances.
"""

import os
import sys
import csv
import math
import glob
import argparse
from typing import Callable, Dict, List, Tuple

import numpy as np

# ------------- Optional Open3D for PLY I/O -------------
try:
    import open3d as o3d
    O3D = True
except Exception:
    O3D = False


# ------------- I/O -------------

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
            raise RuntimeError(f"Open3D not available to read {ext} files. pip install open3d")
        pcd = o3d.io.read_point_cloud(path)
        P = np.asarray(pcd.points, dtype=np.float64)
        if P.size == 0:
            raise ValueError(f"{path}: no points")
        return P
    raise ValueError(f"Unsupported file type: {path}")


# ------------- Preprocessing -------------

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
    rng = np.random.default_rng(seed)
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


# ------------- Canonicalization (none/center/PCA+disamb) -------------

def pca_eig_basis(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = P.mean(axis=0)
    X = P - c
    # covariance
    C = (X.T @ X) / max(len(P) - 1, 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    R = vecs[:, order]  # columns: principal directions
    return c, R

# ---- Disambiguation registry ----
# A "disambiguation method" scores the two half-sets split by sign of projection onto v.
# Signature: score_fn(X_centered: np.ndarray, v: np.ndarray) -> (score_pos, score_neg)
# We flip v if score_pos < score_neg (so "positive" side becomes the heavier side by this score).

def _score_count(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    return float((proj >= 0).sum()), float((proj < 0).sum())

def _score_sum_line_distance(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    # Distance to the line through origin along v: ||(I - vv^T) x||
    # Use squared distances (monotone, cheaper to sum).
    vvT = np.outer(v, v)
    perp = X - (X @ v)[:, None] * v  # equivalent to (I - vv^T) X
    d2 = np.sum(perp * perp, axis=1)
    proj = X @ v
    return float(d2[proj >= 0].sum()), float(d2[proj < 0].sum())

def _score_r2(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    r2 = np.sum(X * X, axis=1)
    proj = X @ v
    return float(r2[proj >= 0].sum()), float(r2[proj < 0].sum())

def _score_r4(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    r2 = np.sum(X * X, axis=1)
    r4 = r2 * r2
    proj = X @ v
    return float(r4[proj >= 0].sum()), float(r4[proj < 0].sum())

def _score_absx(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    s = np.abs(X[:, 0])
    return float(s[proj >= 0].sum()), float(s[proj < 0].sum())

def _score_absy(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    s = np.abs(X[:, 1])
    return float(s[proj >= 0].sum()), float(s[proj < 0].sum())

def _score_absz(X: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    proj = X @ v
    s = np.abs(X[:, 2])
    return float(s[proj >= 0].sum()), float(s[proj < 0].sum())

DISAMB_REGISTRY: Dict[str, Callable[[np.ndarray, np.ndarray], Tuple[float, float]]] = {
    "count": _score_count,
    "sum_line": _score_sum_line_distance,
    "r2": _score_r2,
    "r4": _score_r4,
    "absx": _score_absx,
    "absy": _score_absy,
    "absz": _score_absz,
}

def canonicalize_none(P: np.ndarray) -> np.ndarray:
    return P

def canonicalize_center(P: np.ndarray) -> np.ndarray:
    return P - P.mean(axis=0)

def canonicalize_pca_with_disamb(P: np.ndarray, methods: List[str]) -> Dict[str, np.ndarray]:
    """
    Returns canonicalized copies for each disambiguation method.
    For each method:
      - get PCA basis
      - for k in {0,1}: flip v_k so the chosen score of the positive side >= negative side
      - set v2 = v0 x v1 to enforce right-handedness
    """
    c, R = pca_eig_basis(P)
    X = P - c
    out = {}
    for m in methods:
        if m not in DISAMB_REGISTRY:
            raise KeyError(f"Unknown disambiguation method '{m}'. Available: {list(DISAMB_REGISTRY.keys())}")
        score_fn = DISAMB_REGISTRY[m]
        v0 = R[:, 0].copy()
        v1 = R[:, 1].copy()

        # Disambiguate v0
        s_pos, s_neg = score_fn(X, v0)
        if s_pos < s_neg:
            v0 = -v0

        # Disambiguate v1 (independently)
        s_pos1, s_neg1 = score_fn(X, v1)
        if s_pos1 < s_neg1:
            v1 = -v1

        # Enforce right-handed frame
        v2 = np.cross(v0, v1)
        n2 = np.linalg.norm(v2)
        if n2 < 1e-12:
            # degeneracy fallback: reuse original 3rd PC orientation
            v2 = R[:, 2].copy()
        else:
            v2 /= n2

        Rm = np.stack([v0, v1, v2], axis=1)
        out[m] = X @ Rm  # (P - c) @ Rm
    return out


# ------------- Chamfer (squared by default) -------------

def chamfer_distance_sq(P: np.ndarray, Q: np.ndarray, batch: int = 65536) -> float:
    def nn_sq(A, B):
        N = A.shape[0]
        mins = np.empty(N, dtype=np.float64)
        BT = B.T
        b2 = np.sum(B * B, axis=1, keepdims=True).T  # (1,M)
        for i in range(0, N, batch):
            a = A[i:i+batch]
            a2 = np.sum(a * a, axis=1, keepdims=True)  # (k,1)
            d2 = a2 + b2 - 2.0 * (a @ BT)              # (k,M)
            mins[i:i+len(a)] = np.min(d2, axis=1)
        return float(np.mean(mins))
    return 0.5 * (nn_sq(P, Q) + nn_sq(Q, P))


# ------------- Main experiment -------------

def list_scene_dirs(roots: List[str]) -> List[str]:
    dirs = []
    for r in roots:
        if any(ch in r for ch in "*?[]"):
            dirs.extend([p for p in glob.glob(r) if os.path.isdir(p)])
        elif os.path.isdir(r):
            dirs.append(r)
    # Must contain default.ply (or .npy)
    good = []
    for d in sorted(set(dirs)):
        has_default = any(os.path.isfile(os.path.join(d, f"default" + ext)) for ext in (".ply", ".npy"))
        if has_default:
            good.append(d)
    return good

def gather_perturbations(scene_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(scene_dir, "*.ply")) + glob.glob(os.path.join(scene_dir, "*.npy")))
    files = [f for f in files if os.path.basename(f).split(".")[0] != "default"]
    return files

def run(
    roots: List[str],
    canon: str,
    methods: List[str],
    voxel: float,
    fps: int,
    seed: int,
    sqrt_out: bool,
    out_csv: str,
):
    scenes = list_scene_dirs(roots)
    if not scenes:
        print("No valid scene directories found (each needs default.ply or default.npy).", file=sys.stderr)
        sys.exit(1)

    rows = []
    for sdir in scenes:
        # Load baseline
        default_path = None
        for ext in (".ply", ".npy"):
            p = os.path.join(sdir, "default" + ext)
            if os.path.isfile(p):
                default_path = p; break
        if default_path is None:
            continue

        try:
            Pref = load_points(default_path)
        except Exception as e:
            print(f"[WARN] {sdir}: failed to load default: {e}", file=sys.stderr)
            continue

        Pref = preprocess(Pref, voxel, fps, seed)

        # Prepare canonicalized refs
        ref_canon_map = {}
        if canon == "none":
            ref_canon_map["none"] = canonicalize_none(Pref)
        elif canon == "center":
            ref_canon_map["center"] = canonicalize_center(Pref)
        elif canon == "pca":
            ref_canon_map = canonicalize_pca_with_disamb(Pref, methods)
        else:
            raise ValueError("--canon must be one of: none, center, pca")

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

            if canon == "pca":
                tgt_map = canonicalize_pca_with_disamb(P, methods)
                for m in methods:
                    d = chamfer_distance_sq(ref_canon_map[m], tgt_map[m])
                    if sqrt_out:
                        d = math.sqrt(max(d, 0.0))
                    rows.append({
                        "scene": os.path.basename(sdir),
                        "perturbation": os.path.basename(ppath),
                        "method": m,
                        "canon": "pca",
                        "N_ref": ref_canon_map[m].shape[0],
                        "N_tgt": tgt_map[m].shape[0],
                        "chamfer": d,
                    })
            else:
                if canon == "none":
                    Tref = ref_canon_map["none"]
                    Ttgt = canonicalize_none(P)
                else:
                    Tref = ref_canon_map["center"]
                    Ttgt = canonicalize_center(P)
                d = chamfer_distance_sq(Tref, Ttgt)
                if sqrt_out:
                    d = math.sqrt(max(d, 0.0))
                rows.append({
                    "scene": os.path.basename(sdir),
                    "perturbation": os.path.basename(ppath),
                    "method": "n/a",
                    "canon": canon,
                    "N_ref": Tref.shape[0],
                    "N_tgt": Ttgt.shape[0],
                    "chamfer": d,
                })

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

    # Print summary
    def summarize(filter_fn):
        vals = [r["chamfer"] for r in rows if filter_fn(r)]
        a = np.array(vals, dtype=float)
        if a.size == 0: return np.nan
        return float(a.mean())

    print("\n=== Global averages ===")
    if any(r["canon"] == "pca" for r in rows):
        for m in (methods if methods else []):
            avg = summarize(lambda r: r["canon"] == "pca" and r["method"] == m)
            print(f"  PCA[{m:8s}]  mean Chamfer = {avg:.6f}")
    if any(r["canon"] == "center" for r in rows):
        avg = summarize(lambda r: r["canon"] == "center")
        print(f"  Center       mean Chamfer = {avg:.6f}")
    if any(r["canon"] == "none" for r in rows):
        avg = summarize(lambda r: r["canon"] == "none")
        print(f"  Raw          mean Chamfer = {avg:.6f}")

    # Per-scene averages (helpful sanity check)
    scenes = sorted(set(r["scene"] for r in rows))
    print("\n=== Per-scene averages ===")
    for s in scenes:
        subset = [r for r in rows if r["scene"] == s]
        if not subset: continue
        if any(r["canon"] == "pca" for r in subset):
            for m in (methods if methods else []):
                a = np.mean([r["chamfer"] for r in subset if r["canon"] == "pca" and r["method"] == m])
                print(f"  {s:20s} PCA[{m:8s}]  {a:.6f}")
        if any(r["canon"] == "center" for r in subset):
            a = np.mean([r["chamfer"] for r in subset if r["canon"] == "center"])
            print(f"  {s:20s} Center       {a:.6f}")
        if any(r["canon"] == "none" for r in subset):
            a = np.mean([r["chamfer"] for r in subset if r["canon"] == "none"])
            print(f"  {s:20s} Raw          {a:.6f}")


# ------------- CLI -------------

def parse_args():
    ap = argparse.ArgumentParser(description="Average Chamfer vs. disambiguation methods across scene folders.")
    ap.add_argument("--roots", nargs="+", required=True,
                    help="Scene dirs or globs (each must contain default.ply/.npy and perturbation .ply/.npy files).")
    ap.add_argument("--canon", choices=["none", "center", "pca"], default="pca",
                    help="Canonicalization mode.")
    ap.add_argument("--methods", type=str, default="count,sum_line,r2",
                    help="Comma-separated disambiguation methods (used only if --canon pca). "
                         f"Available: {','.join(DISAMB_REGISTRY.keys())}")
    ap.add_argument("--voxel", type=float, default=0.0, help="Voxel size (0 disables).")
    ap.add_argument("--fps", type=int, default=2048, help="Farthest-point samples (<=0 disables).")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for FPS.")
    ap.add_argument("--sqrt", action="store_true", help="Report sqrt of Chamfer (instead of squared).")
    ap.add_argument("--out", type=str, default="chamfer_results.csv", help="Output CSV path.")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    run(
        roots=args.roots,
        canon=args.canon,
        methods=methods,
        voxel=args.voxel,
        fps=args.fps,
        seed=args.seed,
        sqrt_out=args.sqrt,
        out_csv=args.out,
    )

