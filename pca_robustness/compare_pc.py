# pca_axes_compare.py
# Usage:
#   python pca_axes_compare.py --pc1 left_50mm.ply --pc2 right_50mm.ply --out viz.png

import argparse, os, math
import numpy as np
import matplotlib.pyplot as plt

# ---------- I/O ----------
def load_ply_points(path):
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(path)
        P = np.asarray(pcd.points, dtype=np.float64)
        return P[:, :3]
    except Exception:
        from plyfile import PlyData
        ply = PlyData.read(path)
        v = ply["vertex"]
        return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)

# ---------- Thinning ----------
def voxel_downsample(points, voxel_size):
    if voxel_size <= 0: return points
    grid = np.floor(points/voxel_size).astype(np.int64)
    keys, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((keys.shape[0], 3))
    np.add.at(sums, inv, points)
    return sums / counts[:,None]

def fps_numpy(points, n_samples, seed=0):
    if n_samples <= 0 or len(points)==0: return points
    N = points.shape[0]; n_samples = min(n_samples, N)
    sel = np.zeros(n_samples, dtype=int)
    c = points.mean(0)
    d0 = np.sum((points-c)**2,1)
    idx0 = np.argmax(d0); sel[0]=idx0
    d = np.sum((points - points[idx0])**2,1)
    for i in range(1,n_samples):
        idx = np.argmax(d); sel[i]=idx
        d = np.minimum(d, np.sum((points - points[idx])**2,1))
    return points[sel]

def voxel_then_fps(P, voxel_size, fps_n, seed=0):
    P = voxel_downsample(P, voxel_size)
    return fps_numpy(P, fps_n, seed=seed) if fps_n>0 else P

# ---------- PCA ----------
def pca_majority_sign(P):
    c = P.mean(0)
    X = P-c
    C = (X.T@X)/(len(P)-1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; R = vecs[:,order]
    # majority side for first 2
    for k in range(2):
        v=R[:,k]; dots=X@v
        if np.count_nonzero(dots>=0) < np.count_nonzero(dots<0):
            R[:,k]=-v
    # v3 via cross
    R[:,2]=np.cross(R[:,0],R[:,1]); R[:,2]/=np.linalg.norm(R[:,2])
    if np.linalg.det(R)<0: R[:,2]=-R[:,2]
    return c,R,vals

# ---------- Viz helpers ----------
def equal_axes(ax, P_list):
    allp = np.vstack([p for p in P_list if p.size])
    mins, maxs = allp.min(0), allp.max(0)
    ctr = (mins+maxs)/2; rng = (maxs-mins).max()
    for a in 'xyz':
        getattr(ax, f"set_{a}lim")(ctr["xyz".index(a)]-rng/2, ctr["xyz".index(a)]+rng/2)

def draw_frame(ax, c, R, scale=0.3, bidir=True, lw=2, prefix=""):
    colors=['r','g','b']
    for k in range(3):
        v=R[:,k]; v=v/np.linalg.norm(v)
        ax.quiver(c[0],c[1],c[2],v[0],v[1],v[2],
                  length=scale,normalize=True,color=colors[k],lw=lw)
        if bidir:
            ax.quiver(c[0],c[1],c[2],-v[0],-v[1],-v[2],
                      length=scale,normalize=True,color=colors[k],lw=lw)

# ---------- Main ----------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pc1",required=True)
    ap.add_argument("--pc2",required=True)
    ap.add_argument("--out",default="pca_compare.png")
    ap.add_argument("--voxel_size",type=float,default=0.0)
    ap.add_argument("--fps_n",type=int,default=0)
    ap.add_argument("--title1",default="Cloud 1")
    ap.add_argument("--title2",default="Cloud 2")
    args=ap.parse_args()

    P1=load_ply_points(args.pc1); P2=load_ply_points(args.pc2)
    if args.voxel_size>0 or args.fps_n>0:
        P1=voxel_then_fps(P1,args.voxel_size,args.fps_n)
        P2=voxel_then_fps(P2,args.voxel_size,args.fps_n)

    c1,R1,e1=pca_majority_sign(P1)
    c2,R2,e2=pca_majority_sign(P2)

    fig=plt.figure(figsize=(15,5))
    ax1=fig.add_subplot(131,projection="3d")
    ax2=fig.add_subplot(132,projection="3d")
    ax3=fig.add_subplot(133,projection="3d")

    ax1.scatter(P1[:,0],P1[:,1],P1[:,2],s=1)
    draw_frame(ax1,c1,R1,scale=0.3*(P1.max(0)-P1.min(0)).max())
    equal_axes(ax1,[P1]); ax1.set_title(args.title1)

    ax2.scatter(P2[:,0],P2[:,1],P2[:,2],s=1)
    draw_frame(ax2,c2,R2,scale=0.3*(P2.max(0)-P2.min(0)).max())
    equal_axes(ax2,[P2]); ax2.set_title(args.title2)

    # combined: both at origin
    draw_frame(ax3,np.zeros(3),R1,scale=0.5,lw=2)
    draw_frame(ax3,np.zeros(3),R2,scale=0.5,lw=1.2)
    equal_axes(ax3,[np.zeros((1,3))])
    ax3.set_title("Both PCA frames @ origin")
    for a in (ax1,ax2,ax3):
        a.set_xlabel("X"); a.set_ylabel("Y"); a.set_zlabel("Z")

    fig.tight_layout(); fig.savefig(args.out,dpi=200)
    print(f"Saved {args.out}")

if __name__=="__main__": main()

