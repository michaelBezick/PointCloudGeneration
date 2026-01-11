import argparse, math
from pathlib import Path
import numpy as np
import cv2
import open3d as o3d  # for PLY I/O only (no GL viewer)

# ---------------- I/O ----------------

def load_points_and_colors(ply_path: str, max_points=1_000_000):
    mesh = o3d.io.read_triangle_mesh(ply_path)
    if mesh.has_vertices():
        V = np.asarray(mesh.vertices, dtype=np.float32)
        if mesh.has_vertex_colors():
            C = (np.asarray(mesh.vertex_colors, dtype=np.float32) * 255.0).clip(0,255).astype(np.uint8)
        else:
            C = np.full((V.shape[0], 3), 200, np.uint8)
    else:
        pcd = o3d.io.read_point_cloud(ply_path)
        V = np.asarray(pcd.points, dtype=np.float32)
        if pcd.has_colors():
            C = (np.asarray(pcd.colors, dtype=np.float32) * 255.0).clip(0,255).astype(np.uint8)
        else:
            C = np.full((V.shape[0], 3), 200, np.uint8)

    n = V.shape[0]
    if n > max_points:
        idx = np.random.default_rng(0).choice(n, size=max_points, replace=False)
        V, C = V[idx], C[idx]
    return V, C


# ------------- Small linalg helpers -------------

def rodrigues(axis, theta):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12: return np.eye(3)
    a = axis / n
    x, y, z = a
    c, s, C = math.cos(theta), math.sin(theta), 1-math.cos(theta)
    return np.array([
        [x*x*C + c,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, y*y*C + c,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, z*z*C + c  ],
    ], float)

def as_h(R, t):
    T = np.eye(4, dtype=float)
    T[:3,:3] = R
    T[:3, 3] = t
    return T


# ------------- Camera (Blender-like tumble/pan/zoom) -------------

class SimpleCamera:
    def __init__(self, target, dist, w=1280, h=800, fov_deg=60.0):
        self.w, self.h = w, h
        self.fov = math.radians(fov_deg)
        self.cx, self.cy = w/2.0, h/2.0
        self.f = (w/2.0)/max(1e-6, math.tan(self.fov/2.0))
        self.yaw = 0.0
        self.pitch = 0.0
        self.dist = max(1e-3, float(dist))
        self.target = target.astype(np.float32)
        self.pos = self._spherical_to_pos()

    def _spherical_to_pos(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        dir_cam = np.array([cp*sy, sp, cp*cy], np.float32)  # target->camera
        return self.target + dir_cam * self.dist

    def _basis(self):
        forward = (self.target - self.pos).astype(np.float32)
        z = forward / (np.linalg.norm(forward)+1e-12)
        up = np.array([0,1,0], np.float32)
        x = np.cross(up, z); x /= (np.linalg.norm(x)+1e-12)
        y = np.cross(z, x);  y /= (np.linalg.norm(y)+1e-12)
        return np.stack([x,y,z], axis=1)  # columns: right, up, forward

    def orbit(self, dx_pixels, dy_pixels, sensitivity=0.005):
        self.yaw   += dx_pixels * sensitivity
        self.pitch  = float(np.clip(self.pitch + dy_pixels * sensitivity,
                                    -math.radians(89), math.radians(89)))
        self.pos = self._spherical_to_pos()

    def pan(self, dx_pixels, dy_pixels):
        R = self._basis()
        right, up = R[:,0], R[:,1]
        scale = self.dist / self.f
        self.target += (-dx_pixels * scale) * right + (dy_pixels * scale) * up
        self.pos = self._spherical_to_pos()

    def dolly(self, scroll_steps, factor=1.1):
        if scroll_steps > 0:  self.dist /= (factor ** scroll_steps)
        if scroll_steps < 0:  self.dist *= (factor ** (-scroll_steps))
        self.dist = max(1e-3, self.dist); self.pos = self._spherical_to_pos()

    def focus(self, point3):
        self.target = point3.astype(np.float32)
        self.pos = self._spherical_to_pos()

    def project(self, Pw):
        R = self._basis()
        t = -R.T @ self.pos
        Xc = (Pw @ R) + t
        z = Xc[:,2]
        valid = z > 1e-6
        zsafe = np.where(valid, z, 1.0)
        x = (self.f * (Xc[:,0] / zsafe)) + self.cx
        y = (self.f * (Xc[:,1] / zsafe)) + self.cy
        return x, y, z, valid


# ------------- Scene & Axis -------------

class Scene:
    """Scene transform (render-only)."""
    def __init__(self):
        self.S = np.eye(4, dtype=float)

    def apply_to_points(self, V):
        Vh = np.c_[V, np.ones((V.shape[0],1))]
        Wh = (Vh @ self.S.T)
        return Wh[:,:3].astype(np.float32)

class AxisPose:
    """Axis pose T in ORIGINAL cloud coordinates (this is what we save)."""
    def __init__(self, origin):
        self.T = np.eye(4, dtype=float)
        self.T[:3,3] = origin
        self.local_mode = True  # LOCAL/WORLD for AXIS target

    def translate_local_axis(self, axis_idx, amount):
        if self.local_mode:
            v_local = np.zeros(3); v_local[axis_idx] = amount
            self.T[:3,3] += self.T[:3,:3] @ v_local
        else:
            # 'amount' is already world units along the world axis (we pass that in)
            pass

    def translate_world_vec(self, v_world):
        self.T[:3,3] += v_world

    def rotate_about_axis(self, axis_idx, theta, world_axis=None):
        if self.local_mode:
            R = rodrigues([1,0,0] if axis_idx==0 else ([0,1,0] if axis_idx==1 else [0,0,1]), theta)
            self.T[:3,:3] = self.T[:3,:3] @ R   # post-multiply (local)
        else:
            # rotate in world space around provided axis direction
            if world_axis is None: return
            Rw = rodrigues(world_axis, theta)
            self.T[:3,:3] = Rw @ self.T[:3,:3]  # pre-multiply (world)

    def save(self, out_path: Path):
        np.save(out_path, self.T)
        R, o = self.T[:3,:3], self.T[:3,3]
        x = R[:,0]/(np.linalg.norm(R[:,0])+1e-12)
        y = R[:,1]/(np.linalg.norm(R[:,1])+1e-12)
        z = R[:,2]/(np.linalg.norm(R[:,2])+1e-12)
        print(f"Saved axis → {out_path}")
        print("Origin:", o); print("X:", x); print("Y:", y); print("Z:", z)


# ------------- Rendering -------------

def render(Vw, C, cam: SimpleCamera, Tworld, img_w, img_h, hover_axis=None):
    img = np.zeros((img_h, img_w, 3), np.uint8); img[:] = (22,22,26)

    # points
    u,v,z,valid = cam.project(Vw)
    if valid.any():
        idx = np.where(valid)[0]
        order = idx[np.argsort(z[idx])[::-1]]
        uu = u[order].astype(np.int32); vv = v[order].astype(np.int32)
        mask = (uu>=0)&(uu<img_w)&(vv>=0)&(vv<img_h)
        if mask.any():
            img[vv[mask], uu[mask]] = C[order][mask][:, ::-1]

    # axis gizmo
    o_w = Tworld[:3,3]
    R_w = Tworld[:3,:3]
    L = np.linalg.norm(Vw.max(0)-Vw.min(0)) * 0.15
    ends = [o_w + L*R_w[:,0], o_w + L*R_w[:,1], o_w + L*R_w[:,2]]
    P = np.vstack([o_w, *ends])
    U,V,_,val = cam.project(P)
    colors = [(0,0,255),(0,255,0),(255,0,0)]  # BGR for X,Y,Z
    if val.all():
        O = (int(U[0]), int(V[0]))
        for i in range(3):
            P2 = (int(U[i+1]), int(V[i+1]))
            thick = 4 if (hover_axis==i) else 2
            cv2.line(img, O, P2, colors[i], thick, cv2.LINE_AA)
            cv2.circle(img, P2, 4, colors[i], -1)
        cv2.circle(img, O, 5, (255,255,255), -1)
    return img, (U, V) if val.all() else (None, None)


# ------------- Annotator (mouse-first UX) -------------

class Annotator:
    def __init__(self, ply, w=1280, h=800):
        self.V0, self.C = load_points_and_colors(ply)
        self.min, self.max = self.V0.min(0), self.V0.max(0)
        center = (self.min + self.max) * 0.5
        extent = float(np.linalg.norm(self.max - self.min))
        dist0 = max(extent * 1.5, 1e-2)

        self.cam = SimpleCamera(center, dist0, w, h, 60)
        self.scene = Scene()
        self.axis  = AxisPose(center)

        self.mode_target = 'AXIS'            # AXIS or SCENE
        self.axis_selected = 0               # 0=x,1=y,2=z
        self.tool = None                      # None | 'G' | 'R'
        self.dragging = False
        self.last_xy = None
        self.axis_screen = None              # (U,V) of [origin,x,y,z]
        self.hover_axis = None               # 0/1/2 or None
        self.out_path = Path(ply).with_suffix(".npy")

        self.win = "Axis Annotator (Mouse Pro)"
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, w, h)
        cv2.setMouseCallback(self.win, self._on_mouse)

    # ---------- picking/highlight ----------
    def _update_hover(self, mx, my):
        if self.axis_screen is None: 
            self.hover_axis = None
            return
        U,V = self.axis_screen
        O = np.array([U[0], V[0]])
        hover = None; best = 1e9
        for i in range(3):
            P = np.array([U[i+1], V[i+1]])
            seg = P - O
            segn = np.linalg.norm(seg)
            if segn < 1e-6: continue
            t = np.clip(np.dot(np.array([mx, my]) - O, seg) / (segn**2), 0, 1)
            closest = O + t*seg
            d = np.linalg.norm(np.array([mx, my]) - closest)
            if d < best and d <= 12.0:
                best = d; hover = i
        self.hover_axis = hover

    def _screen_axis_dir(self, axis_idx, o_w, a_w):
        U,V,_,valid = self.cam.project(np.vstack([o_w, o_w + a_w]))
        if not valid.all(): return None
        d = np.array([U[1]-U[0], V[1]-V[0]])
        n = np.linalg.norm(d)
        if n < 1e-6: return None
        return d / n

    # ---------- mouse ----------
    def _on_mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_MOUSEMOVE:
            if self.dragging:
                dx = x - self.last_xy[0]; dy = y - self.last_xy[1]
                self._drag(dx, dy, flags)
                self.last_xy = (x, y)
            else:
                self._update_hover(x, y)

        elif event == cv2.EVENT_LBUTTONDOWN:
            self.last_xy = (x, y)
            # If in a tool (G or R) and an axis is hovered, pick that axis; else orbit
            if self.tool in ('G','R') and self.hover_axis is not None:
                self.axis_selected = self.hover_axis
                self.dragging = True
            elif self.hover_axis is not None:
                # Clicking an axis just selects it (no drag) — like Blender
                self.axis_selected = self.hover_axis
            else:
                self.dragging = True  # orbit

        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            self.last_xy = (x, y)
            self.dragging = True  # pan

        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self.dragging = False

        elif event == cv2.EVENT_MOUSEWHEEL:
            scroll = 1 if flags > 0 else -1
            self.cam.dolly(scroll)

    def _drag(self, dx, dy, flags):
        fine = (flags & cv2.EVENT_FLAG_SHIFTKEY) != 0
        if fine: dx *= 0.25; dy *= 0.25

        if self.tool == 'G':
            self._drag_translate(dx, dy)
        elif self.tool == 'R':
            self._drag_rotate(dx, dy)
        else:
            # camera navigation: LMB=orbit, RMB/MMB=pan (OpenCV can’t distinguish reliably; use buttons pattern)
            # Heuristic: if CTRL held, force pan; else orbit for LMB, pan for RMB/MMB
            ctrl = (flags & cv2.EVENT_FLAG_CTRLKEY) != 0
            if ctrl:
                self.cam.pan(dx, dy)
            else:
                # Assume LMB: orbit, RMB/MMB: pan — we can’t detect here,
                # but in practice users orbit with LMB in this mode.
                self.cam.orbit(dx, dy)

    # ---------- tools ----------
    def _drag_translate(self, dx, dy):
        Tworld = self.scene.S @ self.axis.T
        o_w = Tworld[:3,3]
        a_local = self.axis.T[:3, self.axis_selected]  # in original coords
        a_w = (self.scene.S[:3,:3] @ a_local)
        a_w = a_w / (np.linalg.norm(a_w) + 1e-12)

        dir2 = self._screen_axis_dir(self.axis_selected, o_w, a_w)
        if dir2 is None: return
        s_pixels = dx*dir2[0] + dy*dir2[1]

        # world-units per pixel at axis origin depth
        _,_,z,valid = self.cam.project(o_w.reshape(1,3))
        if not valid[0]: return
        world_per_px = z[0] / self.cam.f
        delta = s_pixels * world_per_px  # scalar amount along axis

        if self.mode_target == 'AXIS':
            if self.axis.local_mode:
                self.axis.translate_local_axis(self.axis_selected, delta)
            else:
                self.axis.translate_world_vec(delta * a_w)
        else:
            # scene + axis move together
            D = as_h(np.eye(3), delta * a_w)
            self.scene.S = D @ self.scene.S
            self.axis.T  = D @ self.axis.T

    def _drag_rotate(self, dx, dy):
        Tworld = self.scene.S @ self.axis.T
        o_w = Tworld[:3,3]
        a_local = self.axis.T[:3, self.axis_selected]
        a_w = (self.scene.S[:3,:3] @ a_local)
        a_w = a_w / (np.linalg.norm(a_w) + 1e-12)

        dir2 = self._screen_axis_dir(self.axis_selected, o_w, a_w)
        if dir2 is None: return
        s_pixels = dx*dir2[0] + dy*dir2[1]

        theta = math.radians(0.6 * s_pixels)  # ~0.6° per pixel; Shift halves earlier

        if self.mode_target == 'AXIS':
            if self.axis.local_mode:
                self.axis.rotate_about_axis(self.axis_selected, theta)
            else:
                self.axis.rotate_about_axis(self.axis_selected, theta, world_axis=a_w)
        else:
            # Rotate scene + axis around world axis through axis origin
            Rw = rodrigues(a_w, theta)
            o = o_w
            D = as_h(Rw, (np.eye(3) - Rw) @ o)
            self.scene.S = D @ self.scene.S
            self.axis.T  = D @ self.axis.T

    # ---------- main loop ----------
    def loop(self):
        while True:
            Vw = self.scene.apply_to_points(self.V0)
            Tworld = self.scene.S @ self.axis.T

            img, self.axis_screen = render(Vw, self.C, self.cam, Tworld, self.cam.w, self.cam.h,
                                           hover_axis=(self.hover_axis if self.tool is None else self.axis_selected))

            # HUD
            lines = [
                f"Target: {self.mode_target} (M)   Space (AXIS): {'LOCAL' if self.axis.local_mode else 'WORLD'} (L)   Selected: {'XYZ'[self.axis_selected]}",
                f"Tools: G=Grab/Translate  R=Rotate  (click axis or press X/Y/Z to select; Shift=fine)",
                "Camera: LMB orbit, RMB/MMB pan, wheel zoom, F focus axis, Esc/Q quit, S save axis",
            ]
            y = 22
            for ln in lines:
                cv2.putText(img, ln, (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(img, ln, (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
                y += 22

            cv2.imshow(self.win, img)
            k = cv2.waitKeyEx(1)
            if k == -1: 
                continue

            if k in (27, ord('q'), ord('Q')):  # Esc or Q
                break
            if k in (ord('s'), ord('S')):
                self.axis.save(self.out_path); 
                continue
            if k in (ord('m'), ord('M')):
                self.mode_target = 'SCENE' if self.mode_target=='AXIS' else 'AXIS'; 
                continue
            if k in (ord('l'), ord('L')):
                self.axis.local_mode = not self.axis.local_mode; 
                continue
            if k in (ord('x'), ord('X')): self.axis_selected = 0; continue
            if k in (ord('y'), ord('Y')): self.axis_selected = 1; continue
            if k in (ord('z'), ord('Z')): self.axis_selected = 2; continue
            if k in (ord('g'), ord('G')): self.tool = 'G'; continue
            if k in (ord('r'), ord('R')): self.tool = 'R'; continue
            if k in (ord('f'), ord('F')):
                # focus camera target on axis origin (in world space)
                Tworld = self.scene.S @ self.axis.T
                self.cam.focus(Tworld[:3,3])
                continue
            if k in (ord(' '),):  # space to exit tool
                self.tool = None
                continue

        cv2.destroyAllWindows()


# ------------- entry -------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply", type=str)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=800)
    args = ap.parse_args()

    Annotator(args.ply, args.w, args.h).loop()

if __name__ == "__main__":
    main()

