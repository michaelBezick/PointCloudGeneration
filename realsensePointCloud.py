import os
import numpy as np
import cv2
import open3d as o3d
import pyrealsense2 as rs
from matplotlib import pyplot as plt

from realsense_depth import DepthCamera

# -------------------- GUI + Save helpers --------------------

def ask_save_path(default_name="point_cloud.ply"):
    """
    Try to open a Save As dialog (Tk). If that fails (no DISPLAY / Tk),
    fall back to terminal input(). Returns a path (str) or None if cancelled.
    """
    # Try Tk dialog
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.asksaveasfilename(
            title="Save point cloud as",
            defaultextension=".ply",
            filetypes=[("PLY point cloud", "*.ply")],
            initialfile=default_name,
        )
        root.update()
        root.destroy()
        if not path:
            return None
        if not path.lower().endswith(".ply"):
            path += ".ply"
        return path
    except Exception:
        # Fallback: terminal prompt
        try:
            print("\nEnter filename to save (.ply). Leave blank to cancel.")
            name = input(f"Filename [{default_name}]: ").strip()
            if not name:
                return None
            if not name.lower().endswith(".ply"):
                name += ".ply"
            return os.path.abspath(name)
        except KeyboardInterrupt:
            return None


def createPointCloudO3D(color_frame, depth_frame, estimate_normals=True):
    """
    Create (not save) an Open3D point cloud from RealSense frames.
    """
    color_np = np.asanyarray(color_frame.get_data())
    H, W, _ = color_np.shape
    color_img = o3d.geometry.Image(color_np)

    depth_np = np.asanyarray(depth_frame.get_data())
    depth_img = o3d.geometry.Image(depth_np)

    intr = color_frame.profile.as_video_stream_profile().intrinsics
    pinhole = o3d.camera.PinholeCameraIntrinsic(
        W, H, intr.fx, intr.fy, intr.ppx, intr.ppy
    )

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_img, depth_img, convert_rgb_to_intensity=False
    )

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, pinhole)

    # Flip so it’s upright
    pcd.transform([[1, 0, 0, 0],
                   [0,-1, 0, 0],
                   [0, 0,-1, 0],
                   [0, 0, 0, 1]])

    if estimate_normals:
        pcd.estimate_normals()
    return pcd


# -------------------- Main loop --------------------

resolution_width, resolution_height = (640, 480)

def main():
    cam = DepthCamera(resolution_width, resolution_height)
    _ = cam.get_depth_scale()  # kept if you need it later

    win = "RGB"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    # Show a help overlay + click-to-save fallback
    trigger_save = False
    last_saved_text = ""
    last_saved_tick = 0

    # Mouse fallback: left click to trigger save (useful if waitKey drops keys)
    def on_mouse(event, x, y, flags, userdata):
        nonlocal trigger_save
        if event == cv2.EVENT_LBUTTONDOWN:
            trigger_save = True
    cv2.setMouseCallback(win, on_mouse)

    while True:
        ret, depth_raw_frame, color_raw_frame = cam.get_raw_frame()
        if not ret:
            print("Unable to get a frame")
            continue

        color = np.asanyarray(color_raw_frame.get_data())
        depth = np.asanyarray(depth_raw_frame.get_data())

        # Overlay help/instructions
        overlay = color.copy()
        help_lines = [
            "Controls: [s] Save PLY   [q] Quit   (tip: click this window to focus)",
            "Mouse: Left-click also saves (fallback if key events are dropped)",
        ]
        y0 = 24
        for i, line in enumerate(help_lines):
            cv2.putText(overlay, line, (10, y0 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(overlay, line, (10, y0 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

        # Show recent “Saved …” toast for ~2 seconds
        if last_saved_text and (cv2.getTickCount() - last_saved_tick) / cv2.getTickFrequency() < 2.0:
            cv2.putText(overlay, last_saved_text, (10, color.shape[0]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(overlay, last_saved_text, (10, color.shape[0]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

        cv2.imshow(win, overlay)

        key = cv2.waitKey(1)
        if key in (ord('q'), ord('Q')):
            # Optional frame dumps as before
            cv2.imwrite("frame_color.png", color)
            plt.imsave("frame_depth.png", depth, cmap="gray")
            break
        elif key in (ord('s'), ord('S')):
            trigger_save = True

        # Handle a save trigger (either key or mouse)
        if trigger_save:
            trigger_save = False

            # Build point cloud from *current* frames
            pcd = createPointCloudO3D(color_raw_frame, depth_raw_frame)

            # Ask for path and save
            path = ask_save_path(default_name="point_cloud.ply")
            if path is None:
                last_saved_text = "Save cancelled"
            else:
                ok = o3d.io.write_point_cloud(path, pcd)
                last_saved_text = f"Saved: {os.path.basename(path)}" if ok else "Save failed"
            last_saved_tick = cv2.getTickCount()

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

