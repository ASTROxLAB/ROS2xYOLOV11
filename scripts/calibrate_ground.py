#!/usr/bin/env python3
"""
ASTROx ground-plane calibration: image pixels -> ground millimetres, one homography per camera.

Put a printed checkerboard FLAT ON THE GROUND under the camera (camera at its working height and angle),
then run for each camera:

    python3 scripts/calibrate_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
    python3 scripts/calibrate_ground.py --image board_cam1.jpg --camera 1 --cols 9 --rows 6 --square-mm 40

--cols / --rows are INNER corners. The ground frame has its origin at the first detected corner (shown in the
saved image), x along the board's columns, y along its rows; --offset-mm shifts it (e.g. to the boom or tool
axis). Prints the YAML line for config/vision_node.yaml (camN_homography) and writes a check image + JSON.
The homography assumes flat ground; re-calibrate after changing camera height, tilt or resolution.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def grab_frame(source: str, width: int, height: int, frames: int):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source, cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    frame = None
    for _ in range(frames):          # let auto-exposure settle
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        raise SystemExit(f"No frame from source {source}")
    return frame


def main():
    ap = argparse.ArgumentParser(description="Image -> ground (mm) homography from a checkerboard on the ground")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="camera index / device / GStreamer pipeline")
    src.add_argument("--image", help="still image of the board taken by the camera")
    ap.add_argument("--camera", type=int, default=0, help="camera id (0 / 1) for the YAML key")
    ap.add_argument("--cols", type=int, required=True, help="inner corners along the board width")
    ap.add_argument("--rows", type=int, required=True, help="inner corners along the board height")
    ap.add_argument("--square-mm", type=float, required=True, help="checker square size in mm")
    ap.add_argument("--offset-mm", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                    help="ground coordinates of the first corner (shift the origin to the tool axis)")
    ap.add_argument("--width", type=int, default=1280, help="capture width (must equal the node's camera_width)")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--out", default="calibration", help="output folder")
    a = ap.parse_args()

    img = cv2.imread(a.image) if a.image else grab_frame(a.source, a.width, a.height, frames=20)
    if img is None:
        raise SystemExit("Could not read the image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (a.cols, a.rows), flags=cv2.CALIB_CB_EXHAUSTIVE)
    if not found:
        raise SystemExit(f"Checkerboard {a.cols}x{a.rows} (inner corners) not found — check lighting / counts")
    img_pts = corners.reshape(-1, 2).astype(np.float64)
    gx, gy = np.meshgrid(np.arange(a.cols), np.arange(a.rows))
    ground = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64) * a.square_mm + np.array(a.offset_mm)

    H, _ = cv2.findHomography(img_pts, ground, 0)
    proj = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - ground, axis=1)
    px_per_mm = np.linalg.norm(img_pts[1] - img_pts[0]) / a.square_mm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vis = img.copy()
    cv2.drawChessboardCorners(vis, (a.cols, a.rows), corners, found)
    p0 = tuple(int(v) for v in img_pts[0])
    cv2.circle(vis, p0, 12, (0, 0, 255), 3)
    cv2.putText(vis, f"origin ({a.offset_mm[0]:.0f}, {a.offset_mm[1]:.0f}) mm", (p0[0] + 15, p0[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(out / f"cam{a.camera}_ground_check.jpg"), vis)
    result = {"camera": a.camera, "image_size": [img.shape[1], img.shape[0]], "board": [a.cols, a.rows],
              "square_mm": a.square_mm, "offset_mm": list(a.offset_mm), "homography": H.ravel().tolist(),
              "reprojection_mm": {"mean": float(err.mean()), "max": float(err.max())},
              "pixels_per_mm_at_board": float(px_per_mm)}
    (out / f"cam{a.camera}_ground.json").write_text(json.dumps(result, indent=2))

    print(f"Reprojection error: mean {err.mean():.2f} mm, max {err.max():.2f} mm "
          f"({px_per_mm:.2f} px/mm ≈ {1 / px_per_mm:.2f} mm per pixel at the board)")
    print(f"Check image: {out / f'cam{a.camera}_ground_check.jpg'}")
    print("\nAdd to config/vision_node.yaml:")
    print(f"    cam{a.camera}_homography: [{', '.join(f'{v:.9g}' for v in H.ravel())}]")


if __name__ == "__main__":
    main()
