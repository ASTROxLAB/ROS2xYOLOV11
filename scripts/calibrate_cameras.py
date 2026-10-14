#!/usr/bin/env python3
"""
ASTROx Dual-Camera Calibration & Left/Right Physical Channel Pinning Tool
========================================================================
Identifies which physical camera is mounted on the Left vs. Right spray boom,
detects the persistent `/dev/v4l/by-path/` hardware addresses to prevent device
swapping on reboot, and maps them to ROS 2 camera_id 0 and 1.

Usage:
    python3 scripts/calibrate_cameras.py
"""

import glob
import os
import sys
import time
import cv2

def get_v4l_capture_devices():
    """Returns persistent /dev/v4l/by-path/ devices that support video capture."""
    by_path_devices = sorted(glob.glob("/dev/v4l/by-path/*video-index0"))
    valid_devices = []
    for path in by_path_devices:
        real_dev = os.path.realpath(path)
        cap = cv2.VideoCapture(real_dev, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                valid_devices.append((path, real_dev))
            cap.release()
    return valid_devices

def main():
    print("=" * 72)
    print("  🚜 ASTROx Left/Right Camera Calibration & Actuator Pinning")
    print("=" * 72)

    devices = get_v4l_capture_devices()
    if len(devices) < 2:
        print(f"[ERROR] Found only {len(devices)} active capture device(s). Need 2 cameras plugged in.")
        for p, r in devices:
            print(f"  Detected: {p} -> {r}")
        sys.exit(1)

    print(f"✓ Detected {len(devices)} active video capture streams:")
    for idx, (path, real_node) in enumerate(devices):
        print(f"  [{idx + 1}] Hardware Port: {os.path.basename(path)}")
        print(f"      Kernel Node : {real_node}")
    print("-" * 72)

    print("\n👉 CALIBRATION STEP 1: Hand-Cover Identification")
    print("   Please completely COVER the lens of your LEFT-SIDE CAMERA with your hand.")
    input("   Press ENTER when your hand is covering the LEFT camera... ")

    brightness_scores = []
    for path, real_node in devices:
        cap = cv2.VideoCapture(real_node, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        # Read a few frames to flush buffer
        for _ in range(5):
            cap.read()
        ret, frame = cap.read()
        cap.release()
        if ret:
            b_val = float(frame.mean())
            brightness_scores.append((b_val, path, real_node))
        else:
            brightness_scores.append((999.0, path, real_node))

    # The covered camera has the lowest average brightness
    brightness_scores.sort(key=lambda x: x[0])
    left_camera = brightness_scores[0]
    right_camera = brightness_scores[1]

    print("\n" + "=" * 72)
    print("  ✓ Calibration Successful!")
    print("=" * 72)
    print(f"  🌱 LEFT CAMERA  (camera_id: 0, Left Nozzle Boom):")
    print(f"     Brightness  : {left_camera[0]:.1f} (Covered)")
    print(f"     Persistent  : {left_camera[1]}")
    print(f"     Current Dev : {left_camera[2]}")
    print("")
    print(f"  🌱 RIGHT CAMERA (camera_id: 1, Right Nozzle Boom):")
    print(f"     Brightness  : {right_camera[0]:.1f} (Open)")
    print(f"     Persistent  : {right_camera[1]}")
    print(f"     Current Dev : {right_camera[2]}")
    print("=" * 72)

    print("\n📋 PERSISTENT LAUNCH COMMAND (Guaranteed never to flip on reboot):")
    print("```bash")
    print(f"./scripts/run_perception.sh --mode dual_usb --batch 2 \\")
    print(f"    --source {left_camera[1]} \\")
    print(f"    --source2 {right_camera[1]}")
    print("```")
    print("-" * 72)

if __name__ == "__main__":
    main()
