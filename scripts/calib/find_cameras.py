#!/usr/bin/env python3
"""Find which USB camera is left and which is right, by covering one with your hand.

Prints the /dev/v4l/by-path/ names, which stay the same after a reboot.
"""

import glob
import os
import sys
import time
import cv2

def get_v4l_capture_devices():
    """by-path devices that can capture video."""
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
    print("Find the left and right camera")

    devices = get_v4l_capture_devices()
    if len(devices) < 2:
        print(f"[ERROR] Found only {len(devices)} active capture device(s). Need 2 cameras plugged in.")
        for p, r in devices:
            print(f"  Detected: {p} -> {r}")
        sys.exit(1)

    print(f"{len(devices)} cameras:")
    for idx, (path, real_node) in enumerate(devices):
        print(f"  [{idx + 1}] {os.path.basename(path)} ({real_node})")

    print("\nCover the LEFT camera with your hand.")
    input("Press Enter while it is covered... ")

    brightness_scores = []
    for path, real_node in devices:
        cap = cv2.VideoCapture(real_node, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        # skip a few old frames
        for _ in range(5):
            cap.read()
        ret, frame = cap.read()
        cap.release()
        if ret:
            b_val = float(frame.mean())
            brightness_scores.append((b_val, path, real_node))
        else:
            brightness_scores.append((999.0, path, real_node))

    # the covered camera is the darkest
    brightness_scores.sort(key=lambda x: x[0])
    left_camera = brightness_scores[0]
    right_camera = brightness_scores[1]

    print(f"\nleft  (camera 0): {left_camera[1]}  brightness {left_camera[0]:.1f}, now {left_camera[2]}")
    print(f"right (camera 1): {right_camera[1]}  brightness {right_camera[0]:.1f}, now {right_camera[2]}")
    print("\nThese paths do not change after a reboot. Put them in vision_node.yaml (source, source2) or run:")
    print(f"./scripts/vision/start_vision.sh --mode dual --batch 2 --source {left_camera[1]} --source2 {right_camera[1]}")

if __name__ == "__main__":
    main()
