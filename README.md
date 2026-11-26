# ASTROxPERCEPTION_ROS2

ROS 2 code for the e2WT smart sprayer. Two cameras look at the crop rows, our YOLO11 segmentation model finds the
weeds (or crops) and their stems, and the sprayer opens the nozzles of that row when the stem reaches them. A web app
on a tablet controls it, in Khmer and English.

It runs on an Intel Core Ultra mini PC (OpenVINO) or an NVIDIA Jetson (TensorRT), with ROS 2 Humble or newer.

## Packages

| Package | What it does |
| --- | --- |
| `astro_vision` | camera node: detection, tracking, the trigger line (orange line) |
| `astro_commons` | C++ code inside astro_vision: inference, decoding, tracking |
| `sprayer_msgs` | messages between the app, vision, spray control and the valve board |
| `astro_sprayer` | spray control: nozzle choice, valve timing, safety, recording |
| `astro_console` | the tablet web app |
| `astro_bringup` | launch files, tractor settings (`config/intel`, `config/rua`), boot service |

## Build and test

```bash
cd ros2_ws
./test.sh build
./test.sh check     # automated tests, about a minute
```

## Try it

```bash
cd ros2_ws
./test.sh desk      # app and spray control with fake weeds and fake valves
./test.sh video     # everything on the two field videos in videos/
./test.sh cameras   # everything on the two cameras in the tractor settings
```

Then open http://localhost:8080, or http://<mini-pc-ip>:8080 on a tablet on the same Wi-Fi, and hold the green
button for 1 second to start spraying. [ros2_ws/README.md](ros2_ws/README.md) has all the test steps, also with the
real valve board.

On the tractor:

```bash
ros2 launch astro_bringup tractor_run.launch.py tractor:=rua bridge_launch:=/path/to/can_bridge.launch.py
ros2 run astro_bringup add_service.sh --tractor rua     # start at boot
```

## Rows and the orange line

Each camera picture is split into 3 rows and the 2 nozzles of a row spray together. On the tablet, open Setup:

- drag the white circles so each row covers one crop row
- drag the orange circle to move the orange line, where a weed triggers the spray
- if you moved the orange line, measure the distance on the ground from it to the nozzles and type it in
- press Save

The settings are saved in `~/.config/astro_sprayer/<tractor>.json` and used at every start. Factory reset goes back
to the tractor settings in `astro_bringup/config/<tractor>/` and keeps the old file as `.bak`.

## Topics

| Topic | Type | |
| --- | --- | --- |
| `/sprayer/targets` | `sprayer_msgs/SprayTargetArray` | vision -> spray control |
| `/sprayer/config/nozzle_zones` | `sprayer_msgs/NozzleZoneArray` | app -> spray control |
| `/sprayer/config/solenoid_map` | `sprayer_msgs/SolenoidMap` | app -> spray control |
| `/sprayer/config/trigger_lines` | `sprayer_msgs/TriggerLineArray` | app -> vision and spray control |
| `/sprayer/hw/valve_cmd`, `/sprayer/hw/boom_cmd` | `sprayer_msgs` | spray control -> CAN bridge |
| `/sprayer/hw/status` | `sprayer_msgs/HardwareStatus` | CAN bridge -> spray control |
| `/astro/detections` | `astro_vision/PlantDetectionArray` | all tracked plants |
| `/astro/camera_view/compressed` | `sensor_msgs/CompressedImage` | camera pictures for the app |

The CAN bridge (USB-CAN to the valve board) is not in this repo. Its topics are in
[ros2_ws/README.md](ros2_ws/README.md#can-bridge-topics).

## Vision only

`scripts/run_perception.sh` starts only the vision node, for example to record field videos:

```bash
./scripts/run_perception.sh --mode single --source 0 --model "$PWD/weights/ASTROx.fp16.engine"
./scripts/run_perception.sh --record "$PWD/runs/day1" --model "$PWD/weights/ASTROx_b2.fp16.engine"
python3 scripts/view_web.py      # the picture in a browser
```

All vision parameters are in `ros2_ws/src/astro_vision/config/vision_node.yaml`.

## Models

- Intel mini PC: OpenVINO models in `ros2_ws/weights/` (`ASTROx_b2.fp16.xml` for two cameras), made with
  `export/export_openvino.sh`.
- Jetson: build the TensorRT engine on the Jetson itself, see [JETSON_DEPLOY.md](JETSON_DEPLOY.md).
- New ONNX files: `export/export_onnx.py`, kept in sync with NVIDIAxLAB by `export/sync_export.sh`.

## Calibration scripts

- `scripts/calibrate_cameras.py` finds which USB camera is left and which is right.
- `scripts/calibrate_ground.py` turns stem positions from pixels into millimetres with a checkerboard on the ground.
