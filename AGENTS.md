# ASTROxPERCEPTION_ROS2 — Agent Rules

## Project Overview
Real-time dual-camera YOLO11-Seg-Root perception, precision nozzle timing, safety interlocks, and offline Khmer/English tablet console for the **e2WT smart sprayer**.

- **Target Lab & Tractor Hardware**: **Intel NUC** (`OpenVINO` `GPU`/`NPU`/`CPU`), **UDOO** (`OpenVINO` `CPU`/Intel `GPU` or `OpenCV_ONNX`), and **NVIDIA Jetson Orin NX** (`TensorRT` `CUDA`).
- **Inference Backends** (`ros2_ws/src/astro_commons/src/infer_engine.cpp`):
  - `OpenVINO` (`.xml` + `.bin` IR and `.onnx`, Intel `GPU` / `NPU` / `CPU` / `AUTO`, batch 1–2)
  - `TensorRT` (`.engine`, NVIDIA `CUDA` on Jetson Orin NX / Xavier & desktop GPU, batch 1–2, CUDA preprocess & GPU mask decode)
  - `OpenCV_ONNX` (`.onnx`, `cv::dnn` CPU fallback, batch 1)

## Strict Conventions

1. **Uniform `snake_case` Filename Stems & Role-Based Folders**
   - Keep filenames lowercase `snake_case` with uniform stem lengths within each module:
     - **12-char stems**: `ros2_ws/src/astro_commons/` (`infer_engine`, `yolo_decoder`, `byte_tracker`, ...), `export/` (`convert_onnx.py`, `build_engine.sh`, `build_ov_xml.sh`, `sync_exports.sh`, `bench_batch2.py`), `export/configs/` (`arch_cls4_p3.yaml`, `arch_bin2_p3.yaml`, `arch_old2_p3.yaml`, `arch_bin2_p2.yaml`, `arch_spd2_p2.yaml`), `export/models/` (`onnx_builder.py`, `yolo_builder.py`, `yolo_configs.py`, `yolo_modules.py`, `sync_version.txt`), and `scripts/{system,vision,calib}/` (`build_ros_ws.sh`, `setup_jetson.sh`, `pack_team_ws.sh`, `start_vision.sh`, `browser_view.py`, `find_cameras.py`, `calib_ground.py`).
     - **11-char stems**: `astro_sprayer`, `astro_vision`, and `astro_bringup` (`spray_logic`, `valve_board`, `valve_timer`, `sim_targets`, `vision_node`, `tractor_run`, `bench_setup`, `add_service`, `add_hotspot`).

2. **All-ROS-2-Distro Compatibility (`Humble` -> `Iron` -> `Jazzy` -> `Kilted` -> `Lyrical` / `Rolling`)**
   - In every `CMakeLists.txt`, branch on `if(DEFINED sprayer_msgs_TARGETS)`:
     - True -> link `${..._TARGETS}` and `rclcpp::rclcpp` (Iron, Jazzy, Kilted, Lyrical, Rolling).
     - False -> call `ament_target_dependencies(...)` (Foxy, Humble / JetPack 6).
   - Keep underscored keys (`script_dir`, `install_scripts`) in `setup.cfg`.

3. **Self-Contained `ros2_ws/` for Teammates**
   - Teammates receive **only `ros2_ws/`** (exported via `./scripts/system/pack_team_ws.sh`).
   - Nothing inside `ros2_ws/` (code, launch files, `deploy.sh`, or `ros2_ws/README.md`) may depend on or link to files outside `ros2_ws/`.
   - `astro_console` must use pure Python stdlib + `rclpy` (no extra pip packages) and commit compiled `web/js/*.js` (`cd ros2_ws/src/astro_console && npm run build`) so target tractors never need Node.js.
   - Every UI string in `ros2_ws/src/astro_console/web/src/text.ts` must exist in **both** `en` (English) and `km` (Khmer).

4. **Testing & Clean Workspace Hygiene**
   - Build & verify with: `cd ros2_ws && ./deploy.sh build && ./deploy.sh check` (and `./deploy.sh bridge` for CAN bridges).
   - Redirect all test logs (`record_dir`, `telemetry_dir`, `settings_file`) to temporary directories and delete them in `post_shutdown_test` — never leave test outputs in `~/sprayer_logs`, `/tmp`, or `__pycache__`.

5. **Documentation Style**
   - Short, scannable, high-signal ("short but gold"): compact tables + copy-paste commands, zero filler.
