---
name: console-telemetry
description: >-
  Use this skill when modifying the astro_console web app (TypeScript UI, English/Khmer translations, HTTP/SSE routes in web_gateway.py) or extending the automatic 1 Hz FPS, power (Watts), and thermal (°C) CSV telemetry in hw_telemetry.py.
---

# Web Console & Automatic Hardware Telemetry Workflow

`astro_console` serves the offline tablet UI on port `8080` and automatically logs 1 Hz vision + hardware telemetry to CSV whenever the app runs.

## 1. Key Files (`ros2_ws/src/astro_console/`)

- `astro_console/web_gateway.py`: ROS 2 node (`OperatorUi`) + threaded HTTP/SSE server (`/`, `/api/state`, `/api/events`, `/api/cmd`, `/api/telemetry.csv`, `/frame.jpg`).
- `astro_console/host_sensors.py`: Pure-stdlib `HostSensorReader` (Jetson INA3221 `VDD_IN`, Intel/AMD RAPL package Watts, hwmon, thermal zones, NVIDIA `nvidia-smi`) + `host_info()` (board, power mode, GPU makers, NPU maker). Also copied into the ROS-free kit, so it must not import the package. Tests: `test/test_sensors.py`.
- `astro_console/hw_telemetry.py`: `TelemetryLogger` (the console's 1 Hz CSV writer & rolling summary). Tests: `test/test_telemetry.py`.
- `astro_console/bench_runner.py`: The shared benchmark runner: `BenchTest` protocol, `Plan`, `run_benchmark()` (idle -> load -> warm-up -> run, per-second CSV, result, `bench_summary.csv`), `print_comparison()`. Pure stdlib, sensors injected, also copied into the kit. Tests: `test/test_runner.py` (fake clock).
- `astro_console/hw_benchmark.py`: `./deploy.sh bench`: `VisionNodeTest` (launches or attaches to the vision node, reads `/astro/telemetry`) on `bench_runner`. Tests: `test/test_benchmark.py`.
- ROS-free benchmark (outside ros2_ws): `scripts/vision/bench_device.py` (CLI) + `device_setup.py` (installs missing packages into `~/.cache/astro_bench/venv` and restarts; CPU Watts sudo prompt) + `model_runner.py` (engine-agnostic `ModelTest`) + `openvino_run.py` / `tensorrt_run.py` (engines) + `your_program.py` (`--run`), using the two shared modules above. `scripts/system/pack_onefile.sh` packs all of it plus the models and videos into one `bench_device.pyz` (stdlib `zipapp`); the data unpacks into `~/.cache/astro_bench/data` on first use.
- `astro_console/settings_store.py`: Atomic JSON persistence for `~/.config/astro_sprayer/<tractor>.json`.
- `web/src/*.ts` -> compiled to `web/js/*.js`:
  - `types.ts` must match `snapshot()` and `command()` in `web_gateway.py`.
  - `text.ts` holds `en` and `km` dictionaries (`km` is typed as `Record<TextKey, string>` so missing translations fail at compile time; command toast replies `key` map to `t_<key>`).

## 2. Editing & Building Workflow

1. Edit Python in `astro_console/` and TypeScript in `web/src/` (+ HTML/CSS in `web/index.html`, `web/css/`).
2. Compile TypeScript into `web/js/` (committed so tractors never need Node.js):
   ```bash
   (cd ros2_ws/src/astro_console && npm run build)
   ```
3. Note on static file whitelist: `WEB_PATH` in `web_gateway.py` only serves `.html`, `.css`, and `.js` from `web/`. Any new API/download endpoint must be handled explicitly in `Handler.do_GET` or `Handler.do_POST`.

## 3. Testing & Clean Hygiene

1. Every `launch_test` (`test_webapp.py`, `test_settings.py`) **must** pass temporary paths for `telemetry_dir`, `record_dir`, and `settings_file`, and delete them in `TestShutdown.test_exit_codes`.
2. Run tests and clean bytecode caches:
   ```bash
   (cd ros2_ws && colcon test --packages-select astro_console && colcon test-result --verbose)
   find ros2_ws/src/astro_console -name "__pycache__" -type d -exec rm -rf {} +
   ```
