# astro_console

Offline Khmer/English tablet web console (`web_console`), served on port `8080` over the tractor Wi-Fi with zero external Python or internet dependencies.

```bash
cd ros2_ws && ./test.sh desk     # open http://localhost:8080
```

- **Setup persistence**: Row borders, orange trigger lines, nozzle distances, and solenoid channels save to `~/.config/astro_sprayer/<tractor>.json` (Factory reset backs up to `.bak`).
- **Auto 1 Hz telemetry & CSV download**: Automatically samples `/astro/telemetry` (Cam 1/2 & dual-camera FPS, inference ms) + Linux sysfs power (Jetson INA3221 / Intel RAPL Watts) and CPU/GPU °C to `~/sprayer_logs/telemetry/`, downloadable from **System -> Download CSV** (`GET /api/telemetry.csv`).
- **Frontend build**: Pre-compiled JS in `web/js/` is committed so target devices do not need Node.js. After editing `web/src/*.ts`, run `npm run build`.
- **Tests**: `colcon test --packages-select astro_console`
