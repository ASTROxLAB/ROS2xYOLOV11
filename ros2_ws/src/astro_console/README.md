# astro_console

Offline Khmer/English tablet web console (`web_console`), served on port `8080` over the tractor Wi-Fi with zero external Python or internet dependencies.

```bash
cd ros2_ws && ./deploy.sh desk     # open http://localhost:8080
```

- **Setup persistence**: Row borders, orange trigger lines, nozzle distances, and solenoid channels save to `~/.config/astro_sprayer/<tractor>.json` (Factory reset backs up to `.bak`).
- **Auto 1 Hz telemetry & CSV download**: Automatically samples `/astro/telemetry` (Cam 1/2 & dual-camera FPS, inference ms) + Linux sysfs power (Jetson INA3221 / Intel RAPL Watts) and CPU/GPU °C to `~/sprayer_logs/telemetry/`, downloadable from **System -> Download CSV** (`GET /api/telemetry.csv`).
- **Benchmark without the console**: `ros2 run astro_console hw_benchmark` (or `./deploy.sh bench`) runs only the vision node and saves FPS, Watts and °C to `~/sprayer_logs/bench/`.
- **Fits every screen**: phone, tablet or laptop, portrait or landscape. **Run** is always one screen (pictures shrink to the space left; scrolls only on phones under ~660 px tall, Start / Stop stays pinned). Layout rules are `@container app` queries on the body, so they follow the real screen box.
- **Rotate** (portrait only): for a phone whose browser stays upright (Wi-Fi sign-in window, rotation lock). Android Chrome: full screen + real landscape. Elsewhere: the page is drawn turned, same landscape layout; remembered on the phone.
- **Frontend build**: Pre-compiled JS in `web/js/` is committed so target devices do not need Node.js. After editing `web/src/*.ts`, run `npm run build`.
- **Tests**: `colcon test --packages-select astro_console`
