# astro_console

Browser-based operator console served directly from the on-board computer (`web_console` node, port 8080 by default). Works offline over tractor Wi-Fi in English and Khmer.

## Quick Start

```bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch astro_bringup bench_setup.launch.py
```

Open `http://localhost:8080/` locally or `http://<host-ip>:8080/` from a tablet or phone.

## Rebuilding Frontend Assets (Development Only)

Compiled JavaScript (`web/js/*.js`) is already included, so Node.js is not required on the target computer. If you edit `web/src/*.ts`:

```bash
cd src/astro_console
npm install
npm run build
```

## Tests

```bash
colcon test --packages-select astro_console --event-handlers console_direct+
```
