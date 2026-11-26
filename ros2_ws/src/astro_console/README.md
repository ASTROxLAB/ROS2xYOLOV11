# astro_console

Web app for the tablet or phone, served by the `web_console` node on port 8080. Works offline over the tractor
Wi-Fi, in Khmer and English.

```bash
ros2 launch astro_bringup bench_setup.launch.py     # then open http://localhost:8080
```

What is set on the Setup page is saved in `~/.config/astro_sprayer/<tractor>.json` (parameter `settings_file`) and
loaded at every start. Factory reset moves the file to `.bak`.

The page is written in TypeScript (`web/src`). The built JavaScript in `web/js` is committed, so the tractor needs no
Node.js. After changing `web/src`:

```bash
npm install
npm run build
```

Tests: `colcon test --packages-select astro_console`
