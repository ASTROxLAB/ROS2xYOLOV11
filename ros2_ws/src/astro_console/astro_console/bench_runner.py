"""Runs one benchmark: idle power, start, warm-up, then one row per second until the time is up, then the result.

The thing being measured is a BenchTest (the ROS 2 vision node, an OpenVINO model, your own program).
Pure standard library and nothing imported from the ROS package, so a copied benchmark kit can use it too.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
import signal
import socket
import time
from typing import Callable, Protocol

NUMBER_KEYS = ("pipeline_fps", "cam0_fps", "cam1_fps", "infer_ms", "total_ms", "detections")
CSV_COLUMNS = ("timestamp", "elapsed_s", "phase", *NUMBER_KEYS,
               "power_w", "power_source", "cpu_temp_c", "gpu_temp_c", "nvidia_w", "nvidia_temp_c")
SUMMARY_COLUMNS = (
    "date", "host", "board", "power_mode", "backend", "device", "batch2", "input", "seconds",
    "fps_avg", "fps_min", "infer_ms_avg", "total_ms_avg", "detections_avg", "idle_w", "avg_w", "max_w", "fps_per_w",
    "cpu_temp_avg_c", "cpu_temp_max_c", "gpu_temp_max_c", "power_source", "csv",
)
STARTUP_IDLE_ROWS = 2  # the first idle seconds are this script starting up, not the idle computer
PROGRESS_EVERY_S = 10
STILL_LOADING_EVERY_S = 30


class SetupError(Exception):
    """A problem found before the benchmark starts; the message says how to fix it."""


def describe(backend: str, device: str, views: int | None, batch2: bool | None) -> str:
    """The name both benchmarks show, e.g. "OpenVINO [GPU], 2 cameras, batch-2"."""
    cameras = f", {views} camera{'' if views == 1 else 's'}" if views else ""
    return f"{backend} [{device}]{cameras}" + (", batch-2" if batch2 else "")


class BenchTest(Protocol):
    """What run_benchmark() needs from the thing it measures."""

    name: str               # shown when it runs, e.g. "OpenVINO [GPU], 2 cameras, batch-2"
    backend: str            # summary CSV columns
    device: str
    batch2: bool | None
    views: int | None       # cameras per step; None when unknown (your own program)

    def start(self) -> None: ...                 # launch it, load it or run it
    def ready(self) -> bool: ...                 # True once it gives numbers
    def problem(self, phase: str) -> str: ...    # "" while all is well, else why it failed
    def finished(self) -> bool: ...              # True when it ended by itself while being measured
    def numbers(self, now: float) -> dict: ...   # this second's values for NUMBER_KEYS (missing = unknown)
    def counts_nvidia_card(self) -> bool: ...    # its work runs on a PC NVIDIA card, so add nvidia-smi Watts
    def failure_details(self) -> list[str]: ...  # lines that explain a failure (log lines, hints)
    def close(self) -> None: ...                 # stop everything it started


@dataclass
class Plan:
    csv_path: str        # this run's per-second CSV; bench_summary.csv goes next to it
    seconds: int         # measured time after the warm-up
    what: str            # one header line about the test
    start_text: str      # e.g. "model loading"; "" when nothing has to start
    input_label: str     # summary "input" column, e.g. "videos"
    idle_s: int = 10
    warmup_s: int = 10


@dataclass
class RunResult:
    code: int                  # exit code: 0 measured, 1 failed or nothing measured
    name: str                  # the test's name, e.g. "OpenVINO [CPU], 2 cameras, batch-2"
    views: int | None
    summary: dict | None       # summarize() of the measured seconds; None when it failed
    error: str = ""
    interrupted: bool = False  # stopped with Ctrl+C


def new_csv_path(out_dir: str) -> str:
    folder = os.path.expanduser(out_dir)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"bench_{socket.gethostname()}_{time.strftime('%Y%m%d_%H%M%S')}.csv")


def run_benchmark(test: BenchTest, plan: Plan, host, sensors, clock: Callable[[], float] = time.monotonic,
                  sleep: Callable[[float], None] = time.sleep) -> RunResult:
    """Measure `test` as planned, print the result and add it to bench_summary.csv.

    host: host_sensors.HostInfo; sensors: host_sensors.HostSensorReader (or fakes with the same fields).
    """
    return _Run(test, plan, host, sensors, clock, sleep).run()


class _Run:
    def __init__(self, test, plan, host, sensors, clock, sleep):
        self.test, self.plan, self.host, self.sensors = test, plan, host, sensors
        self.clock, self.sleep = clock, sleep
        self.rows: list[dict] = []
        self.phase = "idle"
        self.error = ""
        self.interrupted = False
        self.started = self.phase_started = 0.0

    def run(self) -> RunResult:
        _print_header(self.plan, self.host)
        previous = {sig: signal.signal(sig, _interrupt_once) for sig in (signal.SIGINT, signal.SIGTERM)}
        self.sensors.sample(self.clock())  # first RAPL reading, so the first row already has Watts
        try:
            self._measure()
        except KeyboardInterrupt:
            self.interrupted = True
            print("\nStopped early.")
        finally:
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)  # the clean-up must finish, or the vision node keeps running
            self.test.close()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return self._report()

    def _measure(self) -> None:
        self.started = self.phase_started = self.clock()
        next_tick = self.started + 1.0
        with open(self.plan.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, CSV_COLUMNS)
            writer.writeheader()
            while True:
                self.sleep(max(0.0, next_tick - self.clock()))
                now = self.clock()
                next_tick += 1.0
                row = self._sample(now)
                self.rows.append(row)
                writer.writerow(_csv_row(row, now - self.started))
                f.flush()
                if self._advance(now, row):
                    return

    def _sample(self, now: float) -> dict:
        row = {"phase": self.phase, **dict.fromkeys(NUMBER_KEYS)}
        if self.phase != "idle":
            row.update(self.test.numbers(now))
        row.update(self.sensors.sample(now))
        row["nvidia_w"] = row["nvidia_temp_c"] = None
        if self.host.nvidia_card and (self.phase == "idle" or self.test.counts_nvidia_card()):
            row["nvidia_w"], row["nvidia_temp_c"] = self.sensors.nvidia()
        return row

    def _advance(self, now: float, row: dict) -> bool:
        """Move to the next phase when it is time. True when the measurement is over."""
        waited = now - self.phase_started
        if self.phase == "idle":
            if waited >= self.plan.idle_s:
                self._start(now)
            return False
        self.error = self.test.problem(self.phase)
        if self.error:
            return True
        if self.phase == "run" and self.test.finished():
            print(f"{self.test.name} finished by itself.")
            return True
        if self.phase == "load":
            self._wait_until_ready(now, round(waited))
        elif self.phase == "warmup" and waited >= self.plan.warmup_s:
            self._enter("run", now)
        elif self.phase == "run":
            return self._show_progress(round(waited), row)
        return False

    def _start(self, now: float) -> None:
        if self.plan.start_text:
            print(f"{self.plan.start_text.capitalize()}...")
        self.test.start()
        self._enter("load", now)

    def _wait_until_ready(self, now: float, waited_s: int) -> None:
        if self.test.ready():
            warmup = f", {self.plan.warmup_s} s warm-up" if self.plan.warmup_s else ""
            print(f"Running {self.test.name}{warmup}")
            self._enter("warmup" if self.plan.warmup_s else "run", now)
        elif waited_s and waited_s % STILL_LOADING_EVERY_S == 0:
            print(f"  still preparing ({waited_s} s)...")

    def _show_progress(self, done_s: int, row: dict) -> bool:
        if done_s % PROGRESS_EVERY_S == 0 or done_s >= self.plan.seconds:
            print(_progress_line(done_s, self.plan.seconds, row))
        return done_s >= self.plan.seconds

    def _enter(self, phase: str, now: float) -> None:
        self.phase, self.phase_started = phase, now

    def _report(self) -> RunResult:
        if self.error:
            first, *rest = self.error.splitlines()
            print(f"Benchmark failed: {first}")
            for line in rest + self.test.failure_details():
                print("  " + line)
            return RunResult(1, self.test.name, self.test.views, None, first, self.interrupted)
        summary = summarize(self.rows)
        if not summary["seconds"]:
            print("Nothing was measured.")
            return RunResult(1, self.test.name, self.test.views, None, "nothing was measured", self.interrupted)
        source = _power_source(self.rows)
        _print_result(summary, self.test, source)
        summary_path = _append_summary(summary, self.test, self.plan, self.host, source)
        print(f"Saved {self.plan.csv_path}\n  and {summary_path}")
        return RunResult(0, self.test.name, self.test.views, summary, interrupted=self.interrupted)


def summarize(rows: list[dict]) -> dict:
    """Averages of the measured ("run") seconds, and the idle Watts before the test started."""
    run = [r for r in rows if r["phase"] == "run"]
    idle = [r for r in rows if r["phase"] == "idle"][STARTUP_IDLE_ROWS:]

    def values(key: str) -> list[float]:
        return [r[key] for r in run if r.get(key) is not None]

    use_nvidia = any(r.get("nvidia_w") is not None for r in run)
    fps, load_w = values("pipeline_fps"), _total_watts(run, include_nvidia=use_nvidia)
    summary = {
        "seconds": len(run),
        "fps_avg": _average(fps),
        "fps_min": round(min(fps), 2) if fps else None,
        "infer_ms_avg": _average(values("infer_ms")),
        "total_ms_avg": _average(values("total_ms")),
        "detections_avg": _average(values("detections")),
        "idle_w": _average(_total_watts(idle, include_nvidia=use_nvidia)),
        "avg_w": _average(load_w),
        "max_w": round(max(load_w), 2) if load_w else None,
        "cpu_temp_avg_c": _average(values("cpu_temp_c")),
        "cpu_temp_max_c": max(values("cpu_temp_c"), default=None),
        "gpu_temp_max_c": max(values("gpu_temp_c") + (values("nvidia_temp_c") if use_nvidia else []), default=None),
    }
    fps_avg, avg_w = summary["fps_avg"], summary["avg_w"]
    summary["fps_per_w"] = round(fps_avg / avg_w, 2) if fps_avg and avg_w else None
    return summary


def _average(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def _row_watts(row: dict, include_nvidia: bool = True) -> float | None:
    nv = row.get("nvidia_w") if include_nvidia else None
    parts = [w for w in (row.get("power_w"), nv) if w is not None]
    return round(sum(parts), 2) if parts else None


def _total_watts(rows: list[dict], include_nvidia: bool = True) -> list[float]:
    # board or CPU package Watts, plus the NVIDIA card when counted (or NVIDIA alone if CPU Watts are locked)
    return [w for r in rows if (w := _row_watts(r, include_nvidia)) is not None]


def _power_source(rows: list[dict]) -> str:
    run = [r for r in rows if r["phase"] == "run"]
    host_src = next((r["power_source"] for r in reversed(run)
                     if r.get("power_w") is not None and r.get("power_source")), "")
    nvidia = any(r.get("nvidia_w") is not None for r in run)
    if host_src and nvidia:
        return f"{host_src}+nvidia"
    if nvidia:
        return "nvidia"
    return host_src or (run[-1].get("power_source") if run else "") or "none"


def _fmt(value) -> str:
    if value is None:
        return ""
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _num(value: float | None, unit: str = "", digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


def _csv_row(row: dict, elapsed_s: float) -> dict:
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(elapsed_s),
            **{key: _fmt(value) for key, value in row.items()}}


def _interrupt_once(*_):
    # the first Ctrl+C (or SIGTERM) stops the measurement; later ones, e.g. the copy ros2 run passes on, are ignored
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def _print_header(plan: Plan, host) -> None:
    print(f"Benchmark on {host.board}" + (f", power mode {host.power_mode}" if host.power_mode else ""))
    print(f"  {plan.what}")
    steps = [f"{plan.idle_s} s idle"] if plan.idle_s else []
    steps += [plan.start_text] if plan.start_text else []
    steps += [f"{plan.warmup_s} s warm-up"] if plan.warmup_s else []
    steps.append(f"{plan.seconds} s measured")
    print(f"  {', '.join(steps)}. Ctrl+C stops early.")
    if host.rapl_locked:
        print("  note: CPU Watts need, once per boot: sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj")


def _progress_line(done_s: int, total_s: int, row: dict) -> str:
    watts = _row_watts(row)
    gpu_c = max((t for t in (row["gpu_temp_c"], row["nvidia_temp_c"]) if t is not None), default=None)
    infer = f" | infer {_num(row['infer_ms'], ' ms')}" if row["infer_ms"] is not None else ""
    return (f"[{done_s:4d}/{total_s} s] {_num(row['pipeline_fps'], ' FPS')}{infer} | {_num(watts, ' W')} | "
            f"CPU {_num(row['cpu_temp_c'], ' °C')} | GPU {_num(gpu_c, ' °C')}")


def _print_result(summary: dict, test: BenchTest, source: str) -> None:
    views = test.views or 1
    fps_avg = summary["fps_avg"]
    print(f"\nResult over {summary['seconds']} s: {test.name}")
    if fps_avg is None:
        print("  FPS           - (no FPS numbers seen)")
    elif views > 1:
        print(f"  FPS           {_num(fps_avg)} avg per camera ({_num(fps_avg * views)} pictures/s), "
              f"{_num(summary['fps_min'])} min")
    else:
        print(f"  FPS           {_num(fps_avg)} avg, {_num(summary['fps_min'])} min")
    if summary["total_ms_avg"] is not None:
        infer_ms = summary["infer_ms_avg"]
        per_picture = f" ({_num(infer_ms / views, ' ms')} per picture)" if views > 1 and infer_ms else ""
        print(f"  Step time     {_num(summary['total_ms_avg'], ' ms')}, inference {_num(infer_ms, ' ms')}{per_picture}")
    print(f"  Power         {_num(summary['idle_w'], ' W')} idle, {_num(summary['avg_w'], ' W')} avg, "
          f"{_num(summary['max_w'], ' W')} max ({source})")
    print(f"  FPS per watt  {_num(summary['fps_per_w'], digits=2)}")
    print(f"  Temperature   CPU {_num(summary['cpu_temp_avg_c'], ' °C')} avg, "
          f"{_num(summary['cpu_temp_max_c'], ' °C')} max, GPU {_num(summary['gpu_temp_max_c'], ' °C')} max")
    if summary["detections_avg"] is not None:
        print(f"  Detections    {_num(summary['detections_avg'])} per step (0 means the model is not working)")


def _append_summary(summary: dict, test: BenchTest, plan: Plan, host, source: str) -> str:
    path = os.path.join(os.path.dirname(plan.csv_path), "bench_summary.csv")
    new_file = not os.path.isfile(path)
    record = {"date": time.strftime("%Y-%m-%d %H:%M"), "host": socket.gethostname(), "board": host.board,
              "power_mode": host.power_mode, "backend": test.backend, "device": test.device,
              "batch2": "" if test.batch2 is None else int(test.batch2), "input": plan.input_label,
              **summary, "power_source": source, "csv": os.path.basename(plan.csv_path)}
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, SUMMARY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: _fmt(value) for key, value in record.items()})
    return path


def print_comparison(results: list[RunResult], skipped: list[tuple[str, str]]) -> None:
    """One line per device after a run over several devices; skipped = [(device, why)]."""
    lines = [(r.name, _comparison_cells(r)) for r in results] + [(name, f"skipped: {why}") for name, why in skipped]
    width = max(len(name) for name, _ in lines)
    print("\nComparison")
    print(f"  {'Device':<{width}}  {'FPS/cam':>7}  {'Pictures/s':>10}  {'Infer ms':>8}  {'Avg W':>6}  {'FPS/W':>5}  "
          f"{'Max °C':>6}")
    for name, cells in lines:
        print(f"  {name:<{width}}  {cells}")


def _comparison_cells(result: RunResult) -> str:
    if result.summary is None:
        return f"failed: {result.error}"
    s = result.summary
    pictures = s["fps_avg"] * (result.views or 1) if s["fps_avg"] is not None else None
    hottest_c = max((t for t in (s["cpu_temp_max_c"], s["gpu_temp_max_c"]) if t is not None), default=None)
    return (f"{_num(s['fps_avg']):>7}  {_num(pictures):>10}  {_num(s['infer_ms_avg']):>8}  {_num(s['avg_w']):>6}  "
            f"{_num(s['fps_per_w'], digits=2):>5}  {_num(hottest_c):>6}")
