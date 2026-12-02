"""Unit tests for the shared benchmark runner, driven by a fake test, fake sensors and a fake clock."""

import csv
import os
import signal

from astro_console import bench_runner
from astro_console.bench_runner import CSV_COLUMNS, Plan, run_benchmark, summarize
from astro_console.host_sensors import HostInfo


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeSensors:
    """5 W until t=103 (idle), then 15 W while the fake test runs."""

    def sample(self, now):
        return {"power_w": 5.0 if now <= 103.0 else 15.0, "power_source": "rapl", "cpu_temp_c": 50.0 + now - 100.0,
                "gpu_temp_c": None}

    def nvidia(self):
        return None, None


class FakeTest:
    def __init__(self, problem_in=None, finish_after_s=None):
        self.name, self.backend, self.device, self.batch2, self.views = "fake [CPU], 2 cameras", "fake", "CPU", True, 2
        self.problem_in = problem_in or {}
        self.finish_after_s = finish_after_s
        self.started = self.closed = False
        self.run_checks = 0

    def start(self):
        self.started = True

    def ready(self):
        return self.started

    def problem(self, phase):
        return self.problem_in.get(phase, "")

    def finished(self):
        self.run_checks += 1
        return self.finish_after_s is not None and self.run_checks >= self.finish_after_s

    def numbers(self, now):
        return {"pipeline_fps": 30.0, "infer_ms": 10.0, "total_ms": 12.0, "detections": 3.0}

    def counts_nvidia_card(self):
        return False

    def failure_details(self):
        return ["see the log"]

    def close(self):
        self.closed = True


HOST = HostInfo(board="Test Board", power_mode="balanced", jetson=False, nvidia_card=False, rapl_locked=False)


def _run(tmp_path, test):
    clock = FakeClock()
    plan = Plan(str(tmp_path / "bench.csv"), seconds=4, what="a fake test", start_text="fake start",
                input_label="videos", idle_s=3, warmup_s=2)
    return run_benchmark(test, plan, HOST, FakeSensors(), clock=clock, sleep=clock.sleep), plan


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_phases_rows_and_summary(tmp_path, capsys):
    test = FakeTest()
    result, plan = _run(tmp_path, test)

    assert result.code == 0 and test.closed
    assert (result.name, result.views, result.summary["fps_avg"]) == ("fake [CPU], 2 cameras", 2, 30.0)
    rows = _read_csv(plan.csv_path)
    assert list(rows[0]) == list(CSV_COLUMNS)
    assert [r["phase"] for r in rows] == ["idle"] * 3 + ["load"] + ["warmup"] * 2 + ["run"] * 4
    assert rows[0]["pipeline_fps"] == ""  # nothing runs while idle
    assert rows[-1]["pipeline_fps"] == "30.00"

    (summary,) = _read_csv(tmp_path / "bench_summary.csv")
    assert (summary["board"], summary["input"], summary["batch2"], summary["seconds"]) == ("Test Board", "videos", "1", "4")
    assert (summary["fps_avg"], summary["idle_w"], summary["avg_w"], summary["fps_per_w"]) == ("30.00", "5.00", "15.00", "2.00")
    out = capsys.readouterr().out
    assert "Result over 4 s: fake [CPU], 2 cameras" in out
    assert "30.0 avg per camera (60.0 pictures/s)" in out


def test_failure_while_loading_prints_why(tmp_path, capsys):
    test = FakeTest(problem_in={"load": "the model could not load\nmore detail"})
    result, _ = _run(tmp_path, test)

    assert result.code == 1 and test.closed
    assert (result.summary, result.error) == (None, "the model could not load")
    out = capsys.readouterr().out
    assert "Benchmark failed: the model could not load\n  more detail\n  see the log" in out
    assert not (tmp_path / "bench_summary.csv").exists()


def test_program_that_ends_by_itself_is_still_summarized(tmp_path, capsys):
    result, _ = _run(tmp_path, FakeTest(finish_after_s=2))

    assert result.code == 0
    (summary,) = _read_csv(tmp_path / "bench_summary.csv")
    assert summary["seconds"] == "2"
    assert "finished by itself" in capsys.readouterr().out


def test_second_ctrl_c_during_clean_up_is_ignored(tmp_path, capsys):
    class CtrlCTwice(FakeTest):
        def close(self):
            os.kill(os.getpid(), signal.SIGINT)  # like ros2 run passing our Ctrl+C on while we stop the node
            self.closed = True

    clock = FakeClock()

    def sleep(seconds):
        clock.sleep(seconds)
        if clock.now >= 108.0:
            os.kill(os.getpid(), signal.SIGINT)  # the user's Ctrl+C, during the measurement

    test = CtrlCTwice()
    plan = Plan(str(tmp_path / "bench.csv"), seconds=30, what="a fake test", start_text="", input_label="videos",
                idle_s=3, warmup_s=2)
    handler_before = signal.getsignal(signal.SIGINT)
    result = run_benchmark(test, plan, HOST, FakeSensors(), clock=clock, sleep=sleep)

    assert result.code == 0 and test.closed
    out = capsys.readouterr().out
    assert "Stopped early." in out and "Result over 1 s" in out
    assert signal.getsignal(signal.SIGINT) is handler_before  # put back afterwards


def test_summary_counts_only_measured_seconds():
    def row(phase, fps=None, w=None, nv=None, cpu=None, gpu=None):
        return {"phase": phase, "pipeline_fps": fps, "infer_ms": 8.0 if fps else None,
                "total_ms": 12.0 if fps else None, "detections": None, "power_w": w, "nvidia_w": nv,
                "cpu_temp_c": cpu, "gpu_temp_c": gpu, "nvidia_temp_c": None}

    rows = [row("idle", w=21.0), row("idle", w=15.0), row("idle", w=5.0, cpu=40.0), row("idle", w=7.0, cpu=41.0),
            row("load", w=30.0, cpu=70.0), row("warmup", fps=10.0, w=20.0, cpu=60.0),
            row("run", fps=30.0, w=14.0, nv=6.0, cpu=55.0, gpu=50.0),
            row("run", fps=28.0, w=16.0, nv=4.0, cpu=65.0, gpu=52.0)]
    s = summarize(rows)
    assert s["seconds"] == 2
    assert (s["fps_avg"], s["fps_min"], s["infer_ms_avg"], s["total_ms_avg"]) == (29.0, 28.0, 8.0, 12.0)
    assert s["idle_w"] == 6.0  # the script's own start-up seconds are left out
    assert (s["avg_w"], s["max_w"]) == (20.0, 20.0)  # CPU package + NVIDIA card
    assert s["fps_per_w"] == 1.45
    assert (s["cpu_temp_avg_c"], s["cpu_temp_max_c"]) == (60.0, 65.0)  # the 70 °C while loading is left out
    assert s["gpu_temp_max_c"] == 52.0


def test_comparison_table(capsys):
    measured = bench_runner.RunResult(0, "TensorRT [RTX], 2 cameras", 2, {
        "fps_avg": 80.0, "infer_ms_avg": 10.7, "avg_w": 118.0, "fps_per_w": 0.68, "cpu_temp_max_c": 91.5,
        "gpu_temp_max_c": 73.0})
    failed = bench_runner.RunResult(1, "OpenVINO [GPU]", 2, None, "cannot compile")
    bench_runner.print_comparison([measured, failed], [("AMD NPU", "needs AMD Ryzen AI Software")])

    title, header, *lines = capsys.readouterr().out.strip().splitlines()
    assert title == "Comparison"
    assert header.split() == ["Device", "FPS/cam", "Pictures/s", "Infer", "ms", "Avg", "W", "FPS/W", "Max", "°C"]
    assert lines[0].split()[-6:] == ["80.0", "160.0", "10.7", "118.0", "0.68", "91.5"]
    assert lines[1].endswith("failed: cannot compile")
    assert lines[2].endswith("skipped: needs AMD Ryzen AI Software")


def test_describe():
    assert bench_runner.describe("OpenVINO", "GPU", 2, True) == "OpenVINO [GPU], 2 cameras, batch-2"
    assert bench_runner.describe("TensorRT", "CUDA", 1, False) == "TensorRT [CUDA], 1 camera"


def test_nvidia_watts_when_cpu_watts_locked_and_ignored_for_cpu_only():
    def row(phase, w=None, src="", nv=None, nv_c=None):
        return {"phase": phase, "pipeline_fps": 40.0, "infer_ms": None, "total_ms": None, "detections": None,
                "power_w": w, "power_source": src, "nvidia_w": nv, "cpu_temp_c": 60.0, "gpu_temp_c": None,
                "nvidia_temp_c": nv_c}

    # GPU process on a PC where CPU RAPL is locked (power_w is None): nvidia_w alone still gives Watts
    gpu_rows = [row("idle"), row("idle"), row("idle", src="rapl_no_perm", nv=10.0, nv_c=42.0),
                row("run", src="rapl_no_perm", nv=45.0, nv_c=68.0)]
    s_gpu = summarize(gpu_rows)
    assert (s_gpu["idle_w"], s_gpu["avg_w"], s_gpu["max_w"], s_gpu["gpu_temp_max_c"]) == (10.0, 45.0, 45.0, 68.0)
    assert bench_runner._power_source(gpu_rows) == "nvidia"

    # CPU-only process on a PC that also has an NVIDIA card: idle nvidia_w is not added to CPU-only run
    cpu_rows = [row("idle"), row("idle"), row("idle", w=8.0, src="rapl", nv=12.0, nv_c=40.0),
                row("run", w=25.0, src="rapl", nv=None, nv_c=None)]
    s_cpu = summarize(cpu_rows)
    assert (s_cpu["idle_w"], s_cpu["avg_w"], s_cpu["gpu_temp_max_c"]) == (8.0, 25.0, None)
    assert bench_runner._power_source(cpu_rows) == "rapl"
