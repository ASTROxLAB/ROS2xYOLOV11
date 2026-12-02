"""Your own program as a BenchTest: runs the command and takes its FPS from what it prints."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time

FPS_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*fps|fps\s*[:=]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
FPS_FRESH_S = 3.0
TAIL_LINES = 15


def last_fps(line: str) -> float | None:
    """The last number next to "fps" in a line, as in "FPS: 80.2", "80.2 fps" or "fps=80"."""
    match = None
    for match in FPS_PATTERN.finditer(line):
        pass
    return float(match.group(1) or match.group(2)) if match else None


class ProgramTest:
    def __init__(self, command: str, log_path: str) -> None:
        self.command, self.log_path = command, log_path
        self.name = f"your program ({command})"
        self.backend, self.device = "program", command
        self.batch2: bool | None = None
        self.views: int | None = None
        self._process: subprocess.Popen | None = None
        self._log = None
        self._reader: threading.Thread | None = None
        self._started_at = 0.0
        self._fps: float | None = None
        self._fps_at = -1e9

    def start(self) -> None:
        self._started_at = time.monotonic()
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._process = subprocess.Popen(self.command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, errors="replace", start_new_session=True,
                                         env=dict(os.environ, PYTHONUNBUFFERED="1"))
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()
        print(f"Your program's output goes to {self.log_path}")

    def ready(self) -> bool:
        return self._process is not None

    def problem(self, phase: str) -> str:
        if phase == "run" or self._process.poll() is None:
            return ""  # ending while measured is finished(), not a failure
        seconds = round(time.monotonic() - self._started_at)
        return f"your program stopped after {seconds} s (exit code {self._process.returncode})"

    def finished(self) -> bool:
        return self._process.poll() is not None

    def numbers(self, now: float) -> dict:
        return {"pipeline_fps": self._fps if now - self._fps_at < FPS_FRESH_S else None}

    def counts_nvidia_card(self) -> bool:
        return True  # it may run on the card, so count it when there is one

    def failure_details(self) -> list[str]:
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                tail = f.read().splitlines()[-TAIL_LINES:]
        except OSError:
            tail = []
        return tail + [f"Program output: {self.log_path}"]

    def close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            _stop_group(self._process)
        if self._reader is not None:
            self._reader.join(timeout=5)
        if self._log is not None:
            self._log.close()

    def _read_output(self) -> None:
        for line in self._process.stdout:
            self._log.write(line)
            fps = last_fps(line)
            if fps is not None:
                self._fps, self._fps_at = fps, time.monotonic()
        self._log.flush()


def _stop_group(process: subprocess.Popen) -> None:
    # the shell and everything it started: Ctrl+C first, then harder
    for sig, wait_s in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return
