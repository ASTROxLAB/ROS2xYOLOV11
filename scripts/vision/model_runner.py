"""Runs a YOLO model on videos or cameras as fast as it can, for the ROS-free benchmark.

The model itself runs in an Engine (openvino_run.py for CPU / Intel GPU / Intel NPU, tensorrt_run.py for NVIDIA).
Everything around it is the same for both: read frames, letterbox, count detections, keep per-second counters.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
from typing import Callable, Protocol

import cv2

from bench_runner import describe

CONF_THRESH, IOU_THRESH = 0.25, 0.60  # same as the vision node
PAD_COLOR = (114, 114, 114)
FRAME_TIMEOUT_S = 10


class Engine(Protocol):
    backend: str   # "OpenVINO" or "TensorRT"
    device: str    # what it really runs on, e.g. "CPU" or "NVIDIA GeForce RTX 5060 Laptop GPU fp32"
    batch: int
    height: int
    width: int

    def infer(self, blob): ...  # [batch, 3, height, width] float32 -> first output [batch, channels, anchors]
    def close(self) -> None: ...


def is_camera(source: str) -> bool:
    return source.isdigit() or source.startswith("/dev/")


def letterbox(image, height: int, width: int):
    """Resize keeping the shape, then pad to height x width, like the vision node."""
    ih, iw = image.shape[:2]
    scale = min(height / ih, width / iw)
    nh, nw = round(ih * scale), round(iw * scale)
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (height - nh) // 2, (width - nw) // 2
    return cv2.copyMakeBorder(image, top, height - nh - top, left, width - nw - left, cv2.BORDER_CONSTANT,
                              value=PAD_COLOR)


def count_detections(output) -> int:
    # output: [batch, 4 box + classes + 32 mask + 2 root, anchors], boxes already decoded by the model
    classes = output.shape[1] - 4 - 32 - 2
    if classes < 1:
        classes = output.shape[1] - 4  # a plain detection model
    found = 0
    for picture in output:
        score = picture[4:4 + classes].max(0)
        keep = score > CONF_THRESH
        if not keep.any():
            continue
        cx, cy, w, h = picture[:4, keep]
        boxes = [[float(x - bw / 2), float(y - bh / 2), float(bw), float(bh)] for x, y, bw, bh in zip(cx, cy, w, h)]
        found += len(cv2.dnn.NMSBoxes(boxes, score[keep].tolist(), CONF_THRESH, IOU_THRESH))
    return found


class FrameReader:
    """Reads one video or camera in its own thread: a video hands over every frame, a camera the newest one."""

    def __init__(self, source: str) -> None:
        self.live = is_camera(source)
        self.capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open {source}")
        self.frames: queue.Queue = queue.Queue(maxsize=1 if self.live else 2)
        self.read_count = 0
        self.stopped = False
        threading.Thread(target=self._read_forever, daemon=True).start()

    def get(self):
        try:
            return self.frames.get(timeout=FRAME_TIMEOUT_S)
        except queue.Empty:
            return None

    def take_count(self) -> int:
        count, self.read_count = self.read_count, 0
        return count

    def close(self) -> None:
        self.stopped = True
        self.capture.release()

    def _read_forever(self) -> None:
        since_rewind = 0
        while not self.stopped:
            ok, frame = self.capture.read()
            if not ok:
                if not self.live and since_rewind and self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    since_rewind = 0  # play the video again
                    continue
                self.frames.put(None)
                return
            since_rewind += 1
            self.read_count += 1
            if self.live:
                self._replace_newest(frame)
            else:
                self._hand_over(frame)

    def _replace_newest(self, frame) -> None:
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put(frame)

    def _hand_over(self, frame) -> None:
        while not self.stopped:
            try:
                self.frames.put(frame, timeout=0.5)
                return
            except queue.Full:
                pass


@dataclass
class _Window:
    steps: int = 0
    infer_ms: float = 0.0
    step_ms: float = 0.0
    detections: int = 0


class ModelTest:
    """A model as a BenchTest: a worker thread loads the engine and runs steps; numbers() reads the counters."""

    def __init__(self, title: str, load_engine: Callable[[], Engine], sources: list[str], backend: str,
                 failure_hint: str = "") -> None:
        self.name, self.backend, self.device = title, backend, ""
        self.batch2: bool | None = None
        self.views: int | None = len(sources)
        self.sources = sources
        self._load_engine = load_engine
        self._failure_hint = failure_hint
        self._engine: Engine | None = None
        self._readers: list[FrameReader] = []
        self._error = ""
        self._ready, self._stop = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._window = _Window()
        self._window_start = time.monotonic()
        self._worker = threading.Thread(target=self._work, daemon=True)

    def start(self) -> None:
        self._worker.start()

    def ready(self) -> bool:
        return self._ready.is_set()

    def problem(self, phase: str) -> str:
        return self._error

    def finished(self) -> bool:
        return False

    def numbers(self, now: float) -> dict:
        with self._lock:
            window, self._window = self._window, _Window()
        seconds, self._window_start = max(1e-3, now - self._window_start), now
        if not self.ready() or self._error:
            return {}
        reads = [reader.take_count() / seconds for reader in self._readers]
        steps = window.steps
        return {"pipeline_fps": steps / seconds, "cam0_fps": reads[0], "cam1_fps": reads[1] if len(reads) > 1 else None,
                "infer_ms": window.infer_ms / steps if steps else None,
                "total_ms": window.step_ms / steps if steps else None,
                "detections": window.detections / steps if steps else None}

    def counts_nvidia_card(self) -> bool:
        return self.backend == "TensorRT"

    def failure_details(self) -> list[str]:
        return [self._failure_hint or "Check --model and the videos."]

    def close(self) -> None:
        self._stop.set()
        for reader in self._readers:
            reader.close()
        if self._worker.is_alive():
            self._worker.join(timeout=15)
        if self._engine is not None:
            self._engine.close()

    def _work(self) -> None:
        try:
            self._prepare()
        except Exception as e:  # engines report everything as RuntimeError with a long text: keep all of it
            self._error = str(e).strip() or repr(e)
            return
        self._ready.set()
        while not self._stop.is_set() and self._step():
            pass

    def _prepare(self) -> None:
        engine = self._engine = self._load_engine()
        if engine.batch not in (1, self.views):
            raise RuntimeError(f"this model takes {engine.batch} pictures at once, use a batch-1 model for "
                               f"{self.views} camera(s)")
        self.device = engine.device
        self.batch2 = engine.batch == 2
        self.name = describe(engine.backend, engine.device, self.views, self.batch2)
        self._readers = [FrameReader(source) for source in self.sources]

    def _step(self) -> bool:
        frames = [reader.get() for reader in self._readers]
        if any(frame is None for frame in frames):
            self._error = "a video or camera stopped giving pictures"
            return False
        engine = self._engine
        started = time.perf_counter()
        pictures = [letterbox(frame, engine.height, engine.width) for frame in frames]
        blob = cv2.dnn.blobFromImages(pictures, 1 / 255.0, swapRB=True)  # NCHW float32, RGB
        infer_ms, detections = 0.0, 0
        for first in range(0, len(frames), engine.batch):
            infer_started = time.perf_counter()
            output = engine.infer(blob[first:first + engine.batch])
            infer_ms += (time.perf_counter() - infer_started) * 1000.0
            detections += count_detections(output)  # before the next infer reuses the output memory
        step_ms = (time.perf_counter() - started) * 1000.0
        with self._lock:
            self._window.steps += 1
            self._window.infer_ms += infer_ms
            self._window.step_ms += step_ms
            self._window.detections += detections
        return True
