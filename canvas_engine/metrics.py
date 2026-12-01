"""Session performance metrics, written to metrics.json in the session folder.

Measures what Chapter 5 of the report discusses: frame rate, end-to-end delay
(camera frame captured -> result on screen), time spent in hand tracking,
how often a hand/marker was found, and scene brightness as a lighting label.
"""

import json
import os
import platform
import time
from collections import Counter

import cv2
import numpy as np

MAX_SAMPLES = 50_000
BRIGHTNESS_EVERY = 10   # frames between brightness samples
WRITE_EVERY = 5.0       # seconds between periodic writes


def lighting_label(brightness):
    """Mean V (0-255) of the frame -> low / normal / bright."""
    if brightness is None:
        return "unknown"
    if brightness < 70:
        return "low"
    if brightness < 170:
        return "normal"
    return "bright"


def _stats(values):
    if not values:
        return {"mean": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 2), "p95": round(float(np.percentile(arr, 95)), 2)}


def system_info():
    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
    }
    try:
        import mediapipe
        info["mediapipe"] = mediapipe.__version__
    except ImportError:
        info["mediapipe"] = None
    return info


class SessionMetrics:
    def __init__(self, path=None, mode="hand", enhance=False):
        self.path = path
        self.mode = mode
        self.enhance = enhance
        self.started = time.time()
        self.started_mono = time.monotonic()
        self.frames = 0
        self.first_frame = None   # monotonic time; start-up (model load, camera open) is excluded
        self.last_frame = None
        self.tracked = 0
        self.latency_ms = []
        self.tracking_ms = []
        self.render_ms = []
        self.brightness = []
        self.gestures = Counter()
        self.events = Counter()
        self.shapes = Counter()
        self.accuracy = None
        self.resolution = None
        self.last_write = 0.0

    def frame(self, frame_bgr, captured_at, tracking_s, render_s, gesture, tracked):
        """Record one processed frame. captured_at is time.monotonic() of capture."""
        self.frames += 1
        now = time.monotonic()
        if self.first_frame is None:
            self.first_frame = now
        self.last_frame = now
        if self.resolution is None:
            self.resolution = [int(frame_bgr.shape[1]), int(frame_bgr.shape[0])]
        if tracked:
            self.tracked += 1
        self.gestures[gesture] += 1
        if len(self.latency_ms) < MAX_SAMPLES:
            self.latency_ms.append((time.monotonic() - captured_at) * 1000.0)
            self.tracking_ms.append(tracking_s * 1000.0)
            self.render_ms.append(render_s * 1000.0)
        if self.frames % BRIGHTNESS_EVERY == 1:
            small = cv2.resize(frame_bgr, (80, 60))
            self.brightness.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 2].mean()))
        self.maybe_write()

    def event(self, name):
        self.events[name] += 1

    def shape(self, kind):
        self.shapes[kind] += 1

    def summary(self):
        duration = time.monotonic() - self.started_mono
        active = (self.last_frame - self.first_frame) if self.frames > 1 else 0.0
        brightness = round(float(np.mean(self.brightness)), 1) if self.brightness else None
        return {
            "version": 1,
            "started": self.started,
            "duration_s": round(duration, 1),
            "mode": self.mode,
            "enhance": self.enhance,
            "frames": self.frames,
            "startup_s": round(self.first_frame - self.started_mono, 2) if self.first_frame else None,
            "fps": round((self.frames - 1) / active, 2) if active > 0 else None,
            "latency_ms": _stats(self.latency_ms),
            "tracking_ms": _stats(self.tracking_ms),
            "render_ms": _stats(self.render_ms),
            "detection_rate": round(self.tracked / self.frames, 4) if self.frames else None,
            "brightness": brightness,
            "lighting": lighting_label(brightness),
            "gestures": dict(self.gestures),
            "events": dict(self.events),
            "shapes": dict(self.shapes),
            "accuracy_test": self.accuracy,
            "resolution": self.resolution,
            "system": system_info(),
        }

    def maybe_write(self, force=False):
        now = time.monotonic()
        if not self.path or (not force and now - self.last_write < WRITE_EVERY):
            return
        self.last_write = now
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.summary(), fh, indent=2)
            os.replace(tmp, self.path)
        except OSError:
            pass
