"""Pointing-accuracy test.

Nine targets appear one at a time. The user moves the fingertip (or marker)
onto each and holds it there. For every target we record:

* acquire time - target shown -> pointer first inside it
* error        - mean distance of the pointer from the target centre while held
* jitter       - spread of the pointer while held (precision), measured on the
                 raw tracker output and on the smoothed pen position, which
                 shows how much the smoothing filter helps

A target not reached within TIMEOUT seconds counts as a miss.
"""

import math
import time

import cv2
import numpy as np

TARGETS = ((320, 260), (140, 130), (500, 390), (500, 130), (140, 390),
           (320, 130), (320, 390), (140, 260), (500, 260))
RADIUS = 22
CAPTURE_RADIUS = RADIUS * 1.6
HOLD_SECONDS = 1.0
TIMEOUT = 10.0
RESULT_SECONDS = 6.0


def _jitter(samples):
    if len(samples) < 2:
        return None
    arr = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(((arr - arr.mean(axis=0)) ** 2).sum(axis=1).mean()))


class AccuracyTest:
    def __init__(self, targets=TARGETS, clock=time.monotonic):
        self.targets = list(targets)
        self.clock = clock
        self.index = 0
        self.results = []
        self.finished_at = None
        self._start_target()

    def _start_target(self):
        self.shown_at = self.clock()
        self.acquired_at = None
        self.hold_started = None
        self.raw, self.smooth = [], []

    @property
    def active(self):
        return self.finished_at is None

    @property
    def showing_results(self):
        return self.finished_at is not None and self.clock() - self.finished_at < RESULT_SECONDS

    def _finish_target(self, hit):
        if hit:
            target = np.asarray(self.targets[self.index], dtype=np.float64)
            errors = np.linalg.norm(np.asarray(self.smooth, dtype=np.float64) - target, axis=1)
            self.results.append({
                "target": list(self.targets[self.index]),
                "hit": True,
                "acquire_s": round(self.acquired_at - self.shown_at, 3),
                "error_px": round(float(errors.mean()), 2),
                "jitter_raw_px": _round(_jitter(self.raw)),
                "jitter_smoothed_px": _round(_jitter(self.smooth)),
            })
        else:
            self.results.append({"target": list(self.targets[self.index]), "hit": False})
        self.index += 1
        if self.index >= len(self.targets):
            self.finished_at = self.clock()
        else:
            self._start_target()

    def update(self, raw_point, smooth_point):
        """Feed one frame. Points may be None when nothing is tracked."""
        if not self.active:
            return
        now = self.clock()
        target = self.targets[self.index]
        inside = smooth_point is not None and math.dist(smooth_point, target) <= CAPTURE_RADIUS
        if inside:
            if self.acquired_at is None:
                self.acquired_at = now
            if self.hold_started is None:
                self.hold_started = now
                self.raw, self.smooth = [], []
            self.raw.append(raw_point)
            self.smooth.append(smooth_point)
            if now - self.hold_started >= HOLD_SECONDS:
                self._finish_target(hit=True)
        else:
            self.hold_started = None
            if now - self.shown_at >= TIMEOUT:
                self._finish_target(hit=False)

    def summary(self):
        hits = [r for r in self.results if r["hit"]]

        def mean(key):
            vals = [r[key] for r in hits if r.get(key) is not None]
            return round(float(np.mean(vals)), 2) if vals else None

        return {
            "complete": not self.active,
            "targets": len(self.results),
            "hits": len(hits),
            "hit_rate": round(len(hits) / len(self.results), 4) if self.results else None,
            "mean_error_px": mean("error_px"),
            "mean_jitter_raw_px": mean("jitter_raw_px"),
            "mean_jitter_smoothed_px": mean("jitter_smoothed_px"),
            "mean_acquire_s": mean("acquire_s"),
            "results": self.results,
        }

    def draw(self, img):
        if self.active:
            target = self.targets[self.index]
            progress = 0.0
            if self.hold_started is not None:
                progress = min((self.clock() - self.hold_started) / HOLD_SECONDS, 1.0)
            cv2.circle(img, target, int(CAPTURE_RADIUS), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(img, target, RADIUS, (0, 165, 255), -1, cv2.LINE_AA)
            cv2.circle(img, target, 3, (0, 0, 0), -1)
            if progress:
                cv2.ellipse(img, target, (RADIUS + 8, RADIUS + 8), -90, 0, 360 * progress,
                            (0, 255, 0), 4, cv2.LINE_AA)
            left = max(0.0, TIMEOUT - (self.clock() - self.shown_at))
            _banner(img, f"Accuracy test {self.index + 1}/{len(self.targets)}: hold your fingertip "
                         f"on the orange dot ({left:.0f}s)")
        elif self.showing_results:
            s = self.summary()
            lines = [
                "Accuracy test complete",
                f"Hit rate: {s['hits']}/{s['targets']}",
                f"Mean error: {_fmt(s['mean_error_px'])} px",
                f"Jitter raw / smoothed: {_fmt(s['mean_jitter_raw_px'])} / {_fmt(s['mean_jitter_smoothed_px'])} px",
                f"Mean time to reach: {_fmt(s['mean_acquire_s'])} s",
            ]
            overlay = img.copy()
            cv2.rectangle(overlay, (110, 150), (530, 330), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
            for i, line in enumerate(lines):
                cv2.putText(img, line, (130, 185 + i * 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6 if i else 0.75, (255, 255, 255), 2 if i == 0 else 1, cv2.LINE_AA)


def _round(v):
    return None if v is None else round(v, 2)


def _fmt(v):
    return "-" if v is None else f"{v:.1f}"


def _banner(img, text):
    cv2.rectangle(img, (95, 70), (545, 98), (30, 30, 30), -1)
    cv2.putText(img, text, (102, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
