"""
Air Canvas engine - draw in the air in front of a webcam.

Two tracking modes (see Chapter 1 / Abstract of the project report):

* ``hand``  - markerless hand tracking with MediaPipe (21 hand landmarks).
              The index fingertip (landmark 8) is the pen.
                  index finger up only        -> DRAW
                  index + middle finger up    -> SELECT / hover (pen lifted)
                  anything else (fist, palm)  -> IDLE (pen lifted)
* ``color`` - colour-marker tracking: BGR -> HSV, cv2.inRange mask,
              erosion / opening / dilation, cv2.findContours, centroid from
              image moments. The marker centre is the pen.

Two windows are shown: "Output" (mirrored webcam + strokes + toolbar) and
"Paint" (the clean white canvas). Pointing at a toolbar button activates it.

Extra modes (toolbar buttons or keys):
  SHAPE (h) - rough lines, circles, triangles, rectangles snap to clean shapes
  TEXT  (t) - write capital letters/digits one at a time; each is recognised
              after a short pause. Backspace deletes, Space/Enter add spacing,
              Tab then a key corrects the last letter and learns your writing.
  --accuracy-test runs a 9-target pointing-accuracy test first.
Performance metrics are written to metrics.json in the output folder.

Keyboard: q/Esc quit, s save, c clear, u undo, r record, e eraser,
          l low-light enhancement, h shapes, t text, 1-4 colours, +/- brush size.

The web app (live/process_manager.py) starts this script as a subprocess and
asks it to stop by creating the file passed with --stop-file, so the drawing is
saved and the recording is closed cleanly instead of the process being killed.
While running, the script refreshes --heartbeat-file (containing its PID) so the
web app can still find and stop it after the web server restarts.
"""

import argparse
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from canvas_engine.accuracy import AccuracyTest
from canvas_engine.handwriting import Recognizer
from canvas_engine.metrics import SessionMetrics
from canvas_engine.shapes import classify_shape

FRAME_W, FRAME_H = 640, 480
TEXT_PAUSE = 1.0   # seconds of pen-up before a written character is recognised

# BGR colours, as in the original prototype
COLORS = {
    "BLUE": (255, 0, 0),
    "GREEN": (0, 255, 0),
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
}
ERASER = "ERASER"
MIN_BRUSH, MAX_BRUSH, BRUSH_STEP = 2, 40, 2
ERASER_SCALE = 4
UNDO_LEVELS = 20

# MediaPipe hand landmark indices: (tip, pip) for index, middle, ring, pinky
FINGER_JOINTS = ((8, 6), (12, 10), (16, 14), (20, 18))
INDEX_TIP = 8

DEFAULT_HSV_LOWER = (64, 72, 49)    # suits a blue marker cap
DEFAULT_HSV_UPPER = (153, 255, 255)
MIN_MARKER_AREA = 300


@dataclass(frozen=True)
class Button:
    label: str
    top_left: tuple
    bottom_right: tuple

    def contains(self, point):
        x, y = point
        (x1, y1), (x2, y2) = self.top_left, self.bottom_right
        return x1 <= x <= x2 and y1 <= y <= y2


BUTTONS = (
    Button("CLEAR", (40, 1), (140, 65)),
    Button("BLUE", (160, 1), (255, 65)),
    Button("GREEN", (275, 1), (370, 65)),
    Button("RED", (390, 1), (485, 65)),
    Button("YELLOW", (505, 1), (600, 65)),
    Button("BRUSH+", (10, 150), (90, 210)),
    Button("BRUSH-", (10, 220), (90, 280)),
    Button(ERASER, (10, 290), (90, 350)),
    Button("RECORD", (550, 150), (630, 210)),
    Button("SAVE", (550, 220), (630, 280)),
    Button("UNDO", (550, 290), (630, 350)),
    Button("SHAPE", (10, 360), (90, 420)),
    Button("TEXT", (550, 360), (630, 420)),
)


def button_at(point, buttons=BUTTONS):
    for button in buttons:
        if button.contains(point):
            return button
    return None


def fingers_up(landmarks):
    """Return [index, middle, ring, pinky] booleans for normalised landmarks
    (objects with .x/.y, y growing downwards). A finger is up when its tip is
    above its PIP joint."""
    return [landmarks[tip].y < landmarks[pip].y for tip, pip in FINGER_JOINTS]


def classify_gesture(up):
    index, middle, ring, pinky = up
    if index and not middle and not ring and not pinky:
        return "DRAW"
    if index and middle and not ring and not pinky:
        return "SELECT"
    return "IDLE"


class PointSmoother:
    """Exponential moving average over the pen position, to remove the jitter
    that frame-by-frame detection produces (the 'smoothing' gap identified in
    the literature review)."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.point = None

    def reset(self):
        self.point = None

    def update(self, point):
        if self.point is None:
            self.point = (float(point[0]), float(point[1]))
        else:
            a = self.alpha
            self.point = (a * point[0] + (1 - a) * self.point[0],
                          a * point[1] + (1 - a) * self.point[1])
        return int(round(self.point[0])), int(round(self.point[1]))


class Canvas:
    """Stroke layer on a black background; black pixels are 'no ink'."""

    def __init__(self, width=FRAME_W, height=FRAME_H):
        self.layer = np.zeros((height, width, 3), dtype=np.uint8)
        self.history = deque(maxlen=UNDO_LEVELS)
        self.dirty = False

    def snapshot(self):
        self.history.append(self.layer.copy())

    def undo(self):
        if self.history:
            self.layer = self.history.pop()
            self.dirty = True
            return True
        return False

    def clear(self):
        if self.has_ink():
            self.snapshot()
        self.layer[:] = 0
        self.dirty = True

    def line(self, p1, p2, color, thickness):
        cv2.line(self.layer, p1, p2, color, thickness, cv2.LINE_AA)
        self.dirty = True

    def has_ink(self):
        return bool(self.layer.any())

    def ink_mask(self):
        return self.layer.any(axis=2)

    def over(self, background):
        """Composite the strokes over a background image of the same size."""
        mask = self.ink_mask()[:, :, None]
        return np.where(mask, self.layer, background)

    def on_white(self):
        return self.over(np.full_like(self.layer, 255))

    def load(self, image_bgr):
        """Continue a saved drawing: near-white pixels become 'no ink'."""
        h, w = self.layer.shape[:2]
        if image_bgr.shape[:2] != (h, w):
            image_bgr = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_NEAREST)
        background = (image_bgr >= 235).all(axis=2)
        layer = image_bgr.copy()
        layer[background] = 0
        # Pure-black ink would read as 'no ink'; nudge it to near-black.
        layer[~background & ~layer.any(axis=2)] = (1, 1, 1)
        self.layer = layer
        self.history.clear()
        self.dirty = False


def enhance_low_light(frame_bgr, clahe=cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))):
    """Contrast-limited histogram equalisation on the lightness channel, to keep
    tracking usable in dim rooms (Chapter 3.4.7 / 5.2)."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l_channel), a, b)), cv2.COLOR_LAB2BGR)


def open_capture(index):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            return cap
        cap.release()
    return None


class ThreadedCamera:
    """Grabs frames on a background thread so capture never waits on tracking
    (Chapter 3.4.5), and reopens the camera if it stops delivering frames
    (Chapter 3.6.6 - camera disconnects)."""

    LOST_AFTER = 1.0       # seconds without a frame before the camera counts as lost
    RETRY_EVERY = 1.0

    def __init__(self, index=0, opener=open_capture):
        self.index = index
        self.opener = opener
        self.cap = None
        self.frame = None
        self.frame_id = 0
        self.last_frame_at = 0.0
        self.captured_at = 0.0
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def start(self):
        self.cap = self.opener(self.index)
        if self.cap is None:
            return False
        self.running = True
        self.last_frame_at = time.monotonic()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def _loop(self):
        while self.running:
            ok, frame = (False, None) if self.cap is None else self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
                    self.last_frame_at = time.monotonic()
                    self.captured_at = self.last_frame_at
                continue
            if time.monotonic() - self.last_frame_at < self.LOST_AFTER:
                time.sleep(0.01)
                continue
            if self.cap is not None:
                self.cap.release()
            self.cap = self.opener(self.index)
            if self.cap is None:
                time.sleep(self.RETRY_EVERY)

    @property
    def lost(self):
        return time.monotonic() - self.last_frame_at > self.LOST_AFTER

    def latest(self):
        """Return (frame_id, frame, captured_at) of the newest frame (frame may be None)."""
        with self.lock:
            return self.frame_id, self.frame, self.captured_at

    def release(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


def draw_toolbar(img, active_color, brush_size, recording, toggles=()):
    for b in BUTTONS:
        color = (0, 0, 0)
        if b.label in COLORS:
            color = COLORS[b.label]
        on = b.label == active_color or b.label in toggles or (b.label == "RECORD" and recording)
        thickness = 4 if on else 2
        if b.label == "RECORD" and recording:
            color = (0, 0, 255)
        elif b.label in toggles:
            color = (0, 160, 0)
        cv2.rectangle(img, b.top_left, b.bottom_right, color, thickness)
        cv2.putText(img, b.label, (b.top_left[0] + 8, b.top_left[1] + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"Brush: {brush_size}", (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------- trackers

class HandTracker:
    """Index fingertip tracker on top of the MediaPipe Tasks HandLandmarker.
    Falls back to the legacy mp.solutions API on older MediaPipe builds."""

    def __init__(self, model_path, min_confidence=0.7):
        import mediapipe as mp
        self.mp = mp
        self.last_ts = 0
        self.legacy = None
        self.landmarker = None
        if model_path and os.path.exists(model_path):
            from mediapipe.tasks.python import BaseOptions, vision
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=0.5,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        elif hasattr(mp, "solutions"):
            self.legacy = mp.solutions.hands.Hands(
                max_num_hands=1, min_detection_confidence=min_confidence)
        else:
            raise FileNotFoundError(f"Hand landmark model not found: {model_path}")

    def process(self, frame_bgr):
        """Return (pointer, gesture, landmarks_px) for the mirrored frame."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.landmarker is not None:
            ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
            self.last_ts = ts
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect_for_video(image, ts)
            hands = result.hand_landmarks
        else:
            result = self.legacy.process(rgb)
            hands = [h.landmark for h in (result.multi_hand_landmarks or [])]
        if not hands:
            return None, "NONE", None
        lm = hands[0]
        h, w = frame_bgr.shape[:2]
        points = [(int(p.x * w), int(p.y * h)) for p in lm]
        return points[INDEX_TIP], classify_gesture(fingers_up(lm)), points

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
        if self.legacy is not None:
            self.legacy.close()


# Bones of the hand skeleton, for on-screen feedback
HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))


class ColorTracker:
    """HSV colour-marker tracker with live-tunable thresholds."""

    WINDOW = "Color detectors"

    def __init__(self, lower=DEFAULT_HSV_LOWER, upper=DEFAULT_HSV_UPPER, show_controls=True):
        self.lower = np.array(lower, dtype=np.uint8)
        self.upper = np.array(upper, dtype=np.uint8)
        self.kernel = np.ones((5, 5), np.uint8)
        self.show_controls = show_controls
        self.mask = None
        if show_controls:
            cv2.namedWindow(self.WINDOW)
            cv2.resizeWindow(self.WINDOW, 320, 260)
            for name, value, top in (("Upper Hue", upper[0], 180), ("Upper Saturation", upper[1], 255),
                                     ("Upper Value", upper[2], 255), ("Lower Hue", lower[0], 180),
                                     ("Lower Saturation", lower[1], 255), ("Lower Value", lower[2], 255)):
                cv2.createTrackbar(name, self.WINDOW, int(value), top, lambda _v: None)

    def _read_trackbars(self):
        if not self.show_controls:
            return
        get = lambda n: cv2.getTrackbarPos(n, self.WINDOW)
        self.upper = np.array([get("Upper Hue"), get("Upper Saturation"), get("Upper Value")], np.uint8)
        self.lower = np.array([get("Lower Hue"), get("Lower Saturation"), get("Lower Value")], np.uint8)

    def detect(self, frame_bgr):
        """Return (centre, radius) of the largest marker blob, or (None, 0)."""
        self._read_trackbars()
        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        mask = cv2.erode(mask, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=1)
        self.mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, 0
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < MIN_MARKER_AREA:
            return None, 0
        (_, _), radius = cv2.minEnclosingCircle(largest)
        m = cv2.moments(largest)
        if m["m00"] == 0:
            return None, 0
        centre = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
        return centre, int(radius)

    def process(self, frame_bgr):
        centre, _radius = self.detect(frame_bgr)
        if centre is None:
            return None, "NONE", None
        return centre, "DRAW", None

    def close(self):
        pass


# ---------------------------------------------------------------- app

class AirCanvasApp:
    def __init__(self, tracker, output_dir, stop_file=None, camera_index=0,
                 heartbeat_file=None, enhance=False, metrics=None, handwriting_file=None,
                 accuracy_test=False):
        self.tracker = tracker
        self.output_dir = output_dir
        self.stop_file = stop_file
        self.heartbeat_file = heartbeat_file
        self.camera_index = camera_index
        self.enhance = enhance
        self.last_heartbeat = 0.0
        self.canvas = Canvas()
        self.smoother = PointSmoother()
        self.color_name = "BLUE"
        self.brush_size = 5
        self.prev_point = None
        self.pen_down = False
        self.hovered_button = None
        self.writer = None
        self.message = ""
        self.message_until = 0.0
        self.metrics = metrics or SessionMetrics()
        # shape tidying
        self.shape_mode = False
        self.stroke = []
        # air writing
        self.text_mode = False
        self.handwriting_file = handwriting_file
        self.recognizer = None
        self.pending_strokes = []
        self.pending_layer = np.zeros((FRAME_H, FRAME_W), np.uint8)
        self.last_pen_up = 0.0
        self.text = ""
        self.text_dirty = False
        self.last_recognition = None   # (strokes, index of the character in self.text)
        self.teach_pending = False
        # pointing-accuracy test
        self.accuracy_test = AccuracyTest() if accuracy_test else None
        os.makedirs(output_dir, exist_ok=True)

    def load_drawing(self, path):
        image = cv2.imread(path)
        if image is None:
            self.notify(f"Could not open {os.path.basename(path)}")
            return False
        self.canvas.load(image)
        self.notify(f"Continuing {os.path.basename(path)}")
        return True

    # -- actions ---------------------------------------------------------
    def notify(self, text, seconds=2.0):
        print(text, flush=True)
        self.message = text
        self.message_until = time.monotonic() + seconds

    def stroke_color(self):
        return (0, 0, 0) if self.color_name == ERASER else COLORS[self.color_name]

    def stroke_thickness(self):
        return self.brush_size * ERASER_SCALE if self.color_name == ERASER else self.brush_size

    def save_drawing(self):
        if not self.canvas.has_ink():
            self.notify("Nothing to save yet")
            return None
        path = os.path.join(self.output_dir, f"drawing_{timestamp()}.png")
        cv2.imwrite(path, self.canvas.on_white())
        self.canvas.dirty = False
        self.metrics.event("save")
        self.notify(f"Saved {os.path.basename(path)}")
        return path

    def save_text(self):
        if not self.text.strip():
            return None
        path = os.path.join(self.output_dir, f"text_{timestamp()}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.text)
        self.text_dirty = False
        self.notify(f"Saved {os.path.basename(path)}")
        return path

    def save(self):
        saved_text = self.save_text() if self.text_dirty else None
        if self.canvas.has_ink() or not saved_text:
            self.save_drawing()

    def toggle_recording(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            self.notify("Recording stopped")
            return
        path = os.path.join(self.output_dir, f"drawing_{timestamp()}.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (FRAME_W, FRAME_H))
        if not writer.isOpened():
            self.notify("Could not start recording")
            return
        self.writer = writer
        self.metrics.event("record")
        self.notify(f"Recording to {os.path.basename(path)}")

    def set_brush(self, delta):
        self.brush_size = int(np.clip(self.brush_size + delta, MIN_BRUSH, MAX_BRUSH))
        self.notify(f"Brush size {self.brush_size}", 1.0)

    def toggle_shape_mode(self):
        self.shape_mode = not self.shape_mode
        if self.shape_mode and self.text_mode:
            self.toggle_text_mode()
        self.notify("Shape tidying on: draw a line, circle, triangle or rectangle"
                    if self.shape_mode else "Shape tidying off")

    def toggle_text_mode(self):
        self.text_mode = not self.text_mode
        if self.text_mode:
            if self.shape_mode:
                self.shape_mode = False
            if self.recognizer is None:
                self.recognizer = Recognizer(self.handwriting_file)
            self.notify("Text mode: write CAPITAL letters or digits one at a time", 3.0)
        else:
            self.recognize_pending()
            self.notify("Text mode off")

    def press(self, label):
        if label == "CLEAR":
            self.canvas.clear()
            self.discard_pending()
            self.notify("Canvas cleared")
        elif label in COLORS or label == ERASER:
            self.color_name = label
            self.notify(label.title(), 1.0)
        elif label == "BRUSH+":
            self.set_brush(BRUSH_STEP)
        elif label == "BRUSH-":
            self.set_brush(-BRUSH_STEP)
        elif label == "RECORD":
            self.toggle_recording()
        elif label == "SAVE":
            self.save()
        elif label == "UNDO":
            if self.canvas.undo():
                self.metrics.event("undo")
                self.notify("Undo", 1.0)
            else:
                self.notify("Nothing to undo", 1.0)
        elif label == "SHAPE":
            self.toggle_shape_mode()
        elif label == "TEXT":
            self.toggle_text_mode()

    def handle_key(self, key):
        """Return False when the user asked to quit."""
        if key == 255:  # no key
            return True
        if self.teach_pending:
            self.teach_pending = False
            ch = chr(key).upper() if 32 < key < 127 else ""
            if ch and ch in self.recognizer.alphabet:
                self.correct_last(ch)
            else:
                self.notify("Correction cancelled", 1.0)
            return True
        if key in (ord("q"), 27):
            return False
        if self.text_mode and self.handle_text_key(key):
            return True
        if key == ord("l"):
            self.enhance = not self.enhance
            self.notify(f"Low-light enhancement {'on' if self.enhance else 'off'}", 1.5)
            return True
        mapping = {ord("s"): "SAVE", ord("c"): "CLEAR", ord("u"): "UNDO", ord("r"): "RECORD",
                   ord("e"): ERASER, ord("1"): "BLUE", ord("2"): "GREEN", ord("3"): "RED",
                   ord("4"): "YELLOW", ord("+"): "BRUSH+", ord("="): "BRUSH+", ord("-"): "BRUSH-",
                   ord("h"): "SHAPE", ord("t"): "TEXT"}
        if key in mapping:
            self.press(mapping[key])
        return True

    def handle_text_key(self, key):
        if key == 8:  # Backspace
            self.discard_pending()
            if self.text:
                self.text = self.text[:-1]
                self.text_dirty = True
            self.last_recognition = None
        elif key == 32:
            self.recognize_pending()
            self.text += " "
            self.text_dirty = True
        elif key == 13:
            self.recognize_pending()
            self.text += "\n"
            self.text_dirty = True
        elif key == 9:  # Tab: correct the last character
            if self.last_recognition is None:
                self.notify("Nothing to correct yet", 1.5)
            else:
                self.teach_pending = True
                self.notify("Type the correct letter or digit (Esc cancels)", 4.0)
        else:
            return False
        return True

    # -- air writing ---------------------------------------------------------
    def discard_pending(self):
        self.pending_strokes = []
        self.pending_layer[:] = 0

    def recognize_pending(self):
        strokes = [s for s in self.pending_strokes if len(s) >= 2]
        self.discard_pending()
        if not strokes or self.recognizer is None:
            return None
        result = self.recognizer.recognize(strokes)
        if result is None:
            return None
        self.text += result.label
        self.text_dirty = True
        self.last_recognition = (strokes, len(self.text) - 1)
        self.metrics.event("char_recognized")
        others = ", ".join(label for label, _d in result.alternatives[1:3])
        self.notify(f"Read '{result.label}' ({result.confidence:.0%})  also: {others}  [Tab = fix]", 2.5)
        return result

    def correct_last(self, ch):
        strokes, index = self.last_recognition
        if index < len(self.text):
            self.text = self.text[:index] + ch + self.text[index + 1:]
            self.text_dirty = True
        self.recognizer.learn(ch, strokes)
        self.metrics.event("char_corrected")
        self.notify(f"Corrected to '{ch}' - learned your handwriting", 2.0)

    def tick(self, now=None):
        """Time-based work: recognise a written character after a pause."""
        now = time.monotonic() if now is None else now
        if (self.text_mode and self.pending_strokes and not self.pen_down
                and now - self.last_pen_up >= TEXT_PAUSE):
            self.recognize_pending()

    # -- per-frame logic ---------------------------------------------------
    def finish_stroke(self):
        stroke, self.stroke = self.stroke, []
        if self.text_mode:
            if len(stroke) >= 2:
                self.pending_strokes.append(stroke)
            self.last_pen_up = time.monotonic()
            return
        if self.shape_mode and self.color_name != ERASER and self.canvas.history:
            shape = classify_shape(stroke)
            if shape is not None:
                # Replace the freehand stroke: restore the pre-stroke snapshot
                # (kept on the undo stack) and draw the clean shape.
                self.canvas.layer = self.canvas.history[-1].copy()
                shape.draw(self.canvas.layer, self.stroke_color(), self.stroke_thickness())
                self.canvas.dirty = True
                self.metrics.shape(shape.kind)
                self.notify(shape.kind.title(), 1.0)

    def lift_pen(self):
        if self.pen_down:
            self.pen_down = False
            self.finish_stroke()
        self.prev_point = None
        self.smoother.reset()

    def step(self, pointer, gesture):
        """Apply one tracked pointer sample to the canvas / toolbar."""
        if pointer is None or gesture in ("NONE", "IDLE"):
            self.hovered_button = None
            self.lift_pen()
            return None
        point = self.smoother.update(pointer)
        button = button_at(point)
        if button is not None:
            # Fire once when the pointer enters a button, not every frame.
            if button is not self.hovered_button:
                self.lift_pen()
                self.press(button.label)
            self.hovered_button = button
            self.lift_pen()
            return point
        self.hovered_button = None
        if gesture != "DRAW":
            self.lift_pen()
            return point
        if not self.pen_down:
            if not self.text_mode:
                self.canvas.snapshot()
            self.pen_down = True
        if self.prev_point is not None:
            if self.text_mode:
                cv2.line(self.pending_layer, self.prev_point, point, 255, 6, cv2.LINE_AA)
            else:
                self.canvas.line(self.prev_point, point, self.stroke_color(), self.stroke_thickness())
        self.stroke.append(point)
        self.prev_point = point
        return point

    def draw_text_bar(self, img):
        line = self.text.split("\n")[-1]
        shown = ("..." + line[-44:]) if len(line) > 44 else line
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 424), (FRAME_W, 452), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
        cursor = "_" if self.text_mode and int(time.monotonic() * 2) % 2 == 0 else " "
        cv2.putText(img, "TEXT: " + shown + cursor, (10, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    def render(self, frame, point, gesture, landmarks, fps):
        output = self.canvas.over(frame)
        paint = self.canvas.on_white()
        if self.pending_strokes or self.pen_down and self.text_mode:
            pending = self.pending_layer > 0
            output[pending] = (255, 255, 255)
            paint[pending] = (160, 160, 160)
        recording = self.writer is not None
        toggles = {label for label, on in (("SHAPE", self.shape_mode), ("TEXT", self.text_mode)) if on}
        for img in (output, paint):
            draw_toolbar(img, self.color_name, self.brush_size, recording, toggles)
            if self.text_mode or self.text:
                self.draw_text_bar(img)
        if landmarks:
            for a, b in HAND_CONNECTIONS:
                cv2.line(output, landmarks[a], landmarks[b], (200, 200, 200), 1, cv2.LINE_AA)
        if point is not None:
            ring = (0, 0, 0) if self.color_name == ERASER else self.stroke_color()
            radius = max(self.stroke_thickness() // 2, 4)
            if gesture == "DRAW":
                cv2.circle(output, point, radius, ring, -1, cv2.LINE_AA)
            else:
                cv2.circle(output, point, radius + 4, ring, 2, cv2.LINE_AA)
            cv2.circle(paint, point, radius, (150, 150, 150), 1, cv2.LINE_AA)
        if self.accuracy_test is not None:
            self.accuracy_test.draw(output)
        flags = " ".join(sorted(toggles))
        status = f"{gesture:<6} {self.color_name.title():<7} FPS {fps:4.1f} {flags}"
        cv2.putText(output, status, (10, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if recording:
            cv2.circle(output, (FRAME_W - 20, FRAME_H - 18), 7, (0, 0, 255), -1)
            cv2.putText(output, "REC", (FRAME_W - 62, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 2, cv2.LINE_AA)
        if self.message and time.monotonic() < self.message_until:
            cv2.putText(output, self.message, (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)
        return output, paint

    def accuracy_step(self, pointer):
        """While the accuracy test runs (or shows results) the pen is disabled."""
        test = self.accuracy_test
        if test is None or not (test.active or test.showing_results):
            return False, None
        point = self.smoother.update(pointer) if pointer is not None else None
        if pointer is None:
            self.smoother.reset()
        was_active = test.active
        test.update(pointer, point)
        if was_active and not test.active:
            self.metrics.accuracy = test.summary()
            self.metrics.maybe_write(force=True)
            s = self.metrics.accuracy
            print(f"Accuracy test: {s['hits']}/{s['targets']} hit, mean error {s['mean_error_px']} px, "
                  f"jitter raw {s['mean_jitter_raw_px']} px -> smoothed {s['mean_jitter_smoothed_px']} px",
                  flush=True)
        return True, point

    def stop_requested(self):
        return bool(self.stop_file) and os.path.exists(self.stop_file)

    def beat(self, force=False):
        """Refresh the heartbeat file (PID + time) about once a second."""
        if not self.heartbeat_file:
            return
        now = time.monotonic()
        if force or now - self.last_heartbeat >= 1.0:
            self.last_heartbeat = now
            try:
                with open(self.heartbeat_file, "w", encoding="utf-8") as fh:
                    fh.write(f"{os.getpid()} {time.time():.0f}")
            except OSError:
                pass

    def clear_heartbeat(self):
        if self.heartbeat_file and os.path.exists(self.heartbeat_file):
            try:
                os.remove(self.heartbeat_file)
            except OSError:
                pass

    @staticmethod
    def camera_lost_frame():
        frame = np.full((FRAME_H, FRAME_W, 3), 40, np.uint8)
        cv2.putText(frame, "Camera disconnected - reconnecting...", (110, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    # -- main loop ---------------------------------------------------------
    def run(self, camera=None):
        camera = camera or ThreadedCamera(self.camera_index)
        if not camera.start():
            print(f"ERROR: could not open camera {self.camera_index}. "
                  "Check that a webcam is connected and not used by another app.", flush=True)
            return 2
        flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO   # resizable (Chapter 3.5.2.1)
        for name in ("Output", "Paint"):
            cv2.namedWindow(name, flags)
            cv2.resizeWindow(name, FRAME_W, FRAME_H)
        self.beat(force=True)
        print("Air Canvas running. Press q in the Output window to quit.", flush=True)
        fps, last, seen_id, was_lost = 0.0, time.monotonic(), 0, False
        try:
            while not self.stop_requested():
                self.beat()
                frame_id, frame, captured_at = camera.latest()
                if frame is not None and camera.lost:
                    if not was_lost:
                        print("WARNING: camera lost, trying to reconnect...", flush=True)
                        was_lost = True
                    self.lift_pen()
                    output, paint = self.render(self.camera_lost_frame(), None, "NONE", None, 0.0)
                    cv2.imshow("Output", output)
                    cv2.imshow("Paint", paint)
                    if not self.handle_key(cv2.waitKey(30) & 0xFF):
                        break
                    continue
                if was_lost:
                    print("Camera reconnected.", flush=True)
                    was_lost = False
                if frame is None or frame_id == seen_id:
                    # No new frame yet: keep the windows responsive without reprocessing.
                    if not self.handle_key(cv2.waitKey(5) & 0xFF):
                        break
                    continue
                seen_id = frame_id

                frame = cv2.flip(frame, 1)
                if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
                if self.enhance:
                    frame = enhance_low_light(frame)

                t0 = time.monotonic()
                pointer, gesture, landmarks = self.tracker.process(frame)
                tracking_s = time.monotonic() - t0
                testing, point = self.accuracy_step(pointer)
                if not testing:
                    point = self.step(pointer, gesture)
                self.tick()

                now = time.monotonic()
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
                last = now

                t1 = time.monotonic()
                output, paint = self.render(frame, point, gesture, landmarks, fps)
                if self.writer is not None:
                    self.writer.write(output)
                cv2.imshow("Output", output)
                cv2.imshow("Paint", paint)
                self.metrics.frame(frame, captured_at, tracking_s, time.monotonic() - t1,
                                   gesture, pointer is not None)
                mask = getattr(self.tracker, "mask", None)
                if mask is not None:
                    cv2.imshow("Mask", mask)

                if not self.handle_key(cv2.waitKey(1) & 0xFF):
                    break
                if cv2.getWindowProperty("Output", cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.lift_pen()
            self.recognize_pending()
            if self.canvas.dirty and self.canvas.has_ink():
                self.save_drawing()
            if self.text_dirty:
                self.save_text()
            if self.accuracy_test is not None and self.metrics.accuracy is None and self.accuracy_test.results:
                self.metrics.accuracy = self.accuracy_test.summary()
            self.metrics.maybe_write(force=True)
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            camera.release()
            self.tracker.close()
            cv2.destroyAllWindows()
            self.clear_heartbeat()
            print("Air Canvas closed.", flush=True)
        return 0


def parse_args(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Air Canvas - draw in the air with OpenCV.")
    p.add_argument("--mode", choices=("hand", "color"), default="hand",
                   help="hand = MediaPipe fingertip tracking, color = HSV marker tracking")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--output-dir", default=os.path.join(here, "media", "drawings", "local"),
                   help="where drawings (PNG) and recordings (MP4) are written")
    p.add_argument("--model", default=os.path.join(here, "models_ml", "hand_landmarker.task"),
                   help="MediaPipe hand_landmarker.task model file")
    p.add_argument("--stop-file", default=None,
                   help="the app exits cleanly as soon as this file exists")
    p.add_argument("--heartbeat-file", default=None,
                   help="refreshed with '<pid> <time>' while running, removed on exit")
    p.add_argument("--load", default=None, help="PNG drawing to continue working on")
    p.add_argument("--enhance", action="store_true",
                   help="low-light enhancement (CLAHE); toggle at runtime with 'l'")
    p.add_argument("--confidence", type=float, default=0.7,
                   help="minimum MediaPipe hand detection confidence (0-1)")
    p.add_argument("--accuracy-test", action="store_true",
                   help="start with the 9-target pointing-accuracy test")
    p.add_argument("--metrics-file", default=None,
                   help="performance metrics JSON (default: <output-dir>/metrics.json)")
    p.add_argument("--handwriting-file", default=os.path.join(here, "models_ml", "handwriting_user.json"),
                   help="where corrections to air-writing recognition are stored")
    return p.parse_args(argv)


def build_tracker(mode, model, confidence=0.7):
    if mode == "hand":
        try:
            return HandTracker(model, min_confidence=confidence)
        except (ImportError, FileNotFoundError) as exc:
            print(f"WARNING: hand tracking unavailable ({exc}); using colour-marker mode.", flush=True)
    return ColorTracker()


def main(argv=None):
    args = parse_args(argv)
    # Announce ourselves before the slow model/camera start-up.
    metrics = SessionMetrics(args.metrics_file or os.path.join(args.output_dir, "metrics.json"),
                             mode=args.mode, enhance=args.enhance)
    app = AirCanvasApp(None, args.output_dir, stop_file=args.stop_file, camera_index=args.camera,
                       heartbeat_file=args.heartbeat_file, enhance=args.enhance, metrics=metrics,
                       handwriting_file=args.handwriting_file, accuracy_test=args.accuracy_test)
    app.beat(force=True)
    try:
        app.tracker = build_tracker(args.mode, args.model, args.confidence)
        if args.load:
            app.load_drawing(args.load)
        return app.run()
    finally:
        app.clear_heartbeat()


if __name__ == "__main__":
    sys.exit(main())
