"""Unit tests for the air canvas engine (air_canvas_ml.py). No webcam needed."""

import os
import tempfile
import time
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import cv2
import numpy as np
from django.conf import settings

import air_canvas_ml as ac


def landmarks(index=False, middle=False, ring=False, pinky=False):
    """21 fake landmarks; a finger is 'up' when its tip is above its PIP joint."""
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    for (tip, pip), up in zip(ac.FINGER_JOINTS, (index, middle, ring, pinky)):
        pts[pip] = SimpleNamespace(x=0.5, y=0.5)
        pts[tip] = SimpleNamespace(x=0.5, y=0.3 if up else 0.7)
    return pts


class FakeTracker:
    def close(self):
        pass


class GestureTests(TestCase):
    def test_index_only_draws(self):
        self.assertEqual(ac.classify_gesture(ac.fingers_up(landmarks(index=True))), "DRAW")

    def test_index_and_middle_selects(self):
        self.assertEqual(ac.classify_gesture(ac.fingers_up(landmarks(index=True, middle=True))), "SELECT")

    def test_fist_and_open_palm_are_idle(self):
        self.assertEqual(ac.classify_gesture(ac.fingers_up(landmarks())), "IDLE")
        self.assertEqual(ac.classify_gesture(ac.fingers_up(landmarks(True, True, True, True))), "IDLE")


class SmootherTests(TestCase):
    def test_first_point_passes_through_then_averages(self):
        s = ac.PointSmoother(alpha=0.5)
        self.assertEqual(s.update((100, 100)), (100, 100))
        self.assertEqual(s.update((200, 100)), (150, 100))
        s.reset()
        self.assertEqual(s.update((10, 10)), (10, 10))


class ButtonTests(TestCase):
    def test_hit_testing(self):
        self.assertEqual(ac.button_at((90, 30)).label, "CLEAR")
        self.assertEqual(ac.button_at((50, 180)).label, "BRUSH+")
        self.assertEqual(ac.button_at((590, 250)).label, "SAVE")
        self.assertIsNone(ac.button_at((320, 300)))


class CanvasTests(TestCase):
    def test_line_undo_and_clear(self):
        c = ac.Canvas()
        self.assertFalse(c.has_ink())
        c.snapshot()
        c.line((100, 200), (300, 200), ac.COLORS["RED"], 5)
        self.assertTrue(c.has_ink())
        self.assertTrue(c.undo())
        self.assertFalse(c.has_ink())
        self.assertFalse(c.undo())
        c.line((100, 200), (300, 200), ac.COLORS["RED"], 5)
        c.clear()
        self.assertFalse(c.has_ink())
        c.undo()  # clear is undoable
        self.assertTrue(c.has_ink())

    def test_compositing(self):
        c = ac.Canvas()
        c.line((100, 200), (300, 200), ac.COLORS["BLUE"], 9)
        white = c.on_white()
        self.assertEqual(tuple(white[10, 10]), (255, 255, 255))
        self.assertEqual(tuple(white[200, 200]), ac.COLORS["BLUE"])
        frame = np.full_like(c.layer, 77)
        out = c.over(frame)
        self.assertEqual(tuple(out[10, 10]), (77, 77, 77))
        self.assertEqual(tuple(out[200, 200]), ac.COLORS["BLUE"])


class AppStepTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = ac.AirCanvasApp(FakeTracker(), self.tmp.name)

    def tearDown(self):
        if self.app.writer is not None:
            self.app.writer.release()
        self.tmp.cleanup()

    def test_draw_gesture_paints_and_select_does_not(self):
        for x in range(200, 400, 20):
            self.app.step((x, 300), "SELECT")
        self.assertFalse(self.app.canvas.has_ink())
        for x in range(200, 400, 20):
            self.app.step((x, 300), "DRAW")
        self.assertTrue(self.app.canvas.has_ink())

    def test_lifting_the_pen_breaks_the_stroke(self):
        self.app.step((200, 300), "DRAW")
        self.app.step((220, 300), "DRAW")
        self.app.step(None, "NONE")
        self.app.step((400, 400), "DRAW")
        # no line was drawn across the gap
        self.assertFalse(self.app.canvas.layer[350, 300].any())

    def test_button_fires_once_per_entry(self):
        self.app.step((320, 30), "SELECT")  # GREEN
        self.assertEqual(self.app.color_name, "GREEN")
        size = self.app.brush_size
        for _ in range(5):
            self.app.step((50, 180), "SELECT")  # BRUSH+ held
        self.assertEqual(self.app.brush_size, size + ac.BRUSH_STEP)

    def test_eraser_removes_ink(self):
        self.app.step((200, 300), "DRAW")
        self.app.step((400, 300), "DRAW")
        self.app.step(None, "NONE")
        self.app.press(ac.ERASER)
        self.app.step((200, 300), "DRAW")
        self.app.step((400, 300), "DRAW")
        self.assertFalse(self.app.canvas.layer[300, 300].any())

    def test_save_writes_png_on_white(self):
        self.assertIsNone(self.app.save_drawing())
        self.app.step((200, 300), "DRAW")
        self.app.step((400, 300), "DRAW")
        path = self.app.save_drawing()
        img = cv2.imread(path)
        self.assertEqual(img.shape, (ac.FRAME_H, ac.FRAME_W, 3))
        self.assertEqual(tuple(img[5, 5]), (255, 255, 255))
        self.assertFalse(self.app.canvas.dirty)

    def test_recording_creates_mp4(self):
        self.app.toggle_recording()
        self.assertIsNotNone(self.app.writer)
        frame = np.zeros((ac.FRAME_H, ac.FRAME_W, 3), np.uint8)
        for _ in range(5):
            self.app.writer.write(frame)
        self.app.toggle_recording()
        files = [f for f in os.listdir(self.tmp.name) if f.endswith(".mp4")]
        self.assertEqual(len(files), 1)
        self.assertGreater(os.path.getsize(os.path.join(self.tmp.name, files[0])), 0)

    def test_render_returns_both_windows(self):
        frame = np.zeros((ac.FRAME_H, ac.FRAME_W, 3), np.uint8)
        output, paint = self.app.render(frame, (300, 300), "DRAW", None, 25.0)
        self.assertEqual(output.shape, frame.shape)
        self.assertEqual(paint.shape, frame.shape)


class ColorTrackerTests(TestCase):
    def test_finds_blue_marker_centre(self):
        tracker = ac.ColorTracker(show_controls=False)
        frame = np.full((ac.FRAME_H, ac.FRAME_W, 3), 200, np.uint8)
        cv2.circle(frame, (320, 240), 25, (255, 0, 0), -1)
        centre, radius = tracker.detect(frame)
        self.assertIsNotNone(centre)
        self.assertLess(abs(centre[0] - 320) + abs(centre[1] - 240), 4)
        self.assertGreater(radius, 15)

    def test_ignores_frames_without_marker(self):
        tracker = ac.ColorTracker(show_controls=False)
        frame = np.full((ac.FRAME_H, ac.FRAME_W, 3), 200, np.uint8)
        self.assertEqual(tracker.process(frame), (None, "NONE", None))


@skipUnless(os.path.exists(settings.AIR_CANVAS_MODEL), "hand_landmarker.task not downloaded")
class HandTrackerTests(TestCase):
    def test_model_loads_and_handles_empty_frame(self):
        tracker = ac.HandTracker(str(settings.AIR_CANVAS_MODEL))
        try:
            frame = np.zeros((ac.FRAME_H, ac.FRAME_W, 3), np.uint8)
            self.assertEqual(tracker.process(frame), (None, "NONE", None))
        finally:
            tracker.close()


class LoadDrawingTests(TestCase):
    def test_saved_png_round_trips_into_canvas(self):
        original = ac.Canvas()
        original.line((100, 200), (300, 200), ac.COLORS["RED"], 9)
        reloaded = ac.Canvas()
        reloaded.load(original.on_white())
        self.assertEqual(tuple(reloaded.layer[200, 200]), ac.COLORS["RED"])
        self.assertFalse(reloaded.layer[10, 10].any())
        self.assertFalse(reloaded.dirty)

    def test_load_resizes_other_sizes(self):
        c = ac.Canvas()
        img = np.full((240, 320, 3), 255, np.uint8)
        cv2.circle(img, (160, 120), 20, (0, 255, 0), -1)
        c.load(img)
        self.assertEqual(c.layer.shape, (ac.FRAME_H, ac.FRAME_W, 3))
        self.assertTrue(c.has_ink())

    def test_app_reports_unreadable_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = ac.AirCanvasApp(FakeTracker(), tmp)
            self.assertFalse(app.load_drawing(os.path.join(tmp, "missing.png")))


class LowLightTests(TestCase):
    def test_enhancement_brightens_dark_frames(self):
        rng = np.random.default_rng(0)
        dark = rng.integers(0, 40, (ac.FRAME_H, ac.FRAME_W, 3), dtype=np.uint8)
        out = ac.enhance_low_light(dark)
        self.assertEqual(out.shape, dark.shape)
        self.assertGreater(out.mean(), dark.mean())

    def test_l_key_toggles(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = ac.AirCanvasApp(FakeTracker(), tmp)
            self.assertTrue(app.handle_key(ord("l")))
            self.assertTrue(app.enhance)


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.released = False

    def read(self):
        if self.frames > 0:
            self.frames -= 1
            time.sleep(0.005)
            return True, np.zeros((ac.FRAME_H, ac.FRAME_W, 3), np.uint8)
        time.sleep(0.005)
        return False, None

    def release(self):
        self.released = True


class ThreadedCameraTests(TestCase):
    def test_reconnects_after_camera_stops(self):
        captures = [FakeCapture(5), FakeCapture(10_000)]
        opened = []

        def opener(_index):
            cap = captures[len(opened)] if len(opened) < len(captures) else None
            opened.append(cap)
            return cap

        cam = ac.ThreadedCamera(0, opener=opener)
        cam.LOST_AFTER = 0.1
        self.assertTrue(cam.start())
        try:
            self.assertTrue(_wait(lambda: len(opened) >= 2 and cam.latest()[0] > 10))
            self.assertTrue(captures[0].released)
            self.assertFalse(cam.lost)
        finally:
            cam.release()

    def test_start_fails_without_camera(self):
        self.assertFalse(ac.ThreadedCamera(0, opener=lambda _i: None).start())

    def test_run_exits_with_code_2_without_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = ac.AirCanvasApp(FakeTracker(), tmp)
            self.assertEqual(app.run(camera=ac.ThreadedCamera(0, opener=lambda _i: None)), 2)


class HeartbeatTests(TestCase):
    def test_heartbeat_written_and_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            beat = os.path.join(tmp, ".heartbeat")
            app = ac.AirCanvasApp(FakeTracker(), tmp, heartbeat_file=beat)
            app.beat(force=True)
            pid, _stamp = open(beat).read().split()
            self.assertEqual(int(pid), os.getpid())
            app.clear_heartbeat()
            self.assertFalse(os.path.exists(beat))


def _wait(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False
