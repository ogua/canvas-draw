"""Tests for shape tidying, air writing, metrics and the accuracy test."""

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from unittest import TestCase

import cv2
import numpy as np
from django.contrib.auth.models import User
from django.test import TestCase as DjangoTestCase, override_settings
from django.urls import reverse

import air_canvas_ml as ac
from aircanvas.models import Project, SavedProject, SessionMetrics
from aircanvas.services import sync_saved_items
from canvas_engine import accuracy, handwriting as hw
from canvas_engine.metrics import SessionMetrics as EngineMetrics, lighting_label
from canvas_engine.shapes import classify_shape

RNG = np.random.default_rng(7)


def wobbly(points, noise=2.0):
    pts = np.asarray(points, dtype=np.float64)
    return [tuple(p) for p in pts + RNG.normal(0, noise, pts.shape)]


def circle_pts(cx, cy, r, n=60, sweep=1.0):
    return [(cx + r * math.cos(2 * math.pi * sweep * i / n), cy + r * math.sin(2 * math.pi * sweep * i / n))
            for i in range(n + 1)]


def polyline(corners, per_side=15):
    pts = []
    for (x1, y1), (x2, y2) in zip(corners, corners[1:]):
        for t in np.linspace(0, 1, per_side, endpoint=False):
            pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    pts.append(corners[-1])
    return pts


class ShapeTests(TestCase):
    def test_line(self):
        shape = classify_shape(wobbly([(100 + i * 10, 200 + i * 2) for i in range(30)]))
        self.assertEqual(shape.kind, "line")

    def test_circle(self):
        shape = classify_shape(wobbly(circle_pts(300, 250, 80)))
        self.assertEqual(shape.kind, "circle")
        self.assertLess(abs(shape.params["radius"] - 80), 6)

    def test_ellipse(self):
        pts = [(300 + 120 * math.cos(t), 250 + 50 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 70)]
        self.assertEqual(classify_shape(wobbly(pts)).kind, "ellipse")

    def test_triangle(self):
        shape = classify_shape(wobbly(polyline([(200, 350), (300, 150), (400, 350), (200, 350)])))
        self.assertEqual(shape.kind, "triangle")

    def test_rectangle_snaps_level(self):
        shape = classify_shape(wobbly(polyline([(150, 150), (450, 150), (450, 330), (150, 330), (150, 150)])))
        self.assertEqual(shape.kind, "rectangle")
        xs = sorted({p[0] for p in shape.params["points"]})
        self.assertEqual(len(xs), 2)  # axis-aligned

    def test_scribble_and_tiny_strokes_stay_freehand(self):
        self.assertIsNone(classify_shape([(10, 10), (12, 11), (13, 12)]))
        zigzag = [(100 + i * 8, 200 + (40 if i % 2 else -40)) for i in range(20)]
        self.assertIsNone(classify_shape(zigzag))


class HandwritingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recognizer = hw.Recognizer()

    def strokes_for(self, ch, font=cv2.FONT_HERSHEY_SIMPLEX, scale=3.0, angle=0.0):
        mask = hw.glyph_mask(ch, font, scale, angle)
        ys, xs = np.nonzero(mask)
        return [[(x, y)] for x, y in zip(xs, ys)]

    def test_reads_unseen_font(self):
        correct = sum(self.recognizer.recognize(self.strokes_for(ch, cv2.FONT_HERSHEY_COMPLEX)).label == ch
                      for ch in hw.ALPHABET)
        self.assertGreaterEqual(correct / len(hw.ALPHABET), 0.9)

    def test_reads_written_strokes(self):
        # 'L' and 'T' written as pen strokes, as the air canvas produces them
        self.assertEqual(self.recognizer.recognize([[(100, 50), (100, 200)], [(100, 200), (180, 200)]]).label, "L")
        self.assertEqual(self.recognizer.recognize([[(60, 50), (200, 50)], [(130, 50), (130, 220)]]).label, "T")

    def test_learning_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hw.json")
            rec = hw.Recognizer(path)
            odd = [[(0, 0), (40, 40), (0, 80), (40, 120)]]  # a personal squiggle for 'Z'
            self.assertTrue(rec.learn("z", odd))
            self.assertFalse(rec.learn("?", odd))
            self.assertEqual(rec.recognize(odd).label, "Z")
            self.assertEqual(hw.Recognizer(path).recognize(odd).label, "Z")

    def test_empty_input(self):
        self.assertIsNone(self.recognizer.recognize([]))


class MetricsTests(TestCase):
    def test_summary_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "metrics.json")
            m = EngineMetrics(path, mode="hand")
            frame = np.full((480, 640, 3), 30, np.uint8)
            import time
            for i in range(20):
                m.frame(frame, time.monotonic() - 0.04, 0.02, 0.005, "DRAW", i % 2 == 0)
            m.shape("circle")
            m.event("char_recognized")
            m.maybe_write(force=True)
            data = json.load(open(path))
        self.assertEqual(data["frames"], 20)
        self.assertGreater(data["fps"], 0)
        self.assertEqual(data["detection_rate"], 0.5)
        self.assertGreaterEqual(data["latency_ms"]["mean"], 40)
        self.assertAlmostEqual(data["tracking_ms"]["mean"], 20, delta=0.5)
        self.assertEqual(data["lighting"], "low")
        self.assertEqual(data["shapes"], {"circle": 1})
        self.assertIn("opencv", data["system"])

    def test_lighting_labels(self):
        self.assertEqual(lighting_label(None), "unknown")
        self.assertEqual(lighting_label(50), "low")
        self.assertEqual(lighting_label(120), "normal")
        self.assertEqual(lighting_label(200), "bright")


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class AccuracyTestTests(TestCase):
    def test_hits_misses_and_jitter(self):
        clock = FakeClock()
        test = accuracy.AccuracyTest(targets=[(100, 100), (300, 300)], clock=clock)
        # Target 1: reached after 2 s, held steady-ish for 1 s.
        clock.t = 2.0
        for i in range(12):
            raw = (100 + (3 if i % 2 else -3), 100)
            test.update(raw, (101, 100))
            clock.t += 0.1
        self.assertEqual(test.index, 1)
        # Target 2: never reached -> miss after the timeout.
        clock.t += accuracy.TIMEOUT + 0.1
        test.update(None, None)
        self.assertFalse(test.active)
        s = test.summary()
        self.assertEqual((s["targets"], s["hits"], s["hit_rate"]), (2, 1, 0.5))
        self.assertTrue(s["complete"])
        self.assertAlmostEqual(s["mean_error_px"], 1.0)
        self.assertAlmostEqual(s["mean_acquire_s"], 2.0, delta=0.01)
        self.assertGreater(s["mean_jitter_raw_px"], s["mean_jitter_smoothed_px"])


class FakeTracker:
    def close(self):
        pass


class AppFeatureTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = ac.AirCanvasApp(FakeTracker(), self.tmp.name,
                                   handwriting_file=os.path.join(self.tmp.name, "hw.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def draw(self, points):
        for p in points:
            self.app.step(p, "DRAW")
        self.app.step(None, "NONE")

    def test_shape_mode_replaces_rough_circle(self):
        self.app.press("SHAPE")
        self.draw(wobbly(circle_pts(320, 260, 90), noise=3))
        self.assertEqual(self.app.metrics.shapes["circle"], 1)
        layer = self.app.canvas.layer
        self.assertTrue(layer[260, 320 + 90].any() or layer[260, 320 + 89].any())  # on the clean circle
        self.assertTrue(self.app.canvas.undo())
        self.assertFalse(self.app.canvas.has_ink())

    def test_text_mode_types_letters_and_keeps_canvas_clean(self):
        self.app.press("TEXT")
        self.draw([(200, 120 + i * 10) for i in range(16)])
        self.draw([(200 + i * 10, 270) for i in range(10)])
        self.assertTrue(self.app.pending_strokes)
        self.app.tick(now=self.app.last_pen_up + ac.TEXT_PAUSE + 0.1)
        self.assertEqual(self.app.text, "L")
        self.assertFalse(self.app.canvas.has_ink())
        # Tab, then the right key, corrects and learns
        self.app.handle_key(9)
        self.app.handle_key(ord("v"))
        self.assertEqual(self.app.text, "V")
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "hw.json")))
        self.app.handle_key(32)
        self.app.handle_key(8)
        self.assertEqual(self.app.text, "V")
        path = self.app.save_text()
        self.assertEqual(open(path, encoding="utf-8").read(), "V")

    def test_new_buttons_and_toggles(self):
        self.app.step((50, 390), "SELECT")   # SHAPE button
        self.assertTrue(self.app.shape_mode)
        self.app.step(None, "NONE")
        self.app.step((590, 390), "SELECT")  # TEXT button (turns shapes off)
        self.assertTrue(self.app.text_mode)
        self.assertFalse(self.app.shape_mode)
        frame = np.zeros((ac.FRAME_H, ac.FRAME_W, 3), np.uint8)
        output, _ = self.app.render(frame, None, "NONE", None, 20.0)
        self.assertEqual(output.shape, frame.shape)

    def test_accuracy_test_blocks_drawing(self):
        app = ac.AirCanvasApp(FakeTracker(), self.tmp.name, accuracy_test=True)
        testing, point = app.accuracy_step((320, 260))
        self.assertTrue(testing)
        self.assertEqual(point, (320, 260))
        self.assertFalse(app.canvas.has_ink())


class PerformancePageTests(DjangoTestCase):
    def setUp(self):
        self.media = Path(tempfile.mkdtemp())
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.user = User.objects.create_user("kwame", "k@example.com", "s3cret-pass!")
        self.project = Project.objects.create(user=self.user, title="Session A", mode="hand")
        folder = self.project.output_dir
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps({
            "duration_s": 60, "frames": 1500, "fps": 25.0, "enhance": True,
            "latency_ms": {"mean": 48.5, "p95": 70.1}, "tracking_ms": {"mean": 21.0, "p95": 30},
            "detection_rate": 0.91, "brightness": 120, "lighting": "normal",
            "shapes": {"circle": 2, "line": 1}, "events": {"char_recognized": 10, "char_corrected": 2},
            "accuracy_test": {"hit_rate": 0.889, "mean_error_px": 7.4, "mean_jitter_raw_px": 4.2,
                              "mean_jitter_smoothed_px": 2.1, "mean_acquire_s": 1.8},
        }))
        (folder / "text_1.txt").write_text("HELLO AIR")
        self.client.force_login(self.user)

    def tearDown(self):
        self.override.disable()
        shutil.rmtree(self.media, ignore_errors=True)

    def test_metrics_imported(self):
        sync_saved_items(self.user)
        m = SessionMetrics.objects.get(project=self.project)
        self.assertEqual((m.fps, m.latency_p95_ms, m.shapes_snapped, m.lighting), (25.0, 70.1, 3, "normal"))
        self.assertAlmostEqual(m.recognition_rate, 0.8)
        self.assertEqual(m.accuracy_jitter_smoothed_px, 2.1)

    def test_page_and_csv(self):
        page = self.client.get(reverse("performance"))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "fps-chart")
        self.assertContains(page, "jitter-chart")
        self.assertContains(page, "89%")
        csv_text = self.client.get(reverse("performance_csv")).content.decode()
        header, row = csv_text.strip().splitlines()
        self.assertTrue(header.startswith("session,mode,enhance,lighting"))
        self.assertIn("Session A,hand,1,normal", row)

    def test_incomplete_accuracy_test_ignored(self):
        data = json.loads((self.project.output_dir / "metrics.json").read_text())
        data["accuracy_test"] = {"complete": False, "hit_rate": 0.0}
        m = SessionMetrics.from_summary(self.project, data)
        self.assertIsNone(m.accuracy_hit_rate)

    def test_metrics_private_to_owner(self):
        other = User.objects.create_user("abena", "a@example.com", "s3cret-pass!")
        sync_saved_items(self.user)
        self.client.force_login(other)
        self.assertContains(self.client.get(reverse("performance")), "No measured sessions yet")

    def test_text_shown_in_gallery(self):
        page = self.client.get(reverse("gallery"))
        self.assertContains(page, "HELLO AIR")
        self.assertEqual(SavedProject.objects.get(kind=SavedProject.KIND_TEXT).filename, "text_1.txt")

    def test_empty_page(self):
        SessionMetrics.objects.all().delete()
        shutil.rmtree(self.project.output_dir)
        self.assertContains(self.client.get(reverse("performance")), "No measured sessions yet")
