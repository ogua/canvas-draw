import shutil
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse

from aircanvas.models import Project, SavedProject
from aircanvas.services import sync_saved_items

from . import process_manager

# Stand-in for air_canvas_ml.py: no camera, but it honours the same contract
# (--output-dir, --stop-file, --heartbeat-file) and saves a drawing on exit.
FAKE_ENGINE = textwrap.dedent("""
    import argparse, os, sys, time
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir"); p.add_argument("--stop-file"); p.add_argument("--heartbeat-file")
    p.add_argument("--mode"); p.add_argument("--load"); p.add_argument("--enhance", action="store_true")
    p.add_argument("--quit-immediately", action="store_true")
    a, _ = p.parse_known_args()
    print("fake engine started", a.mode, "load=" + str(a.load), "enhance=" + str(a.enhance), flush=True)
    def beat():
        with open(a.heartbeat_file, "w") as f:
            f.write(f"{os.getpid()} {time.time():.0f}")
    beat()
    while not a.quit_immediately and not os.path.exists(a.stop_file):
        beat()
        time.sleep(0.05)
    with open(os.path.join(a.output_dir, "drawing_20260101_120000.png"), "wb") as f:
        f.write(b"png")
    os.remove(a.heartbeat_file)
    print("saved on stop", flush=True)
""")


def wait_until(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


class LiveControlTests(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        script = self.tmp / "fake_engine.py"
        script.write_text(FAKE_ENGINE)
        self.override = override_settings(MEDIA_ROOT=self.tmp / "media", AIR_CANVAS_SCRIPT=script)
        self.override.enable()
        self.user = User.objects.create_user("ama", "ama@example.com", "s3cret-pass!")
        self.client.force_login(self.user)

    def tearDown(self):
        process_manager.stop(self.user)
        session = process_manager._sessions.pop(self.user.id, None)
        if session is not None:
            session.process.wait(timeout=5)
            session.log_handle.close()
        self.override.disable()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def log_contains(self, project, text):
        return wait_until(lambda: any(text in line for line in process_manager.read_log(project.output_dir)))

    def test_requires_login(self):
        self.client.logout()
        response = self.client.get(reverse("live:homepage"))
        self.assertRedirects(response, f"{reverse('login')}?next={reverse('live:homepage')}")

    def test_start_and_stop_require_post(self):
        self.assertEqual(self.client.get(reverse("live:start_script")).status_code, 405)
        self.assertEqual(self.client.get(reverse("live:stop_script")).status_code, 405)

    def test_full_session_saves_drawing_to_gallery(self):
        response = self.client.post(reverse("live:start_script"), {"mode": "color", "enhance": "1"})
        self.assertRedirects(response, reverse("live:homepage"))
        project = Project.objects.get(user=self.user)
        self.assertEqual(project.mode, "color")
        self.assertEqual(project.colors.count(), 4)
        self.assertTrue(self.log_contains(project, "enhance=True"))

        status = self.client.get(reverse("live:status")).json()
        self.assertTrue(status["running"])
        self.assertEqual(status["project"], project.title)

        # A second start while running does not launch another engine.
        self.client.post(reverse("live:start_script"))
        self.assertEqual(Project.objects.filter(user=self.user).count(), 1)

        self.client.post(reverse("live:stop_script"))
        self.assertIsNone(process_manager.running_project(self.user))
        item = SavedProject.objects.get(user=self.user)
        self.assertEqual(item.kind, SavedProject.KIND_IMAGE)
        self.assertEqual(item.project, project)
        self.assertFalse((project.output_dir / process_manager.HEARTBEAT).exists())

    def test_engine_is_found_and_stopped_after_server_restart(self):
        self.client.post(reverse("live:start_script"), {"mode": "hand"})
        project = Project.objects.get(user=self.user)
        self.assertTrue(wait_until(lambda: process_manager.heartbeat_alive(project.output_dir)))

        # Simulate the dev server reloading: it forgets the process it started.
        lost = process_manager._sessions.pop(self.user.id)
        try:
            self.assertTrue(self.client.get(reverse("live:status")).json()["running"])
            self.client.post(reverse("live:start_script"))  # still refused
            self.assertEqual(Project.objects.filter(user=self.user).count(), 1)

            self.client.post(reverse("live:stop_script"))
            self.assertIsNotNone(lost.process.wait(timeout=10))
            self.assertFalse(self.client.get(reverse("live:status")).json()["running"])
            self.assertEqual(SavedProject.objects.filter(user=self.user).count(), 1)
        finally:
            lost.log_handle.close()

    def test_drawings_are_imported_when_engine_quits_by_itself(self):
        project = Project.objects.create(user=self.user, title="Quick", mode="hand")
        process_manager.start(self.user, project, ["--quit-immediately"])
        session = process_manager.get_session(self.user.id)
        session.process.wait(timeout=10)

        status = self.client.get(reverse("live:status")).json()
        self.assertFalse(status["running"])
        self.assertEqual(status["exit_code"], 0)
        self.assertEqual(SavedProject.objects.filter(user=self.user).count(), 1)

    def test_continue_a_saved_drawing(self):
        old = Project.objects.create(user=self.user, title="Old", mode="hand")
        old.output_dir.mkdir(parents=True)
        (old.output_dir / "drawing_old.png").write_bytes(b"png")
        sync_saved_items(self.user)
        item = SavedProject.objects.get(user=self.user)

        page = self.client.get(reverse("live:homepage") + f"?load={item.pk}")
        self.assertContains(page, 'name="load_item"')

        self.client.post(reverse("live:start_script"), {"mode": "hand", "load_item": item.pk})
        project = Project.objects.exclude(pk=old.pk).get(user=self.user)
        self.assertIn("continues drawing_old.png", project.title)
        self.assertTrue(self.log_contains(project, "drawing_old.png"))

    def test_cannot_continue_another_users_drawing(self):
        other = User.objects.create_user("esi", "esi@example.com", "s3cret-pass!")
        theirs = Project.objects.create(user=other, title="Theirs")
        theirs.output_dir.mkdir(parents=True)
        (theirs.output_dir / "drawing_x.png").write_bytes(b"png")
        sync_saved_items(other)
        item = SavedProject.objects.get(user=other)

        response = self.client.post(reverse("live:start_script"), {"load_item": item.pk})
        self.assertEqual(response.status_code, 404)
        self.assertFalse(Project.objects.filter(user=self.user).exists())
        self.assertNotContains(self.client.get(reverse("live:homepage") + f"?load={item.pk}"), 'name="load_item"')

    def test_command_uses_current_interpreter(self):
        project = Project.objects.create(user=self.user, title="t", mode="hand")
        cmd = process_manager.build_command(project, ["--enhance"])
        self.assertEqual(cmd[0], sys.executable)
        self.assertIn("--heartbeat-file", cmd)
        self.assertEqual(cmd[cmd.index("--mode") + 1], "hand")
        self.assertEqual(cmd[-1], "--enhance")


class LogTests(TestCase):
    def test_mediapipe_noise_is_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, process_manager.LOG).write_text(
                "INFO: Created TensorFlow Lite XNNPACK delegate for CPU.\n"
                "W0000 00:00:1 landmark_projection_calculator.cc:81] Using NORM_RECT\n"
                "Air Canvas running. Press q in the Output window to quit.\n"
                "Saved drawing_1.png\n")
            self.assertEqual(process_manager.read_log(tmp), [
                "Air Canvas running. Press q in the Output window to quit.", "Saved drawing_1.png"])
