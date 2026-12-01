"""Starts and stops the air canvas engine (air_canvas_ml.py) per user.

The engine is a separate process, so the web server must not be the only place
that knows it is running: Django's dev server restarts on every code change and
loses its memory. Each session folder therefore holds files that outlive a
restart:

    .heartbeat   "<pid> <unix time>", refreshed every second by the engine
    .stop        created by the web app to ask the engine to save and exit
    session.log  engine output
"""

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from django.conf import settings

STOP_GRACE_SECONDS = 6
HEARTBEAT_STALE_SECONDS = 5
RECENT_PROJECTS_TO_CHECK = 5

HEARTBEAT = ".heartbeat"
STOP = ".stop"
LOG = "session.log"

# MediaPipe / TFLite internals that mean nothing to the person drawing.
LOG_NOISE = ("W0000 ", "I0000 ", "INFO: Created TensorFlow Lite", "WARNING: Logging before InitGoogle")


@dataclass
class Session:
    process: subprocess.Popen
    project_id: int
    output_dir: Path
    log_handle: object = field(repr=False)
    synced: bool = False

    def is_running(self):
        return self.process.poll() is None


_sessions = {}
_lock = threading.Lock()


# ---------------------------------------------------------------- on-disk state

def read_heartbeat(output_dir):
    """Return (pid, unix_time) from a session folder, or None."""
    try:
        pid, stamp = (Path(output_dir) / HEARTBEAT).read_text(encoding="utf-8").split()
        return int(pid), float(stamp)
    except (OSError, ValueError):
        return None


def heartbeat_alive(output_dir):
    beat = read_heartbeat(output_dir)
    return beat is not None and time.time() - beat[1] < HEARTBEAT_STALE_SECONDS


def read_log(output_dir, max_lines=8):
    try:
        lines = (Path(output_dir) / LOG).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    lines = [line for line in lines if line.strip() and not line.startswith(LOG_NOISE)]
    return lines[-max_lines:]


# ---------------------------------------------------------------- queries

def build_command(project, extra_args=()):
    output_dir = Path(project.output_dir)
    return [
        sys.executable, str(settings.AIR_CANVAS_SCRIPT),
        "--mode", project.mode,
        "--camera", str(settings.AIR_CANVAS_CAMERA_INDEX),
        "--model", str(settings.AIR_CANVAS_MODEL),
        "--output-dir", str(output_dir),
        "--stop-file", str(output_dir / STOP),
        "--heartbeat-file", str(output_dir / HEARTBEAT),
        # Handwriting corrections are kept per user, across sessions.
        "--handwriting-file", str(output_dir.parent / "handwriting.json"),
        *extra_args,
    ]


def get_session(user_id):
    with _lock:
        return _sessions.get(user_id)


def running_project(user):
    """The project whose engine is running for this user, or None.

    Checks the process this server started, then falls back to heartbeat
    files so an engine started before a server restart is still found.
    """
    from aircanvas.models import Project

    session = get_session(user.id)
    if session is not None and session.is_running():
        return Project.objects.filter(pk=session.project_id).first()
    for project in Project.objects.filter(user=user)[:RECENT_PROJECTS_TO_CHECK]:
        if heartbeat_alive(project.output_dir):
            return project
    return None


# ---------------------------------------------------------------- commands

def start(user, project, extra_args=()):
    """Launch the engine for this project. Returns False if one is already running."""
    if running_project(user) is not None:
        return False
    with _lock:
        previous = _sessions.pop(user.id, None)
        if previous is not None:
            previous.log_handle.close()
        output_dir = Path(project.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in (STOP, HEARTBEAT):
            (output_dir / name).unlink(missing_ok=True)
        log_handle = open(output_dir / LOG, "w", encoding="utf-8")
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        process = subprocess.Popen(
            build_command(project, extra_args),
            cwd=str(settings.BASE_DIR),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            **kwargs,
        )
        _sessions[user.id] = Session(process, project.pk, output_dir, log_handle)
        return True


def _wait(condition, timeout):
    deadline = time.monotonic() + timeout
    while condition() and time.monotonic() < deadline:
        time.sleep(0.1)
    return not condition()


def _kill_pid(pid):
    try:
        os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
    except (OSError, ValueError):
        pass


def stop(user):
    """Ask the engine to save and exit; force it if it does not respond.

    Returns False when nothing was running.
    """
    project = running_project(user)
    with _lock:
        session = _sessions.pop(user.id, None)
    if project is None:
        if session is not None:
            session.log_handle.close()
        return False

    output_dir = Path(project.output_dir)
    (output_dir / STOP).touch()
    if session is not None and session.project_id == project.pk:
        if not _wait(session.is_running, STOP_GRACE_SECONDS):
            session.process.terminate()
            try:
                session.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                session.process.kill()
    else:
        # Started before a server restart: only the heartbeat file knows its PID.
        if not _wait(lambda: heartbeat_alive(output_dir), STOP_GRACE_SECONDS):
            beat = read_heartbeat(output_dir)
            if beat is not None:
                _kill_pid(beat[0])
    if session is not None:
        session.log_handle.close()
    for name in (STOP, HEARTBEAT):
        (output_dir / name).unlink(missing_ok=True)
    return True


def mark_synced_if_finished(user):
    """True once, when this server's session has ended on its own (q / window
    closed), so the caller can import the new files exactly once."""
    with _lock:
        session = _sessions.get(user.id)
        if session is None or session.synced or session.is_running():
            return False
        session.synced = True
        return True
