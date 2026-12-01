import json
from pathlib import Path

from django.conf import settings

from .models import Project, SavedProject, SessionMetrics

KIND_BY_SUFFIX = {
    ".png": SavedProject.KIND_IMAGE,
    ".mp4": SavedProject.KIND_VIDEO,
    ".txt": SavedProject.KIND_TEXT,
}
METRICS_FILE = "metrics.json"


def import_metrics(project):
    """Create/refresh the SessionMetrics row from the session's metrics.json."""
    path = Path(project.output_dir) / METRICS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return SessionMetrics.from_summary(project, data)


def sync_saved_items(user):
    """Register files the air canvas engine wrote to the user's project folders.

    The engine runs as a separate process and only writes files, so the web
    app picks them up whenever the gallery, live or performance page is viewed.
    Returns the number of new gallery items.
    """
    media_root = Path(settings.MEDIA_ROOT)
    known = set(SavedProject.objects.filter(user=user).values_list("file", flat=True))
    imported_metrics = set(SessionMetrics.objects.filter(project__user=user).values_list("project_id", flat=True))
    created = 0
    for project in Project.objects.filter(user=user):
        folder = project.output_dir
        if not folder.is_dir():
            continue
        metrics_path = folder / METRICS_FILE
        if metrics_path.exists() and (project.pk not in imported_metrics or _is_newer(metrics_path, project)):
            import_metrics(project)
        for path in sorted(folder.iterdir()):
            kind = KIND_BY_SUFFIX.get(path.suffix.lower())
            if kind is None or path.stat().st_size == 0:
                continue
            name = path.relative_to(media_root).as_posix()
            if name in known:
                continue
            SavedProject.objects.create(user=user, project=project, file=name, kind=kind)
            known.add(name)
            created += 1
    return created


def _is_newer(metrics_path, project):
    """metrics.json is rewritten every few seconds while a session runs."""
    try:
        stored = project.metrics.raw.get("duration_s")
        current = json.loads(metrics_path.read_text(encoding="utf-8")).get("duration_s")
    except (SessionMetrics.DoesNotExist, OSError, ValueError, AttributeError):
        return True
    return current != stored
