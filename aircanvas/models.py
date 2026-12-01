from pathlib import PurePosixPath

from django.conf import settings
from django.db import models


class Color(models.Model):
    name = models.CharField(max_length=30, unique=True)
    hex_value = models.CharField(max_length=7)

    def __str__(self):
        return f"{self.name} ({self.hex_value})"


class Brush(models.Model):
    name = models.CharField(max_length=30)
    size = models.PositiveSmallIntegerField()

    class Meta:
        ordering = ["size"]

    def __str__(self):
        return f"{self.name} ({self.size}px)"


class Project(models.Model):
    """One drawing session started from the Live Control page."""

    MODE_HAND = "hand"
    MODE_COLOR = "color"
    MODE_CHOICES = [
        (MODE_HAND, "Hand tracking (MediaPipe)"),
        (MODE_COLOR, "Colour marker (HSV)"),
    ]

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="projects")
    title = models.CharField(max_length=120)
    mode = models.CharField(max_length=10, choices=MODE_CHOICES, default=MODE_HAND)
    colors = models.ManyToManyField(Color, blank=True, related_name="projects")
    brushes = models.ManyToManyField(Brush, blank=True, related_name="projects")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title

    @property
    def output_dir(self):
        return settings.MEDIA_ROOT / "drawings" / str(self.user_id) / str(self.pk)


class SavedProject(models.Model):
    """A drawing (PNG) or recording (MP4) produced during a project session."""

    KIND_IMAGE = "image"
    KIND_VIDEO = "video"
    KIND_TEXT = "text"
    KIND_CHOICES = [(KIND_IMAGE, "Drawing"), (KIND_VIDEO, "Recording"), (KIND_TEXT, "Air-written text")]

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="saved_projects")
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name="saved_items")
    file = models.FileField(upload_to="drawings/", max_length=255)
    kind = models.CharField(max_length=10, choices=KIND_CHOICES)
    saved_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-saved_at"]

    def __str__(self):
        return f"{self.project.title}: {self.file.name}"

    @property
    def filename(self):
        return PurePosixPath(self.file.name).name

    def read_text(self):
        try:
            with self.file.open("rb") as fh:
                return fh.read().decode("utf-8", errors="replace")
        except FileNotFoundError:
            return ""


class SessionMetrics(models.Model):
    """Performance figures the engine measured during one session (metrics.json)."""

    LIGHTING_CHOICES = [("low", "Low"), ("normal", "Normal"), ("bright", "Bright"), ("unknown", "Unknown")]

    project = models.OneToOneField(Project, on_delete=models.CASCADE, related_name="metrics")
    duration_s = models.FloatField(default=0)
    frames = models.PositiveIntegerField(default=0)
    fps = models.FloatField(null=True)
    latency_mean_ms = models.FloatField(null=True)
    latency_p95_ms = models.FloatField(null=True)
    tracking_mean_ms = models.FloatField(null=True)
    detection_rate = models.FloatField(null=True)
    brightness = models.FloatField(null=True)
    lighting = models.CharField(max_length=10, choices=LIGHTING_CHOICES, default="unknown")
    enhance = models.BooleanField(default=False)
    shapes_snapped = models.PositiveIntegerField(default=0)
    chars_recognized = models.PositiveIntegerField(default=0)
    chars_corrected = models.PositiveIntegerField(default=0)
    accuracy_hit_rate = models.FloatField(null=True)
    accuracy_error_px = models.FloatField(null=True)
    accuracy_jitter_raw_px = models.FloatField(null=True)
    accuracy_jitter_smoothed_px = models.FloatField(null=True)
    accuracy_acquire_s = models.FloatField(null=True)
    raw = models.JSONField(default=dict)

    class Meta:
        ordering = ["-project__created_at"]
        verbose_name_plural = "session metrics"

    def __str__(self):
        return f"Metrics for {self.project}"

    @property
    def recognition_rate(self):
        """Share of recognised characters the user did not have to correct."""
        if not self.chars_recognized:
            return None
        return 1 - self.chars_corrected / self.chars_recognized

    @classmethod
    def from_summary(cls, project, data):
        def get(*keys):
            value = data
            for key in keys:
                if not isinstance(value, dict):
                    return None
                value = value.get(key)
            return value

        events = data.get("events") or {}
        accuracy = data.get("accuracy_test") or {}
        if not accuracy.get("complete", True):
            accuracy = {}  # stopped part-way: not comparable with full tests
        fields = {
            "duration_s": data.get("duration_s") or 0,
            "frames": data.get("frames") or 0,
            "fps": data.get("fps"),
            "latency_mean_ms": get("latency_ms", "mean"),
            "latency_p95_ms": get("latency_ms", "p95"),
            "tracking_mean_ms": get("tracking_ms", "mean"),
            "detection_rate": data.get("detection_rate"),
            "brightness": data.get("brightness"),
            "lighting": data.get("lighting") or "unknown",
            "enhance": bool(data.get("enhance")),
            "shapes_snapped": sum((data.get("shapes") or {}).values()),
            "chars_recognized": events.get("char_recognized", 0),
            "chars_corrected": events.get("char_corrected", 0),
            "accuracy_hit_rate": accuracy.get("hit_rate"),
            "accuracy_error_px": accuracy.get("mean_error_px"),
            "accuracy_jitter_raw_px": accuracy.get("mean_jitter_raw_px"),
            "accuracy_jitter_smoothed_px": accuracy.get("mean_jitter_smoothed_px"),
            "accuracy_acquire_s": accuracy.get("mean_acquire_s"),
            "raw": data,
        }
        obj, _ = cls.objects.update_or_create(project=project, defaults=fields)
        return obj
