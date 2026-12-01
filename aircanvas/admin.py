from django.contrib import admin

from .models import Brush, Color, Project, SavedProject, SessionMetrics


@admin.register(Color)
class ColorAdmin(admin.ModelAdmin):
    list_display = ("name", "hex_value")


@admin.register(Brush)
class BrushAdmin(admin.ModelAdmin):
    list_display = ("name", "size")


@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ("title", "user", "mode", "created_at")
    list_filter = ("mode",)


@admin.register(SessionMetrics)
class SessionMetricsAdmin(admin.ModelAdmin):
    list_display = ("project", "fps", "latency_mean_ms", "detection_rate", "lighting", "accuracy_hit_rate")
    list_filter = ("lighting", "enhance")


@admin.register(SavedProject)
class SavedProjectAdmin(admin.ModelAdmin):
    list_display = ("file", "kind", "project", "user", "saved_at")
    list_filter = ("kind",)
