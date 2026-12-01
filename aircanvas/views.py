import csv

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import FileResponse, Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .models import SavedProject, SessionMetrics
from .services import sync_saved_items


@login_required
def home(request):
    return render(request, "aircanvas/home.html")


@login_required
def gallery(request):
    sync_saved_items(request.user)
    items = SavedProject.objects.filter(user=request.user).select_related("project")
    return render(request, "aircanvas/gallery.html", {
        "drawings": [i for i in items if i.kind == SavedProject.KIND_IMAGE],
        "recordings": [i for i in items if i.kind == SavedProject.KIND_VIDEO],
        "texts": [i for i in items if i.kind == SavedProject.KIND_TEXT],
    })


@login_required
def item_file(request, pk):
    item = get_object_or_404(SavedProject, pk=pk, user=request.user)
    try:
        handle = item.file.open("rb")
    except FileNotFoundError:
        raise Http404("File no longer exists.")
    return FileResponse(handle, as_attachment="download" in request.GET)


@login_required
@require_POST
def delete_item(request, pk):
    item = get_object_or_404(SavedProject, pk=pk, user=request.user)
    item.file.delete(save=False)
    item.delete()
    messages.success(request, "Item deleted.")
    return redirect("gallery")


def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def _group(metrics, key, order=None):
    groups = {}
    for m in metrics:
        groups.setdefault(key(m), []).append(m)
    rows = []
    rank = (lambda name: order.index(name) if name in order else len(order)) if order else (lambda name: 0)
    for name, items in sorted(groups.items(), key=lambda kv: (rank(kv[0]), kv[0])):
        rows.append({
            "name": name,
            "sessions": len(items),
            "fps": _avg([m.fps for m in items]),
            "latency": _avg([m.latency_mean_ms for m in items]),
            "latency_p95": _avg([m.latency_p95_ms for m in items]),
            "detection": _avg([m.detection_rate for m in items]),
            "error": _avg([m.accuracy_error_px for m in items]),
            "hit_rate": _avg([m.accuracy_hit_rate for m in items]),
        })
    return rows


@login_required
def performance(request):
    sync_saved_items(request.user)
    metrics = list(SessionMetrics.objects.filter(project__user=request.user, frames__gt=0)
                   .select_related("project").order_by("project__created_at"))
    tested = [m for m in metrics if m.accuracy_hit_rate is not None]
    recognized = sum(m.chars_recognized for m in metrics)
    corrected = sum(m.chars_corrected for m in metrics)
    chart = {
        "labels": [f"#{i + 1}" for i in range(len(metrics))],
        "titles": [m.project.title for m in metrics],
        "fps": [m.fps for m in metrics],
        "latency": [m.latency_mean_ms for m in metrics],
        "jitter_labels": [f"#{metrics.index(m) + 1}" for m in tested],
        "jitter_raw": [m.accuracy_jitter_raw_px for m in tested],
        "jitter_smoothed": [m.accuracy_jitter_smoothed_px for m in tested],
    }
    return render(request, "aircanvas/performance.html", {
        "metrics": list(reversed(metrics)),
        "count": len(metrics),
        "summary": {
            "fps": _avg([m.fps for m in metrics]),
            "latency": _avg([m.latency_mean_ms for m in metrics]),
            "detection": _avg([m.detection_rate for m in metrics]),
            "hit_rate": _avg([m.accuracy_hit_rate for m in tested]),
            "error": _avg([m.accuracy_error_px for m in tested]),
            "jitter_raw": _avg([m.accuracy_jitter_raw_px for m in tested]),
            "jitter_smoothed": _avg([m.accuracy_jitter_smoothed_px for m in tested]),
            "tests": len(tested),
            "recognized": recognized,
            "recognition_rate": round(1 - corrected / recognized, 4) if recognized else None,
            "shapes": sum(m.shapes_snapped for m in metrics),
        },
        "by_lighting": _group(metrics, lambda m: m.get_lighting_display(), ["Low", "Normal", "Bright", "Unknown"]),
        "by_mode": _group(metrics, lambda m: m.project.get_mode_display()
                          + (" + low-light enhancement" if m.enhance else "")),
        "chart": chart,
    })


CSV_COLUMNS = [
    ("session", lambda m: m.project.title),
    ("mode", lambda m: m.project.mode),
    ("enhance", lambda m: int(m.enhance)),
    ("lighting", lambda m: m.lighting),
    ("brightness", lambda m: m.brightness),
    ("duration_s", lambda m: m.duration_s),
    ("frames", lambda m: m.frames),
    ("fps", lambda m: m.fps),
    ("latency_mean_ms", lambda m: m.latency_mean_ms),
    ("latency_p95_ms", lambda m: m.latency_p95_ms),
    ("tracking_mean_ms", lambda m: m.tracking_mean_ms),
    ("detection_rate", lambda m: m.detection_rate),
    ("accuracy_hit_rate", lambda m: m.accuracy_hit_rate),
    ("accuracy_error_px", lambda m: m.accuracy_error_px),
    ("jitter_raw_px", lambda m: m.accuracy_jitter_raw_px),
    ("jitter_smoothed_px", lambda m: m.accuracy_jitter_smoothed_px),
    ("acquire_s", lambda m: m.accuracy_acquire_s),
    ("shapes_snapped", lambda m: m.shapes_snapped),
    ("chars_recognized", lambda m: m.chars_recognized),
    ("chars_corrected", lambda m: m.chars_corrected),
]


@login_required
def performance_csv(request):
    sync_saved_items(request.user)
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="air_canvas_performance.csv"'
    writer = csv.writer(response)
    writer.writerow([name for name, _ in CSV_COLUMNS])
    for m in (SessionMetrics.objects.filter(project__user=request.user, frames__gt=0)
              .select_related("project").order_by("project__created_at")):
        writer.writerow(["" if (v := get(m)) is None else v for _, get in CSV_COLUMNS])
    return response
