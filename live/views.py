from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from aircanvas.models import Brush, Color, Project, SavedProject
from aircanvas.services import sync_saved_items

from . import process_manager


def _status(user):
    running = process_manager.running_project(user)
    session = process_manager.get_session(user.id)
    if process_manager.mark_synced_if_finished(user):
        sync_saved_items(user)
    if running is not None:
        project = running
    elif session is not None:
        project = Project.objects.filter(pk=session.project_id).first()
    else:
        project = Project.objects.filter(user=user).first()
    exit_code = None
    if running is None and session is not None:
        exit_code = session.process.poll()
    return {
        "running": running is not None,
        "project": project.title if project else None,
        "exit_code": exit_code,
        "log": process_manager.read_log(project.output_dir) if project else [],
    }


@login_required
def homepage(request):
    load_item = None
    if request.GET.get("load"):
        load_item = SavedProject.objects.filter(
            pk=request.GET["load"], user=request.user, kind=SavedProject.KIND_IMAGE).first()
    return render(request, "live/homepage.html", {
        "status": _status(request.user),
        "mode_choices": Project.MODE_CHOICES,
        "load_item": load_item,
    })


@login_required
@require_POST
def start_script(request):
    if process_manager.running_project(request.user) is not None:
        messages.warning(request, "Air Canvas is already running. Look for the Output and Paint windows.")
        return redirect("live:homepage")

    extra_args = []
    load_item = None
    if request.POST.get("load_item"):
        load_item = get_object_or_404(SavedProject, pk=request.POST["load_item"],
                                      user=request.user, kind=SavedProject.KIND_IMAGE)
        extra_args += ["--load", load_item.file.path]
    if request.POST.get("enhance"):
        extra_args.append("--enhance")
    if request.POST.get("accuracy_test"):
        extra_args.append("--accuracy-test")

    mode = request.POST.get("mode", Project.MODE_HAND)
    if mode not in dict(Project.MODE_CHOICES):
        mode = Project.MODE_HAND
    title = f"Session {timezone.localtime():%d %b %Y, %H:%M}"
    if load_item is not None:
        title += f" (continues {load_item.filename})"
    project = Project.objects.create(user=request.user, title=title, mode=mode)
    project.colors.set(Color.objects.all())
    project.brushes.set(Brush.objects.all())
    try:
        process_manager.start(request.user, project, extra_args)
    except OSError as exc:
        project.delete()
        messages.error(request, f"Could not start Air Canvas: {exc}")
        return redirect("live:homepage")
    messages.success(request, "Air Canvas started. The camera windows will open in a few seconds.")
    return redirect("live:homepage")


@login_required
@require_POST
def stop_script(request):
    if process_manager.stop(request.user):
        added = sync_saved_items(request.user)
        note = f" {added} new item(s) added to your gallery." if added else ""
        messages.success(request, "Air Canvas stopped." + note)
    else:
        messages.info(request, "Air Canvas is not running.")
    return redirect("live:homepage")


@login_required
def status(request):
    return JsonResponse(_status(request.user))
