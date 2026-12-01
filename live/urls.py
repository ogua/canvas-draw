from django.urls import path

from . import views

app_name = "live"

urlpatterns = [
    path("", views.homepage, name="homepage"),
    path("start/", views.start_script, name="start_script"),
    path("stop/", views.stop_script, name="stop_script"),
    path("status/", views.status, name="status"),
]
