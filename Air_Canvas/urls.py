from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("authentification.urls")),
    path("live/", include("live.urls")),
    path("", include("aircanvas.urls")),
]
