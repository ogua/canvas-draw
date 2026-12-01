from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("gallery/", views.gallery, name="gallery"),
    path("gallery/<int:pk>/file/", views.item_file, name="item_file"),
    path("performance/", views.performance, name="performance"),
    path("performance/export.csv", views.performance_csv, name="performance_csv"),
    path("gallery/<int:pk>/delete/", views.delete_item, name="delete_item"),
]
