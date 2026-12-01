import shutil
import tempfile
from pathlib import Path

from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Brush, Color, Project, SavedProject
from .services import sync_saved_items


class SeedDataTests(TestCase):
    def test_default_palette_and_brushes_exist(self):
        self.assertEqual(set(Color.objects.values_list("name", flat=True)), {"Blue", "Green", "Red", "Yellow"})
        self.assertTrue(Brush.objects.filter(size=5).exists())


class GalleryTests(TestCase):
    def setUp(self):
        self.media = Path(tempfile.mkdtemp())
        self.override = override_settings(MEDIA_ROOT=self.media)
        self.override.enable()
        self.user = User.objects.create_user("kofi", "kofi@example.com", "s3cret-pass!")
        self.other = User.objects.create_user("esi", "esi@example.com", "s3cret-pass!")
        self.project = Project.objects.create(user=self.user, title="Session 1")
        folder = self.project.output_dir
        folder.mkdir(parents=True)
        (folder / "drawing_1.png").write_bytes(b"\x89PNG fake")
        (folder / "drawing_2.mp4").write_bytes(b"fake mp4")
        (folder / "session.log").write_text("ignored")
        (folder / "empty.png").write_bytes(b"")

    def tearDown(self):
        self.override.disable()
        shutil.rmtree(self.media, ignore_errors=True)

    def test_sync_registers_new_files_once(self):
        self.assertEqual(sync_saved_items(self.user), 2)
        self.assertEqual(sync_saved_items(self.user), 0)
        kinds = set(SavedProject.objects.values_list("kind", flat=True))
        self.assertEqual(kinds, {SavedProject.KIND_IMAGE, SavedProject.KIND_VIDEO})

    def test_gallery_lists_items(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse("gallery"))
        self.assertContains(response, "drawing_2.mp4")
        self.assertEqual(len(response.context["drawings"]), 1)

    def test_files_are_private_to_their_owner(self):
        sync_saved_items(self.user)
        item = SavedProject.objects.get(kind=SavedProject.KIND_IMAGE)
        url = reverse("item_file", args=[item.pk])

        self.client.force_login(self.user)
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(b"".join(response.streaming_content), b"\x89PNG fake")
        response.close()

        self.client.force_login(self.other)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post(reverse("delete_item", args=[item.pk])).status_code, 404)

    def test_delete_removes_record_and_file(self):
        sync_saved_items(self.user)
        item = SavedProject.objects.get(kind=SavedProject.KIND_IMAGE)
        path = Path(item.file.path)
        self.client.force_login(self.user)
        self.client.post(reverse("delete_item", args=[item.pk]))
        self.assertFalse(SavedProject.objects.filter(pk=item.pk).exists())
        self.assertFalse(path.exists())
        # Deleted files are not re-imported by the next sync.
        self.assertEqual(sync_saved_items(self.user), 0)


class HomeTests(TestCase):
    def test_home_requires_login(self):
        self.assertRedirects(self.client.get("/"), "/login/?next=/")
