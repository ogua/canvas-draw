from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse


class AuthTests(TestCase):
    password = "Canvas-2026!"

    def register(self, username="ebenezer", email="eb@example.com"):
        return self.client.post(reverse("register"), {
            "username": username, "email": email,
            "password1": self.password, "password2": self.password,
        })

    def test_register_creates_user_and_logs_in(self):
        response = self.register()
        self.assertRedirects(response, reverse("home"))
        self.assertTrue(User.objects.filter(username="ebenezer", email="eb@example.com").exists())
        self.assertEqual(self.client.get(reverse("home")).status_code, 200)

    def test_duplicate_email_rejected(self):
        self.register()
        self.client.logout()
        response = self.register(username="another", email="EB@example.com")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "already exists")

    def test_login_and_logout(self):
        User.objects.create_user("ama", "ama@example.com", self.password)
        response = self.client.post(reverse("login"), {"username": "ama", "password": self.password}, follow=True)
        self.assertContains(response, "You are now logged in as ama.")
        self.assertEqual(self.client.get(reverse("logout")).status_code, 405)
        self.assertRedirects(self.client.post(reverse("logout")), reverse("login"))
        self.assertEqual(self.client.get(reverse("home")).status_code, 302)

    def test_bad_password_shows_error(self):
        User.objects.create_user("ama", "ama@example.com", self.password)
        response = self.client.post(reverse("login"), {"username": "ama", "password": "wrong"})
        self.assertContains(response, "Please enter a correct username and password")

    def test_login_ignores_external_next(self):
        User.objects.create_user("ama", "ama@example.com", self.password)
        response = self.client.post(reverse("login") + "?next=https://evil.example/",
                                    {"username": "ama", "password": self.password})
        self.assertRedirects(response, reverse("home"))
