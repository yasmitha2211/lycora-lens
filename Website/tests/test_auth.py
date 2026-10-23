import tempfile
import unittest
from pathlib import Path

from Website.app import create_app


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            prefix=".auth-test-", dir=Path(__file__).parent
        )
        self.database = Path(self.temp_dir.name) / "test.sqlite3"
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "test-only-secret-key",
            "DATABASE": str(self.database),
        })
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def token_for(self, path="/register"):
        response = self.client.get(path)
        self.assertEqual(response.status_code, 200)
        with self.client.session_transaction() as state:
            return state["csrf_token"]

    def register(self, identity="farmer@example.com", name="Ravi Kumar", password="TomatoSafe123"):
        token = self.token_for("/register")
        return self.client.post("/register", data={
            "csrf_token": token,
            "name": name,
            "identity": identity,
            "password": password,
            "confirm_password": password,
        }, follow_redirects=True)

    def login(self, identity="farmer@example.com", password="TomatoSafe123"):
        token = self.token_for("/login")
        return self.client.post("/login", data={
            "csrf_token": token,
            "identity": identity,
            "password": password,
        }, follow_redirects=True)

    def test_registration_and_password_is_hashed(self):
        response = self.register()
        self.assertEqual(response.status_code, 200)
        self.assertIn("Your account is ready", response.get_data(as_text=True))
        import sqlite3
        connection = sqlite3.connect(self.database)
        try:
            saved_hash = connection.execute("SELECT password_hash FROM farmers").fetchone()[0]
        finally:
            connection.close()
        self.assertNotEqual(saved_hash, "TomatoSafe123")
        self.assertTrue(saved_hash.startswith("scrypt:"))

    def test_duplicate_registration_has_clear_error(self):
        self.register()
        response = self.register(identity="FARMER@example.com")
        self.assertIn("already exists", response.get_data(as_text=True))

    def test_valid_login_dashboard_and_logout(self):
        self.register()
        response = self.login()
        self.assertEqual(response.status_code, 200)
        self.assertIn("Welcome, Ravi Kumar", response.get_data(as_text=True))
        self.assertIn("Analyze both images", response.get_data(as_text=True))
        token = self.token_for("/dashboard")
        logout_response = self.client.post("/logout", data={"csrf_token": token}, follow_redirects=True)
        self.assertIn("You have signed out", logout_response.get_data(as_text=True))
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

    def test_account_is_available_after_recreating_the_flask_app(self):
        self.register()
        restarted_app = create_app({
            "TESTING": True,
            "SECRET_KEY": "test-only-secret-key",
            "DATABASE": str(self.database),
        })
        restarted_client = restarted_app.test_client()
        restarted_client.get("/login")
        with restarted_client.session_transaction() as state:
            csrf = state["csrf_token"]
        response = restarted_client.post("/login", data={
            "csrf_token": csrf,
            "identity": "farmer@example.com",
            "password": "TomatoSafe123",
        }, follow_redirects=True)
        self.assertIn("Welcome, Ravi Kumar", response.get_data(as_text=True))

    def test_invalid_login_does_not_reveal_password(self):
        self.register()
        response = self.login(password="incorrect secret")
        page = response.get_data(as_text=True)
        self.assertIn("sign-in details were not recognized", page)
        self.assertNotIn("incorrect secret", page)
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

    def test_dashboard_is_protected(self):
        response = self.client.get("/dashboard", follow_redirects=True)
        self.assertIn("Please sign in", response.get_data(as_text=True))

    def test_csrf_required_for_auth_language_and_logout_forms(self):
        self.assertEqual(self.client.post("/register", data={}).status_code, 400)
        self.assertEqual(self.client.post("/login", data={}).status_code, 400)
        self.assertEqual(self.client.post("/language", data={"language": "ta"}).status_code, 400)
        self.register()
        self.login()
        self.assertEqual(self.client.post("/logout", data={}).status_code, 400)

    def test_login_text_is_translated_and_language_persists(self):
        expected = {"en": "Welcome back", "ta": "மீண்டும் வரவேற்கிறோம்", "hi": "वापसी पर स्वागत है"}
        for language, phrase in expected.items():
            token = self.token_for("/login")
            response = self.client.post("/language", data={"csrf_token": token, "language": language}, follow_redirects=True)
            self.assertIn(phrase, response.get_data(as_text=True))
            self.assertIn(f'<html lang="{language}">', response.get_data(as_text=True))
            self.assertIn("name=\"password\"", response.get_data(as_text=True))

    def test_database_unavailable_shows_friendly_message(self):
        bad_parent = Path(self.temp_dir.name) / "regular-file"
        bad_parent.write_text("not a directory", encoding="utf-8")
        unavailable_app = create_app({
            "TESTING": True,
            "SECRET_KEY": "test-only-secret-key",
            "DATABASE": str(bad_parent / "accounts.sqlite3"),
        })
        response = unavailable_app.test_client().get("/login")
        self.assertEqual(response.status_code, 200)
        self.assertIn("could not access account storage", response.get_data(as_text=True))
        self.assertNotIn(str(bad_parent), response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
