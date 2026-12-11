"""Smoke tests for the Flask page and JSON endpoint."""
import unittest

try:
    from app.app import create_app
except ModuleNotFoundError as exc:
    if exc.name == "flask":
        create_app = None
    else:
        raise


@unittest.skipIf(create_app is None, "Flask is not installed in this environment")
class FlaskAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_home_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Student Support", response.data)

    def test_health_endpoint_reports_models(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("models", payload)
        self.assertTrue(all(payload["models"].values()))

    def test_api_rejects_empty_ticket(self):
        response = self.client.post("/api/predict", json={"text": ""})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())


if __name__ == "__main__":
    unittest.main()
