import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from Website.app import MAX_IMAGE_SIZE, create_app


class AnalysisUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            prefix=".analysis-test-", dir=Path(__file__).parent
        )
        self.root = Path(self.temp_dir.name)
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-only-secret-key",
                "DATABASE": str(self.root / "test.sqlite3"),
                "UPLOAD_TEMP_DIR": str(self.root / "uploads"),
                "MAX_CONTENT_LENGTH": 20 * 1024 * 1024,
            }
        )
        self.client = self.app.test_client()
        self.client.get("/login")
        with self.client.session_transaction() as state:
            state["farmer_id"] = 17
        self.client.get("/dashboard")
        with self.client.session_transaction() as state:
            self.csrf = state["csrf_token"]

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def image_bytes(image_format):
        output = io.BytesIO()
        Image.new("RGB", (24, 24), color=(40, 120, 60)).save(
            output, format=image_format
        )
        return output.getvalue()

    def post_pair(self, rgb=None, thermal=None, follow_redirects=True):
        data = {"csrf_token": self.csrf}
        if rgb is not None:
            data["rgb_image"] = rgb
        if thermal is not None:
            data["thermal_image"] = thermal
        return self.client.post(
            "/analyze",
            data=data,
            content_type="multipart/form-data",
            follow_redirects=follow_redirects,
        )

    def fake_result(self):
        return {
            "rgb": {
                "disease": "Healthy",
                "confidence": 0.9,
                "probabilities": {"Healthy": 0.9, "Early_blight": 0.1},
            },
            "thermal": {
                "severity": "MEDIUM",
                "confidence": 0.8,
                "probabilities": {"LOW": 0.1, "MEDIUM": 0.8, "HIGH": 0.1},
            },
            "fusion": {
                "method": "decision_level_late_fusion",
                "assessment": "Independent predictions were returned.",
                "recommendation": "Inspect the leaf.",
                "limitations": "Independent outputs; not a joint classifier.",
            },
        }

    def test_authenticated_dashboard_shows_two_uploads(self):
        page = self.client.get("/dashboard")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'name="rgb_image"', page.data)
        self.assertIn(b'name="thermal_image"', page.data)
        self.assertIn(b"accept=\".jpg,.jpeg,.png", page.data)

    def test_analysis_page_requires_login(self):
        anonymous = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-only-secret-key",
                "DATABASE": str(self.root / "anonymous.sqlite3"),
            }
        ).test_client()
        response = anonymous.get("/analysis/unavailable")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)
        response = anonymous.post("/analyze", data={})
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)

    def test_upload_requires_csrf_token(self):
        response = self.client.post("/analyze", data={})
        self.assertEqual(response.status_code, 400)

    @patch("Fusion.fusion.late_fusion")
    def test_analysis_result_is_private_to_the_farmer_who_created_it(self, fusion):
        fusion.return_value = self.fake_result()
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
            follow_redirects=False,
        )
        other_farmer = self.app.test_client()
        other_farmer.get("/login")
        with other_farmer.session_transaction() as state:
            state["farmer_id"] = 99
        response = other_farmer.get(response.location)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/dashboard", response.location)

    @patch("Fusion.fusion.late_fusion")
    def test_clear_button_removes_saved_result(self, fusion):
        fusion.return_value = self.fake_result()
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
            follow_redirects=False,
        )
        result_url = response.location
        result_id = result_url.rsplit("/", 1)[-1]
        with self.client.session_transaction() as state:
            csrf = state["csrf_token"]
        response = self.client.post(
            f"{result_url}/clear",
            data={"csrf_token": csrf},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 302)
        self.assertNotIn(result_id, self.app.extensions["analysis_results"])
        response = self.client.get(result_url, follow_redirects=True)
        self.assertIn(b"This analysis is no longer available", response.data)

    @patch("Fusion.fusion.late_fusion")
    def test_valid_pair_runs_fusion_and_shows_both_results(self, fusion):
        fusion.return_value = self.fake_result()
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "leaf-thermal.png"),
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Healthy", response.data)
        self.assertIn(b"MEDIUM", response.data)
        self.assertIn(b"Independent predictions were returned.", response.data)
        self.assertIn(b"Farmer Recommendations", response.data)
        self.assertIn(b"Continue routine plant checks", response.data)
        self.assertIn(b"The model did not detect a listed disease", response.data)
        self.assertEqual(fusion.call_count, 1)
        self.assertFalse(list((self.root / "uploads").glob("analysis-*")))

    @patch("Fusion.fusion.predict_from_image_path")
    @patch("Fusion.fusion.predict_image")
    def test_uploaded_paths_reach_both_predictors_and_outputs_are_rendered(
        self, rgb_predictor, thermal_predictor
    ):
        def predict_rgb(path):
            path = Path(path)
            self.assertTrue(path.is_file())
            with Image.open(path) as image:
                self.assertEqual(image.format, "JPEG")
            return {
                "class_name": "Healthy",
                "confidence": 0.93,
                "probabilities": {"Healthy": 0.93, "Early_blight": 0.07},
            }

        def predict_thermal(path):
            path = Path(path)
            self.assertTrue(path.is_file())
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
            return {
                "label": "MEDIUM",
                "confidence": 0.81,
                "probabilities": [0.08, 0.81, 0.11],
                "predicted_index": 1,
            }

        rgb_predictor.side_effect = predict_rgb
        thermal_predictor.side_effect = predict_thermal
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
        )
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Healthy", page)
        self.assertIn("93.0%", page)
        self.assertIn("Early blight", page)
        self.assertIn("MEDIUM", page)
        self.assertIn("81.0%", page)
        self.assertIn("LOW", page)
        self.assertIn("were both returned by their independent models", page)
        self.assertIn("not combined into a validated joint classifier", page)
        self.assertTrue(page.count("data:image/jpeg;base64,") >= 2)
        self.assertEqual(rgb_predictor.call_count, 1)
        self.assertEqual(thermal_predictor.call_count, 1)
        self.assertFalse(list((self.root / "uploads").glob("analysis-*")))

    @patch("Fusion.fusion.predict_from_image_path", side_effect=RuntimeError("model load diagnostic"))
    @patch("Fusion.fusion.predict_image", return_value={
        "class_name": "Healthy",
        "confidence": 0.9,
        "probabilities": {"Healthy": 0.9, "Early_blight": 0.1},
    })
    def test_fusion_caught_inference_error_is_logged_and_never_fabricated(
        self, _rgb, _thermal
    ):
        with self.assertLogs("Website.app", level="ERROR"):
            response = self.post_pair(
                (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
                (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
            )
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Healthy", page)
        self.assertIn("Thermal prediction could not be completed", page)
        self.assertIn("Combined assessment is incomplete", page)
        self.assertNotIn("model load diagnostic", page)
        self.assertFalse(list((self.root / "uploads").glob("analysis-*")))

    @patch("Fusion.fusion.late_fusion", return_value={"rgb": {}, "thermal": {}, "fusion": {}})
    def test_missing_prediction_fields_are_logged_and_shown_as_unavailable(self, _fusion):
        with self.assertLogs("Website.app", level="ERROR"):
            response = self.post_pair(
                (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
                (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
            )
        self.assertIn(b"RGB prediction could not be completed", response.data)
        self.assertIn(b"Thermal prediction could not be completed", response.data)
        self.assertIn(b"Only part of the analysis completed", response.data)

    def test_missing_rgb_image_is_rejected(self):
        response = self.post_pair(
            thermal=(io.BytesIO(self.image_bytes("PNG")), "thermal.png")
        )
        self.assertIn(b"Please choose an RGB image.", response.data)

    def test_missing_thermal_image_is_rejected(self):
        response = self.post_pair(rgb=(io.BytesIO(self.image_bytes("JPEG")), "rgb.jpg"))
        self.assertIn(b"Please choose a thermal image.", response.data)

    def test_unsupported_extension_is_rejected(self):
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.gif"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
        )
        self.assertIn(b"Use a JPG, JPEG, or PNG file", response.data)

    def test_invalid_image_content_is_rejected(self):
        response = self.post_pair(
            (io.BytesIO(b"not an image"), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
        )
        self.assertIn(b"not a valid, decodable image", response.data)

    def test_mismatched_extension_and_content_are_rejected(self):
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("PNG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
        )
        self.assertIn(b"not a valid, decodable image", response.data)

    def test_oversized_image_is_rejected(self):
        response = self.post_pair(
            (io.BytesIO(b"x" * (MAX_IMAGE_SIZE + 1)), "large.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
        )
        self.assertIn(b"Each image must be 8 MB or smaller", response.data)

    @patch("Fusion.fusion.late_fusion", side_effect=RuntimeError("private model detail"))
    def test_model_failure_is_safe_and_logged(self, _fusion):
        with self.assertLogs("Website.app", level="ERROR"):
            response = self.post_pair(
                (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
                (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
            )
        self.assertIn(b"Analysis could not be completed", response.data)
        self.assertNotIn(b"private model detail", response.data)
        self.assertNotIn(str(self.root).encode(), response.data)
        self.assertFalse(list((self.root / "uploads").glob("analysis-*")))

    @patch("Fusion.fusion.late_fusion")
    def test_modality_failure_preserves_other_result(self, fusion):
        result = self.fake_result()
        result["rgb"] = {"error": "internal path and model details"}
        result["fusion"]["assessment"] = "Combined assessment is incomplete."
        fusion.return_value = result
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"RGB prediction could not be completed", response.data)
        self.assertIn(b"MEDIUM", response.data)
        self.assertNotIn(b"internal path and model details", response.data)

    @patch("Fusion.fusion.late_fusion")
    def test_language_switch_keeps_result_and_translates_page(self, fusion):
        fusion.return_value = self.fake_result()
        response = self.post_pair(
            (io.BytesIO(self.image_bytes("JPEG")), "leaf.jpg"),
            (io.BytesIO(self.image_bytes("PNG")), "thermal.png"),
            follow_redirects=False,
        )
        result_url = response.location
        for language, language_code, translated_heading in (
            ("ta", "ta", "பகுப்பாய்வு முடிவுகள்"),
            ("hi", "hi", "विश्लेषण परिणाम"),
        ):
            with self.client.session_transaction() as state:
                language_csrf = state["csrf_token"]
            response = self.client.post(
                "/language",
                data={
                    "csrf_token": language_csrf,
                    "language": language,
                    "next": result_url,
                },
                follow_redirects=True,
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn(f'lang="{language_code}"'.encode(), response.data)
            self.assertIn(translated_heading.encode(), response.data)
            self.assertIn(b"Healthy", response.data)
            if language == "ta":
                self.assertIn("விவசாயிக்கான பரிந்துரைகள்".encode(), response.data)
                self.assertIn("வழக்கமான செடி பரிசோதனையைத் தொடருங்கள்".encode(), response.data)
            else:
                self.assertIn("किसान के लिए सुझाव".encode(), response.data)
                self.assertIn("पौधे की नियमित जाँच जारी रखें".encode(), response.data)
        self.assertEqual(fusion.call_count, 1)


if __name__ == "__main__":
    unittest.main()
