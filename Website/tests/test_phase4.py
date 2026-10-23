import io
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from Website.app import PAGE_TEXT, create_app
from Website.ai_assistant import AssistantUnavailable, ask_gemini


class PhaseFourTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix=".phase4-test-", dir=Path(__file__).parent)
        self.database = Path(self.temp_dir.name) / "test.sqlite3"
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-four-test-secret",
            "DATABASE": str(self.database),
            "UPLOAD_TEMP_DIR": str(Path(self.temp_dir.name) / "uploads"),
        })
        self.client = self.app.test_client()
        self.register_and_login(self.client)

    def tearDown(self):
        self.temp_dir.cleanup()

    def csrf(self, client=None, path="/dashboard"):
        client = client or self.client
        client.get(path)
        with client.session_transaction() as state:
            return state["csrf_token"]

    def register_and_login(self, client, email="grower@example.com"):
        client.get("/register")
        with client.session_transaction() as state:
            token = state["csrf_token"]
        client.post("/register", data={
            "csrf_token": token, "name": "Farmer One", "identity": email,
            "password": "SafeTomato123", "confirm_password": "SafeTomato123",
        })
        client.get("/login")
        with client.session_transaction() as state:
            token = state["csrf_token"]
        response = client.post("/login", data={
            "csrf_token": token, "identity": email, "password": "SafeTomato123",
        })
        self.assertEqual(response.status_code, 302)

    def add_record(self, farmer_id=1, disease="Early_blight", severity="MEDIUM"):
        connection = sqlite3.connect(self.database)
        try:
            cursor = connection.execute(
                """INSERT INTO analysis_history
                (farmer_id, rgb_disease, rgb_confidence, thermal_severity,
                 thermal_confidence, fusion_assessment, limitations)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (farmer_id, disease, .84, severity, .67, "Independent model predictions.", "Thermal labels are provisional."),
            )
            connection.commit()
            return cursor.lastrowid
        finally:
            connection.close()

    def query_one(self, query, parameters=()):
        connection = sqlite3.connect(self.database)
        try:
            return connection.execute(query, parameters).fetchone()
        finally:
            connection.close()

    @staticmethod
    def image_bytes(fmt):
        image = Image.new("RGB", (20, 20), color=(80, 130, 70))
        result = io.BytesIO()
        image.save(result, format=fmt)
        result.seek(0)
        return result

    def post_pair(self, fusion_result):
        token = self.csrf()
        with patch("Fusion.fusion.late_fusion", return_value=fusion_result):
            return self.client.post("/analyze", data={
                "csrf_token": token,
                "rgb_image": (self.image_bytes("JPEG"), "leaf.jpg"),
                "thermal_image": (self.image_bytes("PNG"), "thermal.png"),
            }, content_type="multipart/form-data", follow_redirects=False)

    @staticmethod
    def valid_result(disease="Early_blight", severity="MEDIUM"):
        return {
            "rgb": {"disease": disease, "confidence": .84, "probabilities": {disease: .84, "Healthy": .16}},
            "thermal": {"severity": severity, "confidence": .67, "probabilities": {"LOW": .1, "MEDIUM": .67, "HIGH": .23}},
            "fusion": {"assessment": "Independent predictions were returned.", "recommendation": "Inspect the plant.", "limitations": "Experimental pseudo-labels."},
        }

    def test_successful_paired_analysis_saves_metadata_without_images(self):
        response = self.post_pair(self.valid_result())
        self.assertEqual(response.status_code, 302)
        row = self.query_one("SELECT rgb_disease, thermal_severity, fusion_assessment, limitations FROM analysis_history")
        self.assertEqual(row, ("Early_blight", "MEDIUM", "Independent predictions were returned.", "Experimental pseudo-labels."))
        self.assertFalse(list((Path(self.temp_dir.name) / "uploads").glob("analysis-*")))

    def test_inference_failure_does_not_create_history_record(self):
        failed = self.valid_result()
        failed["thermal"] = {"error": "model failed"}
        response = self.post_pair(failed)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.query_one("SELECT COUNT(*) FROM analysis_history")[0], 0)

    def test_history_is_user_scoped_and_delete_is_owner_scoped(self):
        record_id = self.add_record()
        second_client = self.app.test_client()
        self.register_and_login(second_client, "second@example.com")
        page = second_client.get("/history")
        self.assertNotIn(b"Early blight", page.data)
        response = second_client.get(f"/history/{record_id}", follow_redirects=True)
        self.assertIn(PAGE_TEXT["en"]["history_missing"].encode(), response.data)
        csrf = self.csrf(second_client, "/history")
        second_client.post(f"/history/{record_id}/delete", data={"csrf_token": csrf})
        self.assertEqual(self.query_one("SELECT COUNT(*) FROM analysis_history WHERE id=?", (record_id,))[0], 1)

    def test_history_pagination_and_owner_delete(self):
        ids = [self.add_record() for _ in range(12)]
        first = self.client.get("/history")
        self.assertIn(b"Page 1 of 2", first.data)
        self.assertIn(b"Next", first.data)
        csrf = self.csrf(self.client, "/history")
        self.client.post(f"/history/{ids[-1]}/delete", data={"csrf_token": csrf})
        self.assertEqual(self.query_one("SELECT COUNT(*) FROM analysis_history")[0], 11)

    def test_analytics_counts_match_database_rows_and_are_private(self):
        self.add_record(disease="Early_blight", severity="HIGH")
        self.add_record(disease="Healthy", severity="LOW")
        page = self.client.get("/analytics").get_data(as_text=True)
        self.assertIn("2", page)
        self.assertIn("Early blight", page)
        self.assertIn("Healthy", page)
        self.assertIn("High", page)
        second = self.app.test_client()
        self.register_and_login(second, "analytics-other@example.com")
        empty = second.get("/analytics").get_data(as_text=True)
        self.assertIn(PAGE_TEXT["en"]["analytics_empty"], empty)
        self.assertNotIn("Early blight", empty)

    def test_empty_analytics_has_no_demo_counts(self):
        page = self.client.get("/analytics").get_data(as_text=True)
        self.assertIn(PAGE_TEXT["en"]["analytics_empty"], page)
        self.assertNotIn("bar-fill", page)

    def test_assistant_requires_login_and_csrf(self):
        anonymous = self.app.test_client()
        self.assertEqual(anonymous.get("/assistant").status_code, 302)
        response = self.client.post("/assistant/chat", json={"question": "How do I inspect leaves?"})
        self.assertEqual(response.status_code, 400)

    def test_assistant_frontend_preserves_csrf_json_and_single_request_contract(self):
        page = self.client.get("/assistant").get_data(as_text=True)
        self.assertIn("X-CSRF-Token", page)
        self.assertIn("JSON.stringify({question, analysis_id:", page)
        self.assertIn("let sending = false", page)
        self.assertIn("if (sending || !question", page)

    @patch("Website.app.ask_gemini", return_value="Check nearby leaves and note changes.")
    def test_assistant_chat_uses_actual_owned_analysis_and_returns_response(self, ask):
        record_id = self.add_record()
        csrf = self.csrf(self.client, "/assistant")
        response = self.client.post("/assistant/chat", json={
            "csrf_token": csrf, "question": "What should I observe?", "analysis_id": record_id,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["answer"], "Check nearby leaves and note changes.")
        self.assertEqual(ask.call_args.args[3]["rgb_disease"], "Early_blight")

    @patch("Website.app.ask_gemini", return_value="A helpful response.")
    def test_assistant_context_is_user_isolated_and_bounded(self, ask):
        token = self.csrf(self.client, "/assistant")
        for number in range(5):
            self.client.post("/assistant/chat", json={"csrf_token": token, "question": f"Question {number}"})
        self.assertLessEqual(len(self.app.extensions["assistant_conversations"][1]), 8)
        second = self.app.test_client()
        self.register_and_login(second, "assistant-other@example.com")
        second_token = self.csrf(second, "/assistant")
        second.post("/assistant/chat", json={"csrf_token": second_token, "question": "Hello"})
        self.assertEqual(ask.call_args.args[1], [])

    def test_assistant_missing_api_key_is_friendly(self):
        token = self.csrf(self.client, "/assistant")
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            response = self.client.post("/assistant/chat", json={"csrf_token": token, "question": "How do I inspect leaves?"})
        self.assertEqual(response.status_code, 503)
        self.assertIn(PAGE_TEXT["en"]["assistant_missing_key"], response.json["error"])

    @patch("Website.app.ask_gemini", side_effect=AssistantUnavailable("model_unavailable", "generation", 404, "NOT_FOUND"))
    def test_assistant_model_failure_has_safe_diagnostics_and_clear_message(self, ask):
        token = self.csrf(self.client, "/assistant")
        with self.assertLogs("Website.app", level="WARNING") as logs:
            response = self.client.post("/assistant/chat", json={
                "csrf_token": token, "question": "What does early blight look like?",
            })
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["error"], PAGE_TEXT["en"]["assistant_model_error"])
        diagnostic = "".join(logs.output)
        self.assertIn("category=model_unavailable", diagnostic)
        self.assertIn("stage=generation", diagnostic)
        self.assertIn("http_status=404", diagnostic)
        self.assertIn("api_status=NOT_FOUND", diagnostic)
        self.assertNotIn("What does early blight", diagnostic)

    @patch("Website.app.ask_gemini", return_value="Try again later.")
    def test_assistant_rejects_long_input_and_throttles(self, ask):
        token = self.csrf(self.client, "/assistant")
        invalid = self.client.post("/assistant/chat", json={"csrf_token": token, "question": "x" * 1201})
        self.assertEqual(invalid.status_code, 400)
        for _ in range(8):
            response = self.client.post("/assistant/chat", json={"csrf_token": token, "question": "How to observe?"})
            self.assertEqual(response.status_code, 200)
        limited = self.client.post("/assistant/chat", json={"csrf_token": token, "question": "Another?"})
        self.assertEqual(limited.status_code, 429)

    def test_clear_conversation_and_logout_remove_server_context(self):
        self.app.extensions["assistant_conversations"][1] = [{"role": "user", "content": "private"}]
        csrf = self.csrf(self.client, "/assistant")
        self.client.post("/assistant/clear", data={"csrf_token": csrf})
        self.assertNotIn(1, self.app.extensions["assistant_conversations"])
        self.app.extensions["assistant_conversations"][1] = [{"role": "user", "content": "private"}]
        csrf = self.csrf(self.client, "/dashboard")
        self.client.post("/logout", data={"csrf_token": csrf})
        self.assertNotIn(1, self.app.extensions["assistant_conversations"])

    def test_about_and_new_pages_translate_into_all_languages(self):
        expected = {"en": "Project objective", "ta": "திட்ட நோக்கம்", "hi": "परियोजना का उद्देश्य"}
        for language, phrase in expected.items():
            csrf = self.csrf(self.client, "/about")
            self.client.post("/language", data={"csrf_token": csrf, "language": language}, follow_redirects=True)
            about = self.client.get("/about")
            assistant = self.client.get("/assistant")
            history = self.client.get("/history")
            analytics = self.client.get("/analytics")
            self.assertIn(phrase.encode(), about.data)
            self.assertIn(PAGE_TEXT[language]["assistant"].encode(), assistant.data)
            self.assertIn(PAGE_TEXT[language]["history"].encode(), history.data)
            self.assertIn(PAGE_TEXT[language]["analytics"].encode(), analytics.data)

    def test_all_new_page_translation_keys_exist_in_each_language(self):
        self.assertEqual(set(PAGE_TEXT["en"]), set(PAGE_TEXT["ta"]))
        self.assertEqual(set(PAGE_TEXT["en"]), set(PAGE_TEXT["hi"]))
        for language in ("en", "ta", "hi"):
            self.assertTrue(all(value.strip() for value in PAGE_TEXT[language].values()))

    @patch("google.genai.Client")
    def test_gemini_generate_content_uses_model_and_sanitized_multilingual_context(self, gemini_client):
        gemini_client.return_value.models.generate_content.return_value.text = "Observe the lower leaves."
        analysis = {
            "rgb_disease": "Early_blight", "rgb_confidence": .8,
            "thermal_severity": "MEDIUM", "thermal_confidence": .6,
            "fusion_assessment": "Independent outputs.", "limitations": "Pseudo-labels.",
            "farmer_name": "must not be forwarded", "image_path": "private.jpg",
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "test-model", "GEMINI_TIMEOUT_SECONDS": "12"}):
            answer = ask_gemini("What should I observe?", [{"role": "user", "content": "Earlier question"}], "ta", analysis)
        self.assertEqual(answer, "Observe the lower leaves.")
        args = gemini_client.return_value.models.generate_content.call_args.kwargs
        self.assertEqual(args["model"], "test-model")
        self.assertEqual(gemini_client.call_args.kwargs["api_key"], "test-key")
        self.assertEqual(gemini_client.call_args.kwargs["http_options"], {"timeout": 12000})
        self.assertIn("Tamil", args["config"]["system_instruction"])
        self.assertEqual(args["config"]["max_output_tokens"], 1400)
        self.assertNotIn("must not be forwarded", str(args["contents"]))
        self.assertNotIn("private.jpg", str(args["contents"]))
        self.assertIn("Early_blight", str(args["contents"]))
        self.assertEqual(args["contents"][1]["role"], "user")
        gemini_client.return_value.close.assert_called_once_with()

    @patch("google.genai.Client")
    def test_gemini_returns_complete_long_text(self, gemini_client):
        answer = "A complete explanation. " * 399 + "A complete explanation."
        gemini_client.return_value.models.generate_content.return_value.text = answer
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            self.assertEqual(ask_gemini("Can you explain?", [], "en"), answer)

    @patch("google.genai.Client")
    def test_gemini_followup_preserves_previous_turns(self, gemini_client):
        gemini_client.return_value.models.generate_content.return_value.text = "Look for expanding spots."
        history = [
            {"role": "user", "content": "What does early blight look like?"},
            {"role": "assistant", "content": "Older leaves may develop spots."},
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            ask_gemini("What should I do next?", history, "en")
        contents = gemini_client.return_value.models.generate_content.call_args.kwargs["contents"]
        self.assertEqual([turn["role"] for turn in contents], ["user", "model", "user"])
        self.assertIn("What should I do next?", contents[-1]["parts"][0]["text"])

    @patch("google.genai.Client")
    def test_gemini_timeout_network_rate_limit_and_bad_responses_are_safe(self, gemini_client):
        scenarios = [
            (TimeoutError("secret-key detail"), "timeout"),
            (ConnectionError("secret-key detail"), "network"),
        ]
        for failure, expected in scenarios:
            with self.subTest(expected=expected):
                gemini_client.return_value.models.generate_content.side_effect = failure
                with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
                    with self.assertRaises(AssistantUnavailable) as raised:
                        ask_gemini("Question", [], "en")
                self.assertEqual(str(raised.exception), expected)
                self.assertNotIn("secret-key", str(raised.exception))

        quota_error = RuntimeError("quota private details")
        quota_error.code = 429
        quota_error.status = "RESOURCE_EXHAUSTED"
        quota_error.message = "Quota exceeded for this project."
        gemini_client.return_value.models.generate_content.side_effect = quota_error
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(AssistantUnavailable) as raised:
                ask_gemini("Question", [], "en")
        self.assertEqual(str(raised.exception), "quota")
        self.assertEqual(raised.exception.stage, "generation")
        self.assertEqual(raised.exception.http_status, 429)
        self.assertEqual(raised.exception.api_status, "RESOURCE_EXHAUSTED")

        credentials_error = RuntimeError("private API key detail")
        credentials_error.code = 400
        credentials_error.status = "INVALID_ARGUMENT"
        credentials_error.message = "API key not valid. Please pass a valid API key."
        gemini_client.return_value.models.generate_content.side_effect = credentials_error
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(AssistantUnavailable) as raised:
                ask_gemini("Question", [], "en")
        self.assertEqual(str(raised.exception), "invalid_credentials")

        model_error = RuntimeError("private model detail")
        model_error.code = 404
        model_error.status = "NOT_FOUND"
        model_error.message = "Model unavailable."
        gemini_client.return_value.models.generate_content.side_effect = model_error
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(AssistantUnavailable) as raised:
                ask_gemini("Question", [], "en")
        self.assertEqual(str(raised.exception), "model_unavailable")

        permission_error = RuntimeError("private permissions detail")
        permission_error.code = 403
        permission_error.status = "PERMISSION_DENIED"
        gemini_client.return_value.models.generate_content.side_effect = permission_error
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(AssistantUnavailable) as raised:
                ask_gemini("Question", [], "en")
        self.assertEqual(str(raised.exception), "permission")

        gemini_client.return_value.models.generate_content.side_effect = None
        gemini_client.return_value.models.generate_content.return_value.text = None
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(AssistantUnavailable) as raised:
                ask_gemini("Question", [], "en")
        self.assertEqual(str(raised.exception), "empty_response")

    @patch("google.genai.Client")
    def test_gemini_provider_error_does_not_leak_api_secret_to_logs_or_response(self, gemini_client):
        secret = "test-secret-never-log-this"
        gemini_client.return_value.models.generate_content.side_effect = RuntimeError(secret)
        token = self.csrf(self.client, "/assistant")
        with patch.dict(os.environ, {"GEMINI_API_KEY": secret}):
            with self.assertLogs("Website.app", level="WARNING") as logs:
                response = self.client.post("/assistant/chat", json={
                    "csrf_token": token, "question": "How can I prevent disease?",
                })
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(secret, response.get_data(as_text=True))
        self.assertNotIn(secret, "".join(logs.output))
        diagnostic = "".join(logs.output)
        self.assertIn("category=provider", diagnostic)
        self.assertIn("stage=generation", diagnostic)
        self.assertIn("http_status=None", diagnostic)

    @patch("google.genai.Client")
    def test_gemini_answers_questions_in_selected_languages(self, gemini_client):
        for language, expected in (("en", "English"), ("ta", "Tamil"), ("hi", "Hindi")):
            with self.subTest(language=language):
                gemini_client.return_value.models.generate_content.return_value.text = "Helpful answer"
                with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
                    ask_gemini("How do I prevent disease?", [], language)
                config = gemini_client.return_value.models.generate_content.call_args.kwargs["config"]
                self.assertIn(expected, config["system_instruction"])

    def test_assistant_empty_question_is_rejected(self):
        token = self.csrf(self.client, "/assistant")
        response = self.client.post("/assistant/chat", json={"csrf_token": token, "question": "  "})
        self.assertEqual(response.status_code, 400)

    @patch("google.genai.Client")
    def test_gemini_timeout_is_converted_to_safe_operational_error(self, gemini_client):
        gemini_client.return_value.models.generate_content.side_effect = TimeoutError("sensitive provider detail")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaises(AssistantUnavailable) as raised:
                ask_gemini("Question", [], "en")
        self.assertEqual(str(raised.exception), "timeout")
        self.assertNotIn("sensitive", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
