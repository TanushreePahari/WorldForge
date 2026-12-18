
import io
import json
import tempfile

from unittest.mock import patch

from PIL import Image

from django.test import TestCase, Client, override_settings
from django.core.files.uploadedfile import SimpleUploadedFile


@override_settings(
    WORLDFORGE_AGENT_API_KEY="test-agent-secret",
    ALLOWED_HOSTS=["localhost", "127.0.0.1"]
)
class WorldForgeAgentAPITests(TestCase):

    def setUp(self):

        # Create temporary media storage for tests.

        self.temp_media = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp_media.cleanup)

        self.settings_context = override_settings(
            MEDIA_ROOT=self.temp_media.name
        )

        self.settings_context.enable()

        self.addCleanup(self.settings_context.disable)

        # Create Django test client.

        self.client = Client(HTTP_HOST="localhost")

        # Authentication header.

        self.api_headers = {
            "HTTP_X_WORLDFORGE_API_KEY": "test-agent-secret"
        }

    # =====================================
    # HELPER: CREATE TEST ENVIRONMENT IMAGE
    # =====================================

    def create_test_image(self):

        image_buffer = io.BytesIO()

        image = Image.new(
            "RGB",
            (128, 128),
            color=(100, 150, 200)
        )

        image.save(image_buffer, format="PNG")

        image_buffer.seek(0)

        return SimpleUploadedFile(
            "test_environment.png",
            image_buffer.read(),
            content_type="image/png"
        )

    # =====================================
    # HELPER: UPLOAD ENVIRONMENT
    # =====================================

    def upload_test_environment(self):

        response = self.client.post(
            "/api/upload/",
            {
                "image": self.create_test_image()
            }
        )

        self.assertEqual(response.status_code, 201)

        return response

    # =====================================
    # TEST 1: API REJECTS MISSING API KEY
    # =====================================

    def test_missing_api_key(self):

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": "W"}),
            content_type="application/json"
        )

        self.assertEqual(response.status_code, 401)

        self.assertEqual(
            response.json()["error"],
            "Invalid or missing API key."
        )

    # =====================================
    # TEST 2: API REJECTS INVALID API KEY
    # =====================================

    def test_invalid_api_key(self):

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": "W"}),
            content_type="application/json",
            HTTP_X_WORLDFORGE_API_KEY="wrong-secret"
        )

        self.assertEqual(response.status_code, 401)

    # =====================================
    # TEST 3: API ACCEPTS ONLY POST
    # =====================================

    def test_get_request_not_allowed(self):

        response = self.client.get(
            "/api/agent/step/"
        )

        self.assertEqual(response.status_code, 405)

    # =====================================
    # TEST 4: API REJECTS INVALID JSON
    # =====================================

    def test_invalid_json(self):

        response = self.client.post(
            "/api/agent/step/",
            data="{invalid-json",
            content_type="application/json",
            **self.api_headers
        )

        self.assertEqual(response.status_code, 400)

        self.assertEqual(
            response.json()["error"],
            "Invalid JSON request body."
        )

    # =====================================
    # TEST 5: API REJECTS INVALID ACTION
    # =====================================

    def test_invalid_action(self):

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": "X"}),
            content_type="application/json",
            **self.api_headers
        )

        self.assertEqual(response.status_code, 400)

        self.assertIn(
            "Invalid action",
            response.json()["error"]
        )

    # =====================================
    # TEST 6: API REJECTS NON-STRING ACTION
    # =====================================

    def test_non_string_action(self):

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": 123}),
            content_type="application/json",
            **self.api_headers
        )

        self.assertEqual(response.status_code, 400)

    # =====================================
    # TEST 7: API REQUIRES ENVIRONMENT IMAGE
    # =====================================

    def test_missing_environment(self):

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": "W"}),
            content_type="application/json",
            **self.api_headers
        )

        self.assertEqual(response.status_code, 400)

        self.assertEqual(
            response.json()["error"],
            "Please upload an environment image first."
        )

    # =====================================
    # TEST 8: SUCCESSFUL AGENT ACTION
    # =====================================

    @patch("simulator.views.worldforge_ai.predict_next_frame")
    def test_successful_agent_action(self, mock_prediction):

        # Upload environment using the same session.

        self.upload_test_environment()

        # Mock AI prediction to avoid loading the real model.

        mock_prediction.return_value = Image.new(
            "RGB",
            (128, 128),
            color=(200, 100, 50)
        )

        # Send authenticated movement action.

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": "W"}),
            content_type="application/json",
            **self.api_headers
        )

        result = response.json()

        self.assertEqual(response.status_code, 200)

        self.assertEqual(result["status"], "success")

        self.assertEqual(result["action"], "W")

        self.assertEqual(result["action_count"], 1)

        self.assertIsNotNone(result["frame_url"])

        self.assertIsNotNone(
            result["predicted_frame_url"]
        )

        self.assertIsNone(result["prediction_error"])

        mock_prediction.assert_called_once()

    # =====================================
    # TEST 9: SIMULATION CONTINUES IN SESSION
    # =====================================

    @patch("simulator.views.worldforge_ai.predict_next_frame")
    def test_multiple_agent_actions(self, mock_prediction):

        self.upload_test_environment()

        mock_prediction.return_value = Image.new(
            "RGB",
            (128, 128),
            color=(200, 100, 50)
        )

        actions = ["W", "D", "S"]

        for expected_count, action in enumerate(actions, start=1):

            response = self.client.post(
                "/api/agent/step/",
                data=json.dumps({"action": action}),
                content_type="application/json",
                **self.api_headers
            )

            self.assertEqual(response.status_code, 200)

            self.assertEqual(
                response.json()["action_count"],
                expected_count
            )

        self.assertEqual(mock_prediction.call_count, 3)

    # =====================================
    # TEST 10: AI FAILURE DOES NOT STOP SIMULATION
    # =====================================

    @patch("simulator.views.worldforge_ai.predict_next_frame")
    def test_ai_prediction_failure(self, mock_prediction):

        self.upload_test_environment()

        mock_prediction.side_effect = RuntimeError(
            "Test AI prediction failure"
        )

        response = self.client.post(
            "/api/agent/step/",
            data=json.dumps({"action": "W"}),
            content_type="application/json",
            **self.api_headers
        )

        result = response.json()

        self.assertEqual(response.status_code, 200)

        self.assertEqual(result["status"], "success")

        self.assertEqual(result["action_count"], 1)

        self.assertIsNotNone(result["frame_url"])

        self.assertIsNone(result["predicted_frame_url"])

        self.assertIn(
            "Test AI prediction failure",
            result["prediction_error"]
        )
