import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import requests

from explainer_video.api import (
    APIContractError,
    JobFailedError,
    JobSubmissionError,
    ServiceClient,
)
from explainer_video.config import Settings


PNG_BYTES = b"\x89PNG\r\n\x1a\nvalid-test-png"


class StubResponse:
    def __init__(
        self,
        *,
        status_code=200,
        content=b"",
        payload=None,
        content_type="application/json",
    ):
        self.status_code = status_code
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"HTTP {self.status_code}", response=self
            )

    def json(self):
        return self.payload


class StubSession:
    def __init__(self, *, post_responses=(), get_responses=()):
        self.post_responses = list(post_responses)
        self.get_responses = list(get_responses)
        self.post_calls = []
        self.get_calls = []

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return self.post_responses.pop(0)

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        response = self.get_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def api_settings() -> Settings:
    return replace(
        Settings.from_env(),
        image_api_path="/image-generation",
        image_model="Z-Image-Turbo",
        depth_api_base_url="https://depth.example",
        depth_api_path="/depth-checker",
        depth_api_token="test-depth-token",
    )


def accepted_job(job_id, job_type):
    return StubResponse(
        status_code=202,
        payload={
            "job_id": job_id,
            "job_type": job_type,
            "status": "queued",
        },
    )


def job_status(job_id, job_type, status, **extra):
    return StubResponse(
        payload={
            "job_id": job_id,
            "job_type": job_type,
            "status": status,
            **extra,
        }
    )


def result_response(content=PNG_BYTES):
    return StubResponse(content=content, content_type="image/png")


class ApiTests(unittest.TestCase):
    def test_image_api_submits_and_polls_first_image_on_schedule(self):
        job_id = "aaaaaaaaaaaa"
        session = StubSession(
            post_responses=[accepted_job(job_id, "image")],
            get_responses=[
                job_status(job_id, "image", "running"),
                job_status(job_id, "image", "completed"),
                result_response(),
            ],
        )
        client = ServiceClient(api_settings(), session)

        with patch("explainer_video.api.time.sleep") as sleep:
            result = client.generate_image("test prompt")

        self.assertEqual(result, PNG_BYTES)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [30, 15])
        url, call = session.post_calls[0]
        self.assertEqual(url, "https://depth.example/image-generation")
        self.assertEqual(
            call["json"],
            {
                "model": "Z-Image-Turbo",
                "prompt": "test prompt",
                "size": "1024x576",
                "steps": 4,
            },
        )
        self.assertEqual(call["headers"]["Authorization"], "Bearer test-depth-token")
        self.assertEqual(len(session.post_calls), 1)
        self.assertEqual(
            [call[0] for call in session.get_calls],
            [
                f"https://depth.example/jobs/{job_id}",
                f"https://depth.example/jobs/{job_id}",
                f"https://depth.example/jobs/{job_id}/result",
            ],
        )

    def test_later_image_uses_shorter_poll_schedule(self):
        first_id = "aaaaaaaaaaaa"
        second_id = "bbbbbbbbbbbb"
        session = StubSession(
            post_responses=[
                accepted_job(first_id, "image"),
                accepted_job(second_id, "image"),
            ],
            get_responses=[
                job_status(first_id, "image", "completed"),
                result_response(),
                job_status(second_id, "image", "running"),
                job_status(second_id, "image", "running"),
                job_status(second_id, "image", "running"),
                job_status(second_id, "image", "running"),
                job_status(second_id, "image", "completed"),
                result_response(),
            ],
        )
        client = ServiceClient(api_settings(), session)

        with patch("explainer_video.api.time.sleep") as sleep:
            client.generate_image("first")
            client.generate_image("second")

        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [30, 5, 5, 5, 3, 3],
        )

    def test_existing_project_images_can_start_with_the_warm_schedule(self):
        job_id = "121212121212"
        session = StubSession(
            post_responses=[accepted_job(job_id, "image")],
            get_responses=[
                job_status(job_id, "image", "completed"),
                result_response(),
            ],
        )

        with patch("explainer_video.api.time.sleep") as sleep:
            ServiceClient(api_settings(), session).generate_image(
                "new scene", first_image=False
            )

        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5])

    def test_image_result_may_use_another_decodable_image_encoding(self):
        job_id = "131313131313"
        image_bytes = b"\xff\xd8\xffjpeg-image-bytes"
        session = StubSession(
            post_responses=[accepted_job(job_id, "image")],
            get_responses=[
                job_status(job_id, "image", "completed"),
                StubResponse(content=image_bytes, content_type="image/jpeg"),
            ],
        )

        with patch("explainer_video.api.time.sleep"):
            result = ServiceClient(api_settings(), session).generate_image("prompt")

        self.assertEqual(result, image_bytes)

    def test_depth_job_uploads_image_polls_every_15_seconds_and_downloads_result(self):
        job_id = "cccccccccccc"
        session = StubSession(
            post_responses=[accepted_job(job_id, "depth")],
            get_responses=[
                job_status(job_id, "depth", "running"),
                job_status(job_id, "depth", "completed"),
                result_response(),
            ],
        )

        with patch("explainer_video.api.time.sleep") as sleep:
            result = ServiceClient(api_settings(), session).estimate_depth(
                b"source", "scene.png"
            )

        self.assertEqual(result, PNG_BYTES)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.5, 1.5])
        url, call = session.post_calls[0]
        self.assertEqual(url, "https://depth.example/depth-checker")
        self.assertEqual(call["files"]["file"], ("scene.png", b"source", "image/png"))
        self.assertEqual(call["headers"]["Authorization"], "Bearer test-depth-token")

    def test_resumes_saved_job_without_resubmitting(self):
        job_id = "dddddddddddd"
        session = StubSession(
            get_responses=[
                job_status(job_id, "image", "completed"),
                result_response(),
            ]
        )
        client = ServiceClient(api_settings(), session)

        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "image_job.json"
            state_path.write_text(
                json.dumps(
                    {
                        "job_id": job_id,
                        "job_type": "image",
                        "status": "running",
                        "poll_profile": "first-image",
                        "poll_count": 1,
                    }
                ),
                encoding="utf-8",
            )
            with patch("explainer_video.api.time.sleep") as sleep:
                result = client.generate_image(
                    "same prompt", job_state_path=state_path
                )
            saved_state = json.loads(state_path.read_text(encoding="utf-8"))

        self.assertEqual(result, PNG_BYTES)
        self.assertEqual(session.post_calls, [])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [15])
        self.assertEqual(saved_state["status"], "completed")

    def test_transient_status_server_error_reuses_same_job(self):
        job_id = "eeeeeeeeeeee"
        session = StubSession(
            post_responses=[accepted_job(job_id, "image")],
            get_responses=[
                StubResponse(status_code=503),
                job_status(job_id, "image", "completed"),
                result_response(),
            ],
        )

        with patch("explainer_video.api.time.sleep") as sleep:
            ServiceClient(api_settings(), session).generate_image("prompt")

        self.assertEqual(len(session.post_calls), 1)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list], [30, 15]
        )

    def test_failed_job_clears_state_and_surfaces_service_error(self):
        job_id = "ffffffffffff"
        session = StubSession(
            post_responses=[accepted_job(job_id, "depth")],
            get_responses=[
                job_status(job_id, "depth", "failed", error="model unavailable")
            ],
        )

        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "depth_job.json"
            with patch("explainer_video.api.time.sleep"), self.assertRaisesRegex(
                JobFailedError, "model unavailable"
            ):
                ServiceClient(api_settings(), session).estimate_depth(
                    b"source", job_state_path=state_path
                )
            self.assertFalse(state_path.exists())

    def test_submission_error_is_not_retried(self):
        session = StubSession(post_responses=[StubResponse(status_code=503)])

        with self.assertRaises(JobSubmissionError):
            ServiceClient(api_settings(), session).generate_image("prompt")

        self.assertEqual(len(session.post_calls), 1)

    def test_client_does_not_start_a_second_job_before_first_finishes(self):
        first_status_started = threading.Event()
        release_first_status = threading.Event()
        second_post_started = threading.Event()

        class BlockingSession:
            def __init__(self):
                self.post_calls = []
                self.post_calls_lock = threading.Lock()

            def post(self, url, **kwargs):
                with self.post_calls_lock:
                    job_number = len(self.post_calls)
                    self.post_calls.append((url, kwargs))
                    if job_number == 1:
                        second_post_started.set()
                job_id = (
                    "aaaaaaaaaaaa" if job_number == 0 else "bbbbbbbbbbbb"
                )
                return accepted_job(job_id, "image")

            def get(self, url, **kwargs):
                if url.endswith("/result"):
                    return result_response()
                job_id = url.rsplit("/", 1)[-1]
                if job_id == "aaaaaaaaaaaa":
                    first_status_started.set()
                    if not release_first_status.wait(timeout=5):
                        raise requests.ConnectionError("test timed out")
                return job_status(job_id, "image", "completed")

        session = BlockingSession()
        client = ServiceClient(api_settings(), session)
        results = []
        errors = []

        def generate(prompt):
            try:
                results.append(client.generate_image(prompt))
            except Exception as exc:
                errors.append(exc)

        first = threading.Thread(target=generate, args=("first",))
        second = threading.Thread(target=generate, args=("second",))
        with patch("explainer_video.api.time.sleep"):
            first.start()
            try:
                self.assertTrue(first_status_started.wait(timeout=2))
                second.start()
                self.assertFalse(second_post_started.wait(timeout=0.1))
            finally:
                release_first_status.set()
                first.join(timeout=5)
                if second.ident is not None:
                    second.join(timeout=5)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertTrue(second_post_started.is_set())
        self.assertEqual(len(session.post_calls), 2)
        self.assertEqual(results, [PNG_BYTES, PNG_BYTES])
        self.assertEqual(errors, [])

    def test_invalid_result_clears_job_marker(self):
        job_id = "111111111111"
        session = StubSession(
            post_responses=[accepted_job(job_id, "depth")],
            get_responses=[
                job_status(job_id, "depth", "completed"),
                result_response(b"not-a-png"),
            ],
        )

        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "depth_job.json"
            with patch("explainer_video.api.time.sleep"), self.assertRaisesRegex(
                APIContractError, "did not return a PNG"
            ):
                ServiceClient(api_settings(), session).estimate_depth(
                    b"source", job_state_path=state_path
                )
            self.assertFalse(state_path.exists())


if __name__ == "__main__":
    unittest.main()
