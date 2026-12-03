import io
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path

import requests

from explainer_video.config import Settings
from explainer_video.tts import TTSAPIError, TTSClient


def valid_wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 160)
    return buffer.getvalue()


WAV_BYTES = valid_wav_bytes()
SRT_BYTES = (
    b"1\n00:00:00,000 --> 00:00:00,300\nHello\n\n"
    b"2\n00:00:00,300 --> 00:00:00,600\nworld.\n"
)


class FakeResponse:
    def __init__(self, *, payload=None, content=b"", status_code=200):
        self.payload = payload
        self.content = content
        self.status_code = status_code
        self.headers = {}

    def json(self):
        if self.payload is None:
            raise ValueError("No JSON body")
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error


class FakeSession:
    def __init__(self, job_payloads, *, wav_bytes=WAV_BYTES, srt_bytes=SRT_BYTES):
        self.job_payloads = list(job_payloads)
        self.wav_bytes = wav_bytes
        self.srt_bytes = srt_bytes
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append(("post", url, kwargs))
        return FakeResponse(
            payload={"job_id": "job_123", "status": "queued"}
        )

    def get(self, url, **kwargs):
        self.calls.append(("get", url, kwargs))
        if url.endswith("/jobs/job_123/wav"):
            return FakeResponse(content=self.wav_bytes)
        if url.endswith("/jobs/job_123/srt"):
            return FakeResponse(content=self.srt_bytes)
        return FakeResponse(payload=self.job_payloads.pop(0))


def tts_settings(root: Path) -> Settings:
    return replace(
        Settings.from_env(),
        tts_api_base_url="https://changing-host.trycloudflare.com",
        gemma_projects_dir=root,
    )


class TTSTests(unittest.TestCase):
    def test_submit_file_returns_queued_job_without_polling(self):
        session = FakeSession([])
        submitted = []
        statuses = []
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "voiceover.txt"
            script_path.write_text("one two three four five", encoding="utf-8")
            client = TTSClient(
                tts_settings(Path(directory)),
                session=session,
                sleep=lambda _: self.fail("submit_file must not wait"),
            )

            result = client.submit_file(
                script_path,
                on_job_created=lambda job_id, wait, words: submitted.append(
                    (job_id, wait, words)
                ),
                on_status=statuses.append,
            )

        self.assertEqual(result.job_id, "job_123")
        self.assertEqual(result.status, "queued")
        self.assertEqual(result.word_count, 5)
        self.assertEqual(result.estimated_wait_seconds, 0)
        self.assertEqual(submitted, [("job_123", 0, 5)])
        self.assertEqual(statuses[0]["status"], "queued")
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(session.calls[0][0], "post")

    def test_uploads_script_polls_and_downloads_both_outputs(self):
        session = FakeSession(
            [
                {"job_id": "job_123", "status": "running"},
                {
                    "job_id": "job_123",
                    "status": "completed",
                    "chunks": 1,
                    "wav_url": "/jobs/job_123/wav",
                    "srt_url": "/jobs/job_123/srt",
                },
            ]
        )
        sleeps = []
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "voiceover.txt"
            script_path.write_text("one two three four five six seven eight nine ten", encoding="utf-8")
            client = TTSClient(
                tts_settings(Path(directory)),
                session=session,
                sleep=sleeps.append,
            )

            result = client.generate_from_file(script_path)

        self.assertEqual(result.job_id, "job_123")
        self.assertEqual(result.word_count, 10)
        self.assertEqual(result.estimated_wait_seconds, 0)
        self.assertEqual(result.chunks, 1)
        self.assertEqual(result.wav_bytes, WAV_BYTES)
        self.assertIn("Hello", result.srt_text)
        self.assertEqual(sleeps, [5.0])
        post_call = session.calls[0]
        self.assertEqual(post_call[0], "post")
        self.assertTrue(post_call[1].endswith("/generate-file"))
        upload = post_call[2]["files"]
        self.assertEqual(list(upload), ["file"])
        self.assertEqual(upload["file"][0], "voiceover.txt")
        self.assertNotIn("data", post_call[2])
        self.assertTrue(
            all(call[2]["allow_redirects"] is False for call in session.calls[1:])
        )

    def test_long_script_uses_estimated_first_check_then_five_second_polls(self):
        session = FakeSession(
            [
                {"job_id": "job_123", "status": "running"},
                {
                    "job_id": "job_123",
                    "status": "completed",
                    "chunks": 10,
                    "wav_url": "/jobs/job_123/wav",
                    "srt_url": "/jobs/job_123/srt",
                },
            ]
        )
        sleeps = []
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "voiceover.txt"
            script_path.write_text("word " * 1000, encoding="utf-8")
            client = TTSClient(
                tts_settings(Path(directory)),
                session=session,
                sleep=sleeps.append,
            )

            result = client.generate_from_file(script_path)

        self.assertEqual(result.estimated_wait_seconds, 240)
        self.assertEqual(sleeps, [240, 5.0])

    def test_failed_job_reports_api_error_without_attempting_download(self):
        session = FakeSession(
            [
                {
                    "job_id": "job_123",
                    "status": "failed",
                    "error": "TTS model failed",
                }
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "voiceover.txt"
            script_path.write_text("A complete sentence.", encoding="utf-8")
            client = TTSClient(
                tts_settings(Path(directory)),
                session=session,
                sleep=lambda _: None,
            )

            with self.assertRaisesRegex(TTSAPIError, "TTS model failed"):
                client.generate_from_file(script_path)

        self.assertEqual(len(session.calls), 2)

    def test_resume_existing_job_polls_without_submitting_another_job(self):
        session = FakeSession(
            [
                {"job_id": "job_123", "status": "running"},
                {
                    "job_id": "job_123",
                    "status": "completed",
                    "chunks": 2,
                    "wav_url": "/jobs/job_123/wav",
                    "srt_url": "/jobs/job_123/srt",
                },
            ]
        )
        sleeps = []
        with tempfile.TemporaryDirectory() as directory:
            client = TTSClient(
                tts_settings(Path(directory)),
                session=session,
                sleep=sleeps.append,
            )

            result = client.resume_job(
                "job_123",
                word_count=20,
                estimated_wait_seconds=0,
            )

        self.assertEqual(result.job_id, "job_123")
        self.assertEqual(result.chunks, 2)
        self.assertFalse(any(call[0] == "post" for call in session.calls))
        self.assertEqual(sleeps, [5.0])

    def test_rejects_empty_script(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script_path = root / "empty.txt"
            script_path.write_text("  \n", encoding="utf-8")
            client = TTSClient(tts_settings(root), session=FakeSession([]))

            with self.assertRaisesRegex(ValueError, "empty"):
                client.generate_from_file(script_path)

    def test_rejects_invalid_wav_after_download(self):
        session = FakeSession(
            [
                {
                    "job_id": "job_123",
                    "status": "completed",
                    "wav_url": "/jobs/job_123/wav",
                    "srt_url": "/jobs/job_123/srt",
                }
            ],
            wav_bytes=b"not wav",
        )
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "voiceover.txt"
            script_path.write_text("A complete sentence.", encoding="utf-8")
            client = TTSClient(tts_settings(Path(directory)), session=session)

            with self.assertRaisesRegex(TTSAPIError, "RIFF/WAVE"):
                client.generate_from_file(script_path)

    def test_rejects_cross_origin_download_url(self):
        session = FakeSession(
            [
                {
                    "job_id": "job_123",
                    "status": "completed",
                    "wav_url": "https://attacker.example/file.wav",
                    "srt_url": "/jobs/job_123/srt",
                }
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "voiceover.txt"
            script_path.write_text("A complete sentence.", encoding="utf-8")
            client = TTSClient(tts_settings(Path(directory)), session=session)

            with self.assertRaisesRegex(TTSAPIError, "different origin"):
                client.generate_from_file(script_path)


if __name__ == "__main__":
    unittest.main()
