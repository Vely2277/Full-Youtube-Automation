from __future__ import annotations

import io
import re
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import SplitResult, urljoin, urlsplit

import requests

from explainer_video.config import Settings


class TTSAPIError(RuntimeError):
    """Raised when the configured TTS service cannot complete a job."""


@dataclass(frozen=True)
class TTSJobResult:
    job_id: str
    wav_bytes: bytes
    srt_text: str
    chunks: int | None
    word_count: int
    estimated_wait_seconds: float


@dataclass(frozen=True)
class TTSJobSubmission:
    job_id: str
    status: str
    word_count: int
    estimated_wait_seconds: float


class TTSClient:
    def __init__(
        self,
        settings: Settings,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        base_url = settings.tts_api_base_url
        if not base_url:
            raise ValueError("TTS_API_BASE_URL is not configured in .env.")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("TTS_API_BASE_URL must be an absolute http(s) URL.")
        if parsed.query or parsed.fragment:
            raise ValueError("TTS_API_BASE_URL cannot contain a query or fragment.")
        if settings.api_timeout_seconds <= 0:
            raise ValueError("API_TIMEOUT_SECONDS must be greater than zero.")

        self.base_url = base_url.rstrip("/") + "/"
        self.origin = _origin(parsed)
        self.timeout = settings.api_timeout_seconds
        self.session = session or requests.Session()
        self.sleep = sleep

    def submit_file(
        self,
        script_path: Path,
        *,
        on_job_created: Callable[[str, float, int], None] | None = None,
        on_status: Callable[[dict[str, object]], None] | None = None,
    ) -> TTSJobSubmission:
        if not script_path.is_file():
            raise FileNotFoundError(f"Voiceover script does not exist: {script_path}")
        try:
            script_bytes = script_path.read_bytes()
            script_text = script_bytes.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("Voiceover script must be UTF-8 encoded text.") from exc
        if not script_text:
            raise ValueError("Voiceover script is empty.")

        word_count = len(script_text.split())
        estimated_wait = max(0.0, word_count * 0.3 - 60.0)
        job = self._submit(script_path, script_bytes)
        job_id = _required_string(job, "job_id", "TTS job creation response")
        if not _valid_job_id(job_id):
            raise TTSAPIError("TTS service returned an invalid job ID.")
        initial = self._validate_job_status(job, job_id, on_status)
        if on_job_created is not None:
            on_job_created(job_id, estimated_wait, word_count)
        return TTSJobSubmission(
            job_id=job_id,
            status=str(initial["status"]),
            word_count=word_count,
            estimated_wait_seconds=estimated_wait,
        )

    def generate_from_file(
        self,
        script_path: Path,
        *,
        on_job_created: Callable[[str, float, int], None] | None = None,
        on_status: Callable[[dict[str, object]], None] | None = None,
    ) -> TTSJobResult:
        if not script_path.is_file():
            raise FileNotFoundError(f"Voiceover script does not exist: {script_path}")
        try:
            script_bytes = script_path.read_bytes()
            script_text = script_bytes.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("Voiceover script must be UTF-8 encoded text.") from exc
        if not script_text:
            raise ValueError("Voiceover script is empty.")

        word_count = len(script_text.split())
        estimated_wait = max(0.0, word_count * 0.3 - 60.0)
        job = self._submit(script_path, script_bytes)
        job_id = _required_string(job, "job_id", "TTS job creation response")
        status = _required_string(job, "status", "TTS job creation response")
        if not _valid_job_id(job_id):
            raise TTSAPIError("TTS service returned an invalid job ID.")
        if on_job_created is not None:
            on_job_created(job_id, estimated_wait, word_count)

        if status == "failed":
            if on_status is not None:
                on_status(job)
            raise _job_failure(job)
        if status not in {"queued", "running", "completed"}:
            raise TTSAPIError(
                f"TTS service returned unsupported initial job status {status!r}."
            )

        if status in {"queued", "running"}:
            if estimated_wait:
                self.sleep(estimated_wait)
            job = self._wait_for_completion(job_id, on_status=on_status)
        else:
            job = self._get_status(job_id)
            job = self._validate_job_status(job, job_id, on_status)

        return self._result_from_completed_job(
            job,
            job_id=job_id,
            word_count=word_count,
            estimated_wait_seconds=estimated_wait,
        )

    def resume_job(
        self,
        job_id: str,
        *,
        word_count: int,
        estimated_wait_seconds: float,
        on_status: Callable[[dict[str, object]], None] | None = None,
    ) -> TTSJobResult:
        if not _valid_job_id(job_id):
            raise ValueError("TTS job ID is invalid.")
        initial_status = self._get_status(job_id)
        job = self._wait_for_completion(
            job_id,
            on_status=on_status,
            initial_job=initial_status,
        )
        return self._result_from_completed_job(
            job,
            job_id=job_id,
            word_count=word_count,
            estimated_wait_seconds=estimated_wait_seconds,
        )

    def _result_from_completed_job(
        self,
        job: dict[str, object],
        *,
        job_id: str,
        word_count: int,
        estimated_wait_seconds: float,
    ) -> TTSJobResult:
        wav_url = _required_string(job, "wav_url", "completed TTS job")
        srt_url = _required_string(job, "srt_url", "completed TTS job")
        wav_bytes = self._download(wav_url, "WAV")
        srt_bytes = self._download(srt_url, "SRT")
        _validate_wav(wav_bytes)
        srt_text = _validate_srt(srt_bytes)
        chunks = job.get("chunks")
        if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 0:
            chunks = None

        return TTSJobResult(
            job_id=job_id,
            wav_bytes=wav_bytes,
            srt_text=srt_text,
            chunks=chunks,
            word_count=word_count,
            estimated_wait_seconds=estimated_wait_seconds,
        )

    def _submit(self, script_path: Path, script_bytes: bytes) -> dict[str, object]:
        try:
            response = self.session.post(
                self._url("generate-file"),
                files={
                    "file": (
                        script_path.name,
                        script_bytes,
                        "text/plain; charset=utf-8",
                    )
                },
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise TTSAPIError("Could not submit the voiceover file to the TTS API.") from exc
        return _json_object_response(response, "TTS job creation")

    def _wait_for_completion(
        self,
        job_id: str,
        *,
        on_status: Callable[[dict[str, object]], None] | None,
        initial_job: dict[str, object] | None = None,
    ) -> dict[str, object]:
        job = initial_job
        while True:
            if job is None:
                job = self._get_status(job_id)
            job = self._validate_job_status(job, job_id, on_status)
            status = job["status"]
            if status == "completed":
                return job
            self.sleep(5.0)
            job = None

    def _validate_job_status(
        self,
        job: dict[str, object],
        job_id: str,
        on_status: Callable[[dict[str, object]], None] | None,
    ) -> dict[str, object]:
        returned_id = _required_string(job, "job_id", "TTS job status")
        if returned_id != job_id:
            raise TTSAPIError("TTS service returned status for a different job.")
        status = _required_string(job, "status", "TTS job status")
        if on_status is not None:
            on_status(job)
        if status == "failed":
            raise _job_failure(job)
        if status not in {"queued", "running", "completed"}:
            raise TTSAPIError(
                f"TTS service returned unsupported job status {status!r}."
            )
        return job

    def _get_status(self, job_id: str) -> dict[str, object]:
        return self._get_json(f"jobs/{job_id}", "TTS job status")

    def _download(self, file_url: str, file_type: str) -> bytes:
        target_url = self._resolve_file_url(file_url)
        try:
            response = self.session.get(
                target_url,
                timeout=self.timeout,
                allow_redirects=False,
            )
            response.raise_for_status()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise TTSAPIError(
                f"TTS {file_type} download returned HTTP {status}."
            ) from exc
        except requests.RequestException as exc:
            raise TTSAPIError(f"Could not download the TTS {file_type} file.") from exc
        return response.content

    def _get_json(self, path: str, operation: str) -> dict[str, object]:
        try:
            response = self.session.get(
                self._url(path),
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise TTSAPIError(f"Could not retrieve {operation}.") from exc
        return _json_object_response(response, operation)

    def _url(self, path: str) -> str:
        return urljoin(self.base_url, path.lstrip("/"))

    def _resolve_file_url(self, file_url: str) -> str:
        parsed = urlsplit(file_url)
        if parsed.scheme or parsed.netloc:
            if _origin(parsed) != self.origin:
                raise TTSAPIError(
                    "TTS service returned a file URL on a different origin."
                )
            return file_url
        if not file_url.strip() or parsed.query or parsed.fragment:
            raise TTSAPIError("TTS service returned an invalid file URL.")
        return urljoin(self.base_url, file_url.lstrip("/"))


def _origin(parsed_url: SplitResult) -> tuple[str, str | None, int | None]:
    scheme = parsed_url.scheme.lower()
    hostname = parsed_url.hostname
    try:
        port = parsed_url.port
    except ValueError as exc:
        raise ValueError("TTS_API_BASE_URL contains an invalid port.") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, hostname, port


def _json_object_response(
    response: requests.Response, operation: str
) -> dict[str, object]:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise TTSAPIError(
            f"{operation} returned HTTP {response.status_code}."
        ) from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise TTSAPIError(f"{operation} did not return valid JSON.") from exc
    if not isinstance(payload, dict):
        raise TTSAPIError(f"{operation} must return a JSON object.")
    return payload


def _required_string(
    payload: dict[str, object], key: str, context: str
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TTSAPIError(f"{context} is missing a valid {key!r}.")
    return value.strip()


def _valid_job_id(job_id: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id) is not None


def _job_failure(job: dict[str, object]) -> TTSAPIError:
    job_id = job.get("job_id")
    error = job.get("error")
    if isinstance(error, str) and error.strip():
        return TTSAPIError(f"TTS job {job_id} failed: {error.strip()}")
    return TTSAPIError(f"TTS job {job_id} failed without an error message.")


def _validate_wav(content: bytes) -> None:
    if len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        raise TTSAPIError("TTS WAV download is empty or is not a valid RIFF/WAVE file.")
    try:
        with wave.open(io.BytesIO(content), "rb") as wav:
            if (
                wav.getnchannels() < 1
                or wav.getframerate() < 1
                or wav.getnframes() < 1
            ):
                raise TTSAPIError("TTS WAV file contains no playable audio frames.")
    except (wave.Error, EOFError) as exc:
        raise TTSAPIError("TTS WAV download is corrupt or unreadable.") from exc


def _validate_srt(content: bytes) -> str:
    try:
        text = content.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise TTSAPIError("TTS SRT download is not valid UTF-8 text.") from exc
    if not text:
        raise TTSAPIError("TTS SRT download is empty.")

    blocks = re.split(r"\r?\n\s*\r?\n", text)
    cue_count = 0
    timestamp_pattern = re.compile(
        r"^\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+"
        r"\d{2}:\d{2}:\d{2},\d{3}$"
    )
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if (
            len(lines) >= 3
            and lines[0].isdigit()
            and timestamp_pattern.fullmatch(lines[1])
            and any(line for line in lines[2:])
        ):
            cue_count += 1
    if cue_count == 0:
        raise TTSAPIError("TTS SRT download contains no valid subtitle cues.")
    return text + "\n"
