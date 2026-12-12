from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests

from explainer_video.config import Settings


class APIContractError(RuntimeError):
    """Raised when a configured service does not return a supported response."""


class JobSubmissionError(APIContractError):
    """Raised when a job submission cannot be safely repeated."""


class JobFailedError(APIContractError):
    """Raised when the service reports that an accepted job has failed."""


logger = logging.getLogger(__name__)
_JOB_ID_PATTERN = re.compile(r"[a-f0-9]{12}\Z")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _endpoint(base_url: str | None, path: str, name: str) -> str:
    if not base_url:
        raise ValueError(f"{name} is not configured in .env.")
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{name} must be an absolute http(s) URL.")
    if not path.strip():
        raise ValueError(f"{name} path cannot be empty.")
    parsed_path = urlsplit(path)
    if (
        parsed_path.scheme
        or parsed_path.netloc
        or parsed_path.query
        or parsed_path.fragment
    ):
        raise ValueError(f"{name} path must be a relative URL path.")
    return urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))


def _response_json(response: requests.Response, context: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise APIContractError(f"{context} returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise APIContractError(f"{context} must return a JSON object.")
    return payload


def _load_job_state(path: Path | None, job_type: str) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    if not path.is_file():
        raise FileExistsError(f"API job state path is not a file: {path}")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"Could not read API job state: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid API job state file: {path}") from exc
    if (
        not isinstance(state, dict)
        or state.get("job_type") != job_type
        or not isinstance(state.get("job_id"), str)
        or not _JOB_ID_PATTERN.fullmatch(state["job_id"])
        or state.get("status") not in {"queued", "running", "completed"}
        or isinstance(state.get("poll_count"), bool)
        or not isinstance(state.get("poll_count"), int)
        or state["poll_count"] < 0
        or state.get("poll_profile")
        not in {"first-image", "next-image", "depth"}
    ):
        raise ValueError(f"Invalid {job_type} API job state: {path}")
    return state


def _save_job_state(path: Path | None, state: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for attempt in range(5):
            try:
                temporary_path.replace(path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (2**attempt))
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        raise OSError(f"Could not save API job state: {path}") from exc


def _remove_job_state(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    if not path.is_file():
        raise FileExistsError(f"API job state path is not a file: {path}")
    path.unlink()


def _poll_delay(poll_profile: str, poll_count: int) -> float:
    if poll_profile == "depth":
        return 1.5
    if poll_profile == "first-image":
        delays = (30.0, 15.0, 10.0, 10.0)
        return delays[poll_count] if poll_count < len(delays) else 5.0
    delays = (5.0, 5.0, 5.0)
    return delays[poll_count] if poll_count < len(delays) else 3.0


class ServiceClient:
    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()
        self._image_jobs_submitted = 0
        self._job_lock = Lock()

    def _headers(self) -> dict[str, str]:
        if not self.settings.depth_api_token:
            raise ValueError("DEPTH_API_TOKEN is not configured in .env.")
        return {"Authorization": f"Bearer {self.settings.depth_api_token}"}

    def _job_endpoint(self, job_id: str, *, result: bool = False) -> str:
        suffix = f"jobs/{job_id}/result" if result else f"jobs/{job_id}"
        return _endpoint(
            self.settings.depth_api_base_url,
            suffix,
            "DEPTH_API_BASE_URL",
        )

    def _submit_job(
        self,
        endpoint: str,
        job_type: str,
        headers: dict[str, str],
        *,
        json_payload: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        job_state_path: Path | None = None,
        image_poll_profile: str | None = None,
    ) -> dict[str, Any]:
        if job_type == "image":
            poll_profile = (
                "first-image"
                if self._image_jobs_submitted == 0
                and image_poll_profile != "next-image"
                else "next-image"
            )
        else:
            poll_profile = "depth"
        try:
            response = self.session.post(
                endpoint,
                json=json_payload,
                files=files,
                headers=headers,
                timeout=self.settings.api_timeout_seconds,
            )
        except requests.RequestException as exc:
            raise JobSubmissionError(
                f"{job_type.title()} job submission request failed."
            ) from exc
        if response.status_code != 202:
            try:
                response.raise_for_status()
            except requests.RequestException as exc:
                raise JobSubmissionError(
                    f"{job_type.title()} job submission returned HTTP "
                    f"{response.status_code}."
                ) from exc
            raise JobSubmissionError(
                f"{job_type.title()} job submission must return HTTP 202."
            )

        try:
            payload = _response_json(
                response, f"{job_type.title()} job submission"
            )
        except APIContractError as exc:
            raise JobSubmissionError(
                f"{job_type.title()} job submission returned invalid job details."
            ) from exc
        job_id = payload.get("job_id")
        if (
            payload.get("job_type") != job_type
            or payload.get("status") not in {"queued", "running", "completed"}
            or not isinstance(job_id, str)
            or not _JOB_ID_PATTERN.fullmatch(job_id)
        ):
            raise JobSubmissionError(
                f"{job_type.title()} job submission returned invalid job details."
            )
        state = {
            "job_id": job_id,
            "job_type": job_type,
            "status": payload["status"],
            "poll_profile": poll_profile,
            "poll_count": 0,
        }
        _save_job_state(job_state_path, state)
        if job_type == "image":
            self._image_jobs_submitted += 1
        logger.info("%s job submitted: %s", job_type.title(), job_id)
        return state

    def _download_result(
        self,
        job_id: str,
        job_type: str,
        headers: dict[str, str],
        job_state_path: Path | None,
    ) -> bytes:
        try:
            response = self.session.get(
                self._job_endpoint(job_id, result=True),
                headers=headers,
                timeout=self.settings.api_timeout_seconds,
            )
        except requests.RequestException as exc:
            raise APIContractError(
                f"{job_type.title()} result download request failed for job {job_id}."
            ) from exc
        try:
            response.raise_for_status()
        except requests.RequestException as exc:
            raise APIContractError(
                f"{job_type.title()} result download returned HTTP "
                f"{response.status_code} for job {job_id}."
            ) from exc
        if not response.content or (
            job_type == "depth" and not response.content.startswith(_PNG_SIGNATURE)
        ):
            _remove_job_state(job_state_path)
            if job_type == "depth":
                raise APIContractError(
                    f"Depth job {job_id} did not return a PNG image."
                )
            raise APIContractError(
                f"Image job {job_id} returned an empty image result."
            )
        logger.info("%s result downloaded for job %s.", job_type.title(), job_id)
        return response.content

    def _poll_job(
        self,
        state: dict[str, Any],
        headers: dict[str, str],
        job_state_path: Path | None,
    ) -> bytes:
        job_id = state["job_id"]
        job_type = state["job_type"]
        if state["status"] == "completed":
            return self._download_result(
                job_id, job_type, headers, job_state_path
            )

        consecutive_request_errors = 0
        while True:
            delay = _poll_delay(state["poll_profile"], state["poll_count"])
            logger.info(
                "%s job %s: next status check in %.1f seconds.",
                job_type.title(),
                job_id,
                delay,
            )
            time.sleep(delay)
            state["poll_count"] += 1
            _save_job_state(job_state_path, state)
            try:
                response = self.session.get(
                    self._job_endpoint(job_id),
                    headers=headers,
                    timeout=self.settings.api_timeout_seconds,
                )
            except requests.RequestException as exc:
                consecutive_request_errors += 1
                logger.warning(
                    "Could not check %s job %s (%d/5); keeping the same job ID: %s",
                    job_type,
                    job_id,
                    consecutive_request_errors,
                    exc,
                )
                if consecutive_request_errors >= 5:
                    raise APIContractError(
                        f"Could not poll {job_type} job {job_id} after "
                        "5 consecutive request failures."
                    ) from exc
                continue

            if response.status_code == 429 or response.status_code >= 500:
                consecutive_request_errors += 1
                logger.warning(
                    "Status check for %s job %s returned HTTP %d (%d/5); "
                    "keeping the same job ID.",
                    job_type,
                    job_id,
                    response.status_code,
                    consecutive_request_errors,
                )
                if consecutive_request_errors >= 5:
                    raise APIContractError(
                        f"Could not poll {job_type} job {job_id} after "
                        "5 consecutive server errors."
                    )
                continue
            consecutive_request_errors = 0
            try:
                response.raise_for_status()
            except requests.RequestException as exc:
                raise APIContractError(
                    f"Status check for {job_type} job {job_id} returned HTTP "
                    f"{response.status_code}."
                ) from exc

            payload = _response_json(response, f"{job_type.title()} job status")
            status = payload.get("status")
            if payload.get("job_id") != job_id or payload.get("job_type") != job_type:
                raise APIContractError(
                    f"Status response did not match {job_type} job {job_id}."
                )
            if status == "failed":
                error = payload.get("error")
                _remove_job_state(job_state_path)
                raise JobFailedError(
                    f"{job_type.title()} job {job_id} failed: "
                    f"{error if isinstance(error, str) else 'unspecified service error'}"
                )
            if status not in {"queued", "running", "completed"}:
                raise APIContractError(
                    f"{job_type.title()} job {job_id} returned unknown status."
                )
            state["status"] = status
            _save_job_state(job_state_path, state)
            logger.info(
                "%s job %s status: %s.",
                job_type.title(),
                job_id,
                status,
            )
            if status == "completed":
                return self._download_result(
                    job_id, job_type, headers, job_state_path
                )

    def _run_job(
        self,
        endpoint: str,
        job_type: str,
        headers: dict[str, str],
        *,
        json_payload: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        job_state_path: Path | None = None,
        image_poll_profile: str | None = None,
    ) -> bytes:
        with self._job_lock:
            state = _load_job_state(job_state_path, job_type)
            if state is None:
                state = self._submit_job(
                    endpoint,
                    job_type,
                    headers,
                    json_payload=json_payload,
                    files=files,
                    job_state_path=job_state_path,
                    image_poll_profile=image_poll_profile,
                )
            elif job_type == "image":
                self._image_jobs_submitted = max(self._image_jobs_submitted, 1)
            return self._poll_job(state, headers, job_state_path)

    def generate_image(
        self,
        prompt: str,
        *,
        job_state_path: Path | None = None,
        first_image: bool | None = None,
    ) -> bytes:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        endpoint = _endpoint(
            self.settings.depth_api_base_url,
            self.settings.image_api_path,
            "DEPTH_API_BASE_URL",
        )
        payload = {
            "prompt": prompt,
            "model": self.settings.image_model,
            "size": f"{self.settings.width}x{self.settings.height}",
            "steps": 4,
        }
        if first_image is None:
            image_poll_profile = None
        elif first_image:
            image_poll_profile = "first-image"
        else:
            image_poll_profile = "next-image"
        return self._run_job(
            endpoint,
            "image",
            self._headers(),
            json_payload=payload,
            job_state_path=job_state_path,
            image_poll_profile=image_poll_profile,
        )

    def estimate_depth(
        self,
        image_bytes: bytes,
        filename: str = "source.png",
        *,
        job_state_path: Path | None = None,
    ) -> bytes:
        if not image_bytes:
            raise ValueError("Source image cannot be empty.")
        endpoint = _endpoint(
            self.settings.depth_api_base_url,
            self.settings.depth_api_path,
            "DEPTH_API_BASE_URL",
        )
        return self._run_job(
            endpoint,
            "depth",
            self._headers(),
            files={"file": (filename, image_bytes, "image/png")},
            job_state_path=job_state_path,
        )
