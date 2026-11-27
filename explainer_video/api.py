from __future__ import annotations

import base64
import binascii
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests
from openai import OpenAI, OpenAIError

from explainer_video.config import Settings


class APIContractError(RuntimeError):
    """Raised when a configured service does not return a supported response."""


def _endpoint(base_url: str | None, path: str, name: str) -> str:
    if not base_url:
        raise ValueError(f"{name} is not configured in .env.")
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{name} must be an absolute http(s) URL.")
    if not path.strip():
        raise ValueError(f"{name} path cannot be empty.")
    return urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))


def _headers(token: str | None) -> dict[str, str]:
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _origin(parsed_url: Any) -> tuple[str, str | None, int | None]:
    port = parsed_url.port
    if port is None:
        port = 443 if parsed_url.scheme == "https" else 80
    return parsed_url.scheme.lower(), parsed_url.hostname, port


def _json_payload_bytes(
    payload: Any,
    session: requests.Session,
    headers: dict[str, str],
    timeout: float,
    origin: str,
) -> bytes:
    if isinstance(payload, dict):
        for key in ("b64_json", "image_base64", "depth_base64", "base64"):
            value = payload.get(key)
            if isinstance(value, str):
                return _json_payload_bytes(value, session, headers, timeout, origin)
        for key in ("url", "image_url", "depth_url"):
            value = payload.get(key)
            if isinstance(value, str):
                return _json_payload_bytes(value, session, headers, timeout, origin)
        for key in ("data", "image", "depth", "images", "output", "result"):
            if key in payload:
                try:
                    return _json_payload_bytes(
                        payload[key], session, headers, timeout, origin
                    )
                except APIContractError:
                    continue
        raise APIContractError("API JSON response contains no recognized image, URL, or base64 field.")

    if isinstance(payload, list):
        for item in payload:
            try:
                return _json_payload_bytes(item, session, headers, timeout, origin)
            except APIContractError:
                continue
        raise APIContractError("API JSON response contains no recognized image payload.")

    if not isinstance(payload, str):
        raise APIContractError("API JSON image payload must be a URL or base64 string.")

    value = payload.strip()
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    if value.startswith(("https://", "http://")):
        target_url = urlsplit(value)
        origin_url = urlsplit(origin)
        download_headers = (
            headers if _origin(target_url) == _origin(origin_url) else {}
        )
        try:
            response = session.get(value, headers=download_headers, timeout=timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise APIContractError("Could not download the image returned by the API.") from exc
        return response.content

    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise APIContractError("API response image string is neither a URL nor valid base64.") from exc


def _response_bytes(
    response: requests.Response,
    session: requests.Session,
    headers: dict[str, str],
    timeout: float,
) -> bytes:
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
    if content_type.startswith("image/") or content_type == "application/octet-stream":
        return response.content

    try:
        payload = response.json()
    except ValueError:
        if response.content.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            return response.content
        raise APIContractError(
            "API response was not an image or supported JSON image payload."
        ) from None
    return _json_payload_bytes(payload, session, headers, timeout, response.url)


class ServiceClient:
    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()

    def generate_image(self, prompt: str) -> bytes:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if not self.settings.image_api_base_url:
            raise ValueError("IMAGE_API_BASE_URL is not configured in .env.")
        if not self.settings.image_api_token:
            raise ValueError("IMAGE_API_TOKEN is not configured in .env.")
        parsed_base_url = urlsplit(self.settings.image_api_base_url)
        if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
            raise ValueError("IMAGE_API_BASE_URL must be an absolute http(s) URL.")

        try:
            client = OpenAI(
                base_url=self.settings.image_api_base_url,
                api_key=self.settings.image_api_token,
                timeout=self.settings.api_timeout_seconds,
            )
            result = client.images.generate(
                model=self.settings.image_model,
                prompt=prompt,
                size=f"{self.settings.width}x{self.settings.height}",
                response_format="b64_json",
            )
        except OpenAIError as exc:
            raise APIContractError(f"Image generation API request failed: {exc}") from exc

        if not result.data or not result.data[0].b64_json:
            raise APIContractError(
                "Image generation API returned no base64 image data."
            )
        try:
            image_bytes = base64.b64decode(result.data[0].b64_json, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise APIContractError(
                "Image generation API returned invalid base64 image data."
            ) from exc
        if not image_bytes:
            raise APIContractError("Image generation API returned an empty image.")
        return image_bytes

    def estimate_depth(self, image_bytes: bytes, filename: str = "source.png") -> bytes:
        endpoint = _endpoint(
            self.settings.depth_api_base_url,
            self.settings.depth_api_path,
            "DEPTH_API_BASE_URL",
        )
        headers = _headers(self.settings.depth_api_token)
        try:
            response = self.session.post(
                endpoint,
                files={"file": (filename, image_bytes, "image/png")},
                headers=headers,
                timeout=self.settings.api_timeout_seconds,
            )
        except requests.RequestException as exc:
            raise APIContractError(f"Depth estimation request failed for {endpoint}.") from exc
        try:
            return _response_bytes(
                response, self.session, headers, self.settings.api_timeout_seconds
            )
        except requests.HTTPError as exc:
            raise APIContractError(
                f"Depth estimation API returned HTTP {response.status_code}."
            ) from exc

