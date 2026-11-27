import base64
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from explainer_video.api import ServiceClient
from explainer_video.config import Settings


class StubResponse:
    def __init__(self, *, content=b"", content_type="application/json", payload=None, url=""):
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.payload = payload
        self.url = url
        self.status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class StubSession:
    def __init__(self, post_response, get_response=None):
        self.post_response = post_response
        self.get_response = get_response
        self.post_calls = []
        self.get_calls = []

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return self.post_response

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return self.get_response


def api_settings() -> Settings:
    return replace(
        Settings.from_env(),
        image_api_base_url="https://images.example/v1",
        image_api_token="test-image-token",
        image_model="z-image-turbo",
        depth_api_base_url="https://depth.example",
        depth_api_path="/depth-checker",
        depth_api_token="test-depth-token",
    )


class ApiTests(unittest.TestCase):
    @patch("explainer_video.api.OpenAI")
    def test_image_api_uses_openai_images_sdk_and_returns_base64_image(self, openai_class):
        image_bytes = b"\x89PNG\r\n\x1a\nexample"
        encoded = base64.b64encode(image_bytes).decode("ascii")
        client = openai_class.return_value
        client.images.generate.return_value = SimpleNamespace(
            data=[SimpleNamespace(b64_json=encoded)]
        )

        settings = api_settings()
        result = ServiceClient(settings).generate_image("test prompt")

        self.assertEqual(result, image_bytes)
        openai_class.assert_called_once_with(
            base_url="https://images.example/v1",
            api_key="test-image-token",
            timeout=settings.api_timeout_seconds,
        )
        client.images.generate.assert_called_once_with(
            model="z-image-turbo",
            prompt="test prompt",
            size="1024x576",
            response_format="b64_json",
        )

    def test_depth_api_gets_multipart_file_and_normal_png_response(self):
        expected = b"\x89PNG\r\n\x1a\nexample-depth"
        response = StubResponse(
            content=expected,
            content_type="image/png",
            url="https://depth.example/depth-checker",
        )
        session = StubSession(response)

        result = ServiceClient(api_settings(), session).estimate_depth(
            b"source", "scene.png"
        )

        self.assertEqual(result, expected)
        url, call = session.post_calls[0]
        self.assertEqual(url, "https://depth.example/depth-checker")
        self.assertEqual(call["files"]["file"], ("scene.png", b"source", "image/png"))
        self.assertEqual(call["headers"]["Authorization"], "Bearer test-depth-token")

    def test_depth_token_is_not_forwarded_to_cross_origin_returned_url(self):
        image_bytes = b"\x89PNG\r\n\x1a\nremote-image"
        response = StubResponse(
            payload={"url": "https://cdn.example/image.png"},
            url="https://depth.example/depth-checker",
        )
        download_response = StubResponse(content=image_bytes, content_type="image/png")
        session = StubSession(response, download_response)

        result = ServiceClient(api_settings(), session).estimate_depth(b"source")

        self.assertEqual(result, image_bytes)
        self.assertEqual(session.get_calls[0][1]["headers"], {})


if __name__ == "__main__":
    unittest.main()

