import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from explainer_video.cli import _parser, run


class PipelineTests(unittest.TestCase):
    def test_prompt_to_rendered_mp4_with_mocked_services(self):
        height, width = 18, 32
        color = np.full((height, width, 3), (40, 120, 220), dtype=np.uint8)
        depth = np.tile(
            np.linspace(0, 255, width, dtype=np.uint8), (height, 1)
        )
        image_ok, encoded_image = cv2.imencode(".png", color)
        depth_ok, encoded_depth = cv2.imencode(".png", depth)
        self.assertTrue(image_ok)
        self.assertTrue(depth_ok)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "pipeline.mp4"
            args = _parser().parse_args(
                [
                    "--prompt",
                    "test scene",
                    "--output",
                    str(output_path),
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--fps",
                    "2",
                    "--brush-radius",
                    "2",
                    "--brush-stride",
                    "2",
                    "--points-per-frame",
                    "32",
                    "--bw-hold-frames",
                    "0",
                    "--color-wipe-frames",
                    "2",
                    "--final-hold-frames",
                    "0",
                ]
            )
            client = Mock()
            client.generate_image.return_value = encoded_image.tobytes()
            client.estimate_depth.return_value = encoded_depth.tobytes()

            with patch("explainer_video.cli.ServiceClient", return_value=client):
                result = run(args)

            client.generate_image.assert_called_once_with("test scene")
            client.estimate_depth.assert_called_once()
            self.assertEqual(result, 0)
            self.assertTrue(output_path.is_file())
            self.assertTrue((Path(directory) / "pipeline_source.png").is_file())
            self.assertTrue((Path(directory) / "pipeline_depth.png").is_file())


if __name__ == "__main__":
    unittest.main()

