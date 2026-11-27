import subprocess
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from explainer_video.video import encode_mp4


class VideoTests(unittest.TestCase):
    def test_mp4_is_encoded_and_decodable(self):
        width, height = 32, 18
        first = np.zeros((height, width, 3), dtype=np.uint8)
        second = np.full((height, width, 3), 180, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "smoke.mp4"
            count = encode_mp4(
                [first, second], output_path, width, height, fps=2
            )

            self.assertEqual(count, 2)
            self.assertGreater(output_path.stat().st_size, 0)
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-i",
                    str(output_path),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
                capture_output=True,
            )

    def test_existing_output_is_not_overwritten_without_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "existing.mp4"
            output_path.write_bytes(b"keep")

            with self.assertRaises(FileExistsError):
                encode_mp4([], output_path, 32, 18, fps=24)

            self.assertEqual(output_path.read_bytes(), b"keep")

    def test_invalid_frame_cleans_up_temporary_video(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "invalid.mp4"
            invalid_frame = np.zeros((10, 10, 3), dtype=np.uint8)

            with self.assertRaises(ValueError):
                encode_mp4([invalid_frame], output_path, 32, 18, fps=24)

            self.assertFalse(output_path.exists())
            self.assertEqual(list(Path(directory).glob("*.tmp.mp4")), [])


if __name__ == "__main__":
    unittest.main()

