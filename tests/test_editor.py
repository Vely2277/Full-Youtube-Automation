import json
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from explainer_video.config import Settings
from explainer_video.editor import assemble_project_video
from explainer_video.video import encode_mp4


class EditorTests(unittest.TestCase):
    def _create_project(self, project_dir: Path, settings: Settings) -> None:
        tts_dir = project_dir / "05_tts"
        tts_dir.mkdir(parents=True)
        wav_path = tts_dir / "voiceover.wav"
        with wave.open(str(wav_path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(np.zeros(8000, dtype="<i2").tobytes())
        (tts_dir / "voiceover.srt").write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nNarration.\n",
            encoding="utf-8",
        )
        (project_dir / "05_tts_job.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "wav_path": "05_tts/voiceover.wav",
                    "srt_path": "05_tts/voiceover.srt",
                }
            ),
            encoding="utf-8",
        )
        scenes = []
        for scene_id, start_ms, end_ms, color in (
            ("S001", 0, 500, 0),
            ("S002", 500, 1000, 180),
        ):
            scene = {
                "scene_id": scene_id,
                "chapter_index": 1,
                "start_time_ms": start_ms,
                "end_time_ms": end_ms,
                "duration_ms": end_ms - start_ms,
            }
            scenes.append(scene)
            scene_dir = (
                project_dir
                / "08_scene_assets"
                / f"C01_{scene_id}"
            )
            scene_dir.mkdir(parents=True)
            (scene_dir / "scene_manifest.json").write_text(
                json.dumps(scene),
                encoding="utf-8",
            )
            frame = np.full(
                (settings.height, settings.width, 3),
                color,
                dtype=np.uint8,
            )
            encode_mp4(
                [frame, frame],
                scene_dir / "reveal.mp4",
                settings.width,
                settings.height,
                settings.fps,
            )
        (project_dir / "07_image_prompts.json").write_text(
            json.dumps(scenes),
            encoding="utf-8",
        )

    def test_assembles_ordered_scenes_with_narration_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            project_dir = Path(directory) / "director's final cut"
            project_dir.mkdir()
            settings = replace(
                Settings.from_env(),
                width=32,
                height=18,
                fps=4,
            )
            self._create_project(project_dir, settings)

            output_path = assemble_project_video(project_dir, settings)

            self.assertTrue(output_path.is_file())
            capture = cv2.VideoCapture(str(output_path))
            try:
                self.assertEqual(
                    int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                    4,
                )
                self.assertTrue(capture.grab())
                first_ok, first_frame = capture.retrieve()
                self.assertTrue(first_ok)
                self.assertTrue(capture.grab())
                self.assertTrue(capture.grab())
                last_ok, last_frame = capture.retrieve()
                self.assertTrue(last_ok)
            finally:
                capture.release()
            self.assertLess(float(first_frame.mean()), 30)
            self.assertGreater(float(last_frame.mean()), 140)

            original_output = output_path.read_bytes()
            with self.assertRaises(FileExistsError):
                assemble_project_video(project_dir, settings)
            self.assertEqual(output_path.read_bytes(), original_output)

    def test_rejects_noncontiguous_scene_timing_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            project_dir = Path(directory) / "project"
            project_dir.mkdir()
            settings = replace(
                Settings.from_env(),
                width=32,
                height=18,
                fps=4,
            )
            self._create_project(project_dir, settings)
            prompts_path = project_dir / "07_image_prompts.json"
            scenes = json.loads(prompts_path.read_text(encoding="utf-8"))
            scenes[1]["start_time_ms"] = 600
            scenes[1]["end_time_ms"] = 1100
            scenes[1]["duration_ms"] = 500
            prompts_path.write_text(json.dumps(scenes), encoding="utf-8")
            scene_manifest_path = (
                project_dir
                / "08_scene_assets"
                / "C01_S002"
                / "scene_manifest.json"
            )
            scene_manifest_path.write_text(
                json.dumps(scenes[1]),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "timeline requires 500 ms"):
                assemble_project_video(project_dir, settings)

            self.assertFalse((project_dir / "09_final_video.mp4").exists())


if __name__ == "__main__":
    unittest.main()
