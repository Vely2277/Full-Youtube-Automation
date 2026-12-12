import json
import tempfile
import unittest
from pathlib import Path

from explainer_video.audio_project import (
    AudioProjectInputError,
    build_audio_messages,
    build_project_audio_input,
)


class FakeAudioProject:
    def __init__(self, path: Path, *, status=None):
        self.path = path
        self.title = "Whale Story"
        self.metadata = {"project_id": "what-if-born-whale"}
        self.project_status = status or {
            "tts_audio_ready": True,
            "scene_timing_ready": True,
            "scene_visuals_ready": True,
            "image_prompts_ready": True,
        }

    def status(self):
        return self.project_status


def chapter_data() -> dict:
    return {
        "chapters": [
            {"title": "The First Dive", "summary": "A newborn whale enters the sea."},
            {"title": "The Long Journey", "summary": "The whale travels with its pod."},
        ]
    }


def scene_data() -> list[dict]:
    return [
        {
            "scene_id": "S001",
            "start_time_ms": 0,
            "end_time_ms": 1500,
            "text": "The whale takes its first breath.",
            "visual_description": "A young whale surfaces beside its mother.",
        },
        {
            "scene_id": "S002",
            "start_time_ms": 1500,
            "end_time_ms": 4200,
            "text": "Its pod moves through the blue water.",
            "visual_description": "A pod swims below shafts of sunlight.",
        },
    ]


class AudioProjectInputTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_path = Path(self.temp_dir.name)
        (self.project_path / "03_chapters.json").write_text(
            json.dumps(chapter_data()),
            encoding="utf-8",
        )
        (self.project_path / "07_image_prompts.json").write_text(
            json.dumps(scene_data()),
            encoding="utf-8",
        )
        self.project = FakeAudioProject(self.project_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_builds_one_whole_project_input_from_every_timed_scene(self):
        audio_input = build_project_audio_input(self.project)

        self.assertEqual(audio_input.project_id, "what-if-born-whale")
        self.assertEqual(audio_input.scene_count, 2)
        self.assertEqual(audio_input.narration_word_count, 13)
        self.assertEqual(audio_input.timeline_duration_ms, 4200)
        self.assertEqual(audio_input.fixture["request_scope"], "WHOLE PROJECT")
        self.assertEqual(audio_input.fixture["music_direction_lock"], "none")
        self.assertEqual(audio_input.fixture["carry_over"], "none")
        self.assertEqual(audio_input.fixture["other_chapters_outline"], "none")
        self.assertIn("The First Dive", audio_input.fixture["story_summary"])
        self.assertIn("The Long Journey", audio_input.fixture["story_summary"])
        self.assertEqual(
            [scene["scene_id"] for scene in audio_input.fixture["scenes"]],
            ["S001", "S002"],
        )
        self.assertEqual(audio_input.fixture["scenes"][1]["start_seconds"], 1.5)
        self.assertEqual(audio_input.fixture["scenes"][1]["end_seconds"], 4.2)

    def test_reusable_message_builder_attaches_every_scene_and_whole_project_scope(self):
        audio_input = build_project_audio_input(self.project)

        messages = build_audio_messages("complete audio prompt", audio_input.fixture)

        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], "complete audio prompt")
        self.assertIn("REQUEST SCOPE: WHOLE PROJECT", messages[1]["content"])
        self.assertIn("[S002] start 1.500s | end 4.200s", messages[1]["content"])
        self.assertIn("VOICEOVER: The whale takes its first breath.", messages[1]["content"])
        self.assertIn("VOICEOVER: Its pod moves through the blue water.", messages[1]["content"])
        self.assertIn("TRANSITION PROMPT:", messages[1]["content"])
        self.assertIn("bridge_soft_whoosh | scene_bridge", messages[1]["content"])
        self.assertEqual(messages[1]["content"].count("VISUAL:"), 2)

    def test_refuses_projects_missing_required_audio_inputs(self):
        self.project.project_status["scene_visuals_ready"] = False

        with self.assertRaisesRegex(AudioProjectInputError, "scene_visuals_ready"):
            build_project_audio_input(self.project)

    def test_refuses_gaps_in_saved_narration_timeline(self):
        scenes = scene_data()
        scenes[1]["start_time_ms"] = 1600
        (self.project_path / "07_image_prompts.json").write_text(
            json.dumps(scenes),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(AudioProjectInputError, "does not continue"):
            build_project_audio_input(self.project)

    def test_refuses_a_scene_without_its_visual_description(self):
        scenes = scene_data()
        scenes[1]["visual_description"] = ""
        (self.project_path / "07_image_prompts.json").write_text(
            json.dumps(scenes),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(AudioProjectInputError, "no visual description"):
            build_project_audio_input(self.project)


if __name__ == "__main__":
    unittest.main()
