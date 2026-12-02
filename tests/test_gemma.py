import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from explainer_video.config import Settings
from explainer_video.gemma import (
    CHAPTER_SCENES_SCHEMA,
    STORY_BIBLE_SCHEMA,
    VOICEOVER_SCHEMA,
    ChatReply,
    GemmaClient,
    GemmaValidationError,
    compile_image_prompts,
    expected_chapter_minutes,
    validate_chapter_scenes,
    validate_story_bible,
    validate_voiceover_chapter,
)
from explainer_video.gemma_project import GemmaProject
from explainer_video.tts import TTSJobResult


def project_settings(root: Path) -> Settings:
    return replace(
        Settings.from_env(),
        gemma_api_base_url="https://gemma.example/v1",
        gemma_api_token="test-gemma-token",
        gemma_model="gemma-4",
        gemma_projects_dir=root,
    )


def sample_story() -> str:
    return (
        "# The Hidden Garden\n\n"
        "Maya discovers an unused rooftop above her crowded city. She turns it into "
        "a garden, learns how plants cool buildings and support pollinators, and "
        "brings her neighbors together. After a storm damages the first beds, the "
        "community rebuilds them and creates a lasting shared space."
    )


def sample_bible():
    return {
        "title": "The Hidden Garden",
        "global_art_style": "16:9 clean 2D vector illustration with ink outlines",
        "characters": [
            {
                "id": "CHAR_1_MAYA",
                "name": "Maya",
                "visual_lock": "short curly hair, teal jacket, ochre trousers",
            }
        ],
        "settings": [
            {
                "id": "SET_1_ROOFTOP",
                "visual_lock": "planter beds above a city skyline",
            }
        ],
        "chapters": [
            {
                "chapter_num": 1,
                "chapter_title": "A Cooler City",
                "target_minutes": 1.0,
                "plot_beats": ["Maya discovers and begins improving the rooftop."],
            }
        ],
    }


def sample_chapter():
    return {
        "chapter_num": 1,
        "chapter_summary_for_next": (
            "Maya discovers the garden and decides to grow it with her neighbors."
        ),
        "scenes": [
            {
                "target_sec": 8,
                "setting_id": "SET_1_ROOFTOP",
                "characters_present": ["CHAR_1_MAYA"],
                "state_override": "",
                "image_prompt": (
                    f"Maya tends the rooftop planter in shot {index}, warm afternoon."
                ),
            }
            for index in range(1, 7)
        ],
    }


def sample_voiceover():
    return {
        "chapter_num": 1,
        "scene_voiceovers": [
            {
                "scene_id": f"scene_{index:04d}",
                "voiceover": f"Distinct spoken narration for scene {index}.",
            }
            for index in range(1, 7)
        ],
    }


class FakeGemmaClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, *, schema_name=None, schema=None):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "schema_name": schema_name,
                "schema": schema,
            }
        )
        reply = self.replies.pop(0)
        if isinstance(reply, ChatReply):
            return reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return ChatReply(content=content, finish_reason="stop")


class FakeTTSClient:
    def generate_from_file(
        self,
        script_path,
        *,
        on_job_created=None,
        on_status=None,
    ):
        self.script = script_path.read_text(encoding="utf-8")
        if on_job_created is not None:
            on_job_created("tts-job-123", 0.0, len(self.script.split()))
        completed = {
            "job_id": "tts-job-123",
            "status": "completed",
        }
        if on_status is not None:
            on_status(completed)
        return TTSJobResult(
            job_id="tts-job-123",
            wav_bytes=b"RIFF\x04\x00\x00\x00WAVE",
            srt_text="1\n00:00:00,000 --> 00:00:00,300\nHello\n",
            chunks=1,
            word_count=len(self.script.split()),
            estimated_wait_seconds=0.0,
        )


class GemmaTests(unittest.TestCase):
    def test_client_sends_complete_history_and_json_schema(self):
        settings = project_settings(Path("projects"))
        client_instance = patch("explainer_video.gemma.OpenAI").start()
        self.addCleanup(patch.stopall)
        completion = client_instance.return_value.chat.completions.create
        completion.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"ok": true}'),
                    finish_reason="stop",
                )
            ]
        )
        client = GemmaClient(settings)
        messages = [
            {"role": "system", "content": "story system"},
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second turn"},
        ]

        result = client.complete(
            messages,
            schema_name="test_schema",
            schema={"type": "object"},
        )

        self.assertEqual(result.content, '{"ok": true}')
        self.assertEqual(result.finish_reason, "stop")
        client_instance.assert_called_once_with(
            base_url="https://gemma.example/v1",
            api_key="test-gemma-token",
            timeout=settings.gemma_api_timeout_seconds,
        )
        request = completion.call_args.kwargs
        self.assertEqual(request["messages"], messages)
        self.assertEqual(request["model"], "gemma-4")
        self.assertEqual(
            request["response_format"]["json_schema"]["name"], "test_schema"
        )

    def test_project_persists_and_resends_full_conversation(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = project_settings(Path(directory))
            project = GemmaProject.create(
                settings, "garden-story", "A rooftop garden", 1.0
            )
            fake = FakeGemmaClient(["first", "second"])

            project.send_chat(fake, "Remember Maya's teal jacket.")
            resumed = GemmaProject.load(settings, "garden-story")
            resumed.send_chat(fake, "Continue with the same character.")

            self.assertEqual(len(fake.calls[1]["messages"]), 4)
            self.assertEqual(fake.calls[1]["messages"][-2]["content"], "first")
            self.assertEqual(len(resumed.messages), 5)
            self.assertEqual(resumed.messages[-1]["content"], "second")

    def test_story_bible_cannot_precede_full_story(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = project_settings(Path(directory))
            project = GemmaProject.create(
                settings, "garden-story", "A rooftop garden", 1.0
            )

            with self.assertRaisesRegex(ValueError, "complete story"):
                project.create_story_bible(FakeGemmaClient([]))

    def test_complete_ordered_workflow_and_prompt_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = project_settings(Path(directory))
            project = GemmaProject.create(
                settings, "garden-story", "A rooftop garden", 1.0
            )
            fake = FakeGemmaClient(
                [sample_story(), sample_bible(), sample_chapter(), sample_voiceover()]
            )

            story = project.generate_full_story(fake)
            bible = project.create_story_bible(fake)
            chapter_result = project.generate_next_chapter(fake)
            voiceover = project.generate_next_voiceover(fake)
            prompts = project.compile_prompts()
            fake_tts = FakeTTSClient()
            tts_result = project.generate_voiceover_audio(fake_tts)
            resumed = GemmaProject.load(settings, "garden-story")

            self.assertEqual(story, sample_story())
            self.assertEqual(bible["title"], "The Hidden Garden")
            self.assertEqual(len(chapter_result["compiled_scenes"]), 6)
            self.assertEqual(voiceover["chapter_num"], 1)
            self.assertEqual(prompts[0]["scene_id"], "scene_0001")
            self.assertIn(
                "Maya (CHAR_1_MAYA): short curly hair, teal jacket",
                prompts[0]["final_image_prompt"],
            )
            self.assertIn("Maya tends the rooftop planter", prompts[0]["final_image_prompt"])
            self.assertNotIn(
                "Distinct spoken narration",
                prompts[0]["final_image_prompt"],
            )
            self.assertEqual(prompts[0]["voiceover"], sample_voiceover()["scene_voiceovers"][0]["voiceover"])
            self.assertTrue((resumed.path / "01_full_story.md").is_file())
            self.assertTrue((resumed.path / "02_story_bible.json").is_file())
            self.assertTrue(
                (resumed.path / "03_raw_chapters" / "ch_01.json").is_file()
            )
            self.assertTrue((resumed.path / "04_full_voiceover_script.txt").is_file())
            self.assertTrue((resumed.path / "05_image_prompts.json").is_file())
            self.assertIn("Distinct spoken narration for scene 1.", fake_tts.script)
            self.assertEqual(tts_result.job_id, "tts-job-123")
            tts_job = json.loads(
                (resumed.path / "06_tts_job.json").read_text(encoding="utf-8")
            )
            self.assertEqual(tts_job["status"], "completed")
            self.assertTrue((resumed.path / tts_job["wav_path"]).is_file())
            self.assertTrue((resumed.path / tts_job["srt_path"]).is_file())
            full_script = (
                resumed.path / "04_full_voiceover_script.txt"
            ).read_text(encoding="utf-8")
            self.assertIn("Distinct spoken narration for scene 1.", full_script)
            self.assertTrue(resumed.status()["tts_audio_ready"])
            self.assertEqual(resumed.status()["next_stage"], "align-scenes")
            self.assertEqual(fake.calls[1]["schema"], STORY_BIBLE_SCHEMA)
            self.assertEqual(fake.calls[2]["schema"], CHAPTER_SCENES_SCHEMA)
            self.assertEqual(fake.calls[3]["schema"], VOICEOVER_SCHEMA)
            self.assertIsNone(resumed.generate_next_chapter(fake))
            self.assertIsNone(resumed.generate_next_voiceover(fake))

    def test_story_truncated_by_token_limit_is_not_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = project_settings(Path(directory))
            project = GemmaProject.create(
                settings, "garden-story", "A rooftop garden", 1.0
            )
            fake = FakeGemmaClient(
                [ChatReply(content=sample_story(), finish_reason="length")]
            )

            with self.assertRaisesRegex(GemmaValidationError, "not saved"):
                project.generate_full_story(fake)

            self.assertFalse((project.path / "01_full_story.md").exists())

    def test_story_bible_requires_sequential_numbered_character_ids(self):
        bible = sample_bible()
        bible["characters"][0]["id"] = "CHAR_MAYA"

        with self.assertRaisesRegex(GemmaValidationError, "numbered sequentially"):
            validate_story_bible(bible, target_minutes=1.0)

    def test_invalid_character_reference_is_rejected(self):
        bible = sample_bible()
        chapter = sample_chapter()
        chapter["scenes"][0]["characters_present"] = ["CHAR_2_MISSING"]

        with self.assertRaisesRegex(GemmaValidationError, "unknown character"):
            validate_chapter_scenes(
                chapter,
                chapter_num=1,
                chapter_minutes=1.0,
                bible=bible,
            )

    def test_chapter_scene_durations_must_cover_chapter_runtime(self):
        chapter = sample_chapter()
        for scene in chapter["scenes"]:
            scene["target_sec"] = 4

        with self.assertRaisesRegex(GemmaValidationError, "must cover roughly"):
            validate_chapter_scenes(
                chapter,
                chapter_num=1,
                chapter_minutes=1.0,
                bible=sample_bible(),
            )

    def test_voiceover_must_match_all_scene_ids_in_order(self):
        voiceover = sample_voiceover()
        voiceover["scene_voiceovers"].reverse()
        expected_ids = [f"scene_{index:04d}" for index in range(1, 7)]

        with self.assertRaisesRegex(GemmaValidationError, "exactly match"):
            validate_voiceover_chapter(
                voiceover,
                chapter_num=1,
                expected_scene_ids=expected_ids,
            )

    def test_story_bible_uses_five_minute_chapter_boundaries(self):
        targets = expected_chapter_minutes(12.0)
        self.assertEqual(targets, [5.0, 5.0, 2.0])
        with self.assertRaisesRegex(GemmaValidationError, "must contain 3 chapters"):
            validate_story_bible(sample_bible(), target_minutes=12.0)

    def test_prompt_compiler_uses_locks_and_scene_visuals_not_voiceover(self):
        bible = sample_bible()
        scene = {
            "scene_id": "scene_0012",
            "chapter_num": 1,
            "target_sec": 8,
            "setting_id": "SET_1_ROOFTOP",
            "characters_present": ["CHAR_1_MAYA"],
            "state_override": "Maya wears a red raincoat in this storm scene",
            "image_prompt": "Maya repairs the planter during a rainstorm",
            "voiceover": "The rain tests Maya's plan.",
        }
        compiled = compile_image_prompts(bible, [scene])

        self.assertEqual(compiled[0]["scene_id"], "scene_0012")
        self.assertIn(
            "16:9 clean 2D vector",
            compiled[0]["final_image_prompt"],
        )
        self.assertIn("Maya repairs the planter", compiled[0]["final_image_prompt"])
        self.assertIn("red raincoat", compiled[0]["final_image_prompt"])
        self.assertNotIn("The rain tests Maya's plan.", compiled[0]["final_image_prompt"])


if __name__ == "__main__":
    unittest.main()
