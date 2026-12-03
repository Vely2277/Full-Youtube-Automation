import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from explainer_video.config import Settings
from explainer_video.gemma import ChatReply, GemmaClient, GemmaValidationError, parse_json_response
from explainer_video.gemma_project import GemmaProject
from explainer_video.gemma_prompts import (
    STAGES,
    build_messages,
    build_retry,
    mode_vars,
    size_vars,
)
from explainer_video.gemma_workflow import (
    compile_image_prompts,
    count_words,
    restore_scene_cut_points,
    validate_bible,
    validate_chapter_plan,
    validate_chapter_split,
    validate_scenes,
    word_range,
    word_spans,
)
from explainer_video.tts import TTSJobResult, TTSJobSubmission


def project_settings(root: Path) -> Settings:
    return replace(
        Settings.from_env(),
        gemma_api_base_url="https://gemma.example/v1",
        gemma_api_token="test-gemma-token",
        gemma_model="gemma-4",
        gemma_projects_dir=root,
        gemma_words_per_minute=145.0,
    )


def _fixed_words(prefix: str, target: int, suffix: str) -> str:
    words = prefix.split()
    filler_index = 0
    while len(words) < target:
        value = filler_index
        letters = ""
        while True:
            letters = chr(ord("a") + value % 26) + letters
            value = value // 26 - 1
            if value < 0:
                break
        words.append(suffix + letters)
        filler_index += 1
    words = words[:target]
    words[-1] = words[-1].rstrip(".,!?") + "."
    return " ".join(words)


def sample_story() -> str:
    return "\n\n".join(
        [
            _fixed_words(
                "At dawn Maya opened the rooftop gate above the crowded city",
                50,
                "garden",
            ),
            _fixed_words(
                "Before noon Maya carried fresh soil across the narrow stairwell",
                50,
                "neighbor",
            ),
            _fixed_words(
                "After sunset Maya watched the garden glow beneath the quiet clouds",
                50,
                "harvest",
            ),
        ]
    )


def sample_narration() -> str:
    return "\n\n".join(
        [
            _fixed_words(
                "At sunrise Maya measured the empty rooftop beside the old water tank",
                50,
                "measured",
            ),
            _fixed_words(
                "By midday Maya carried rich soil up the stairs with her neighbors",
                50,
                "planted",
            ),
            _fixed_words(
                "At dusk Maya watched the new garden settle beneath the evening clouds",
                50,
                "shared",
            ),
        ]
    )


def _description(prefix: str) -> str:
    return prefix + " " + " ".join(f"detail{index}" for index in range(1, 45))


def sample_bible():
    return {
        "art_style": _description(
            "Painterly illustrated documentary frames use a restrained palette"
        ),
        "characters": [
            {
                "id": "CHAR_1",
                "name": "Maya",
                "aliases": ["the gardener", "the woman"],
                "description": _description(
                    "A woman in her thirties has dark curls and a green work jacket"
                ),
            }
        ],
        "settings": [
            {
                "id": "SET_1",
                "name": "The Rooftop",
                "description": _description(
                    "A broad city rooftop holds timber beds and water barrels"
                ),
            }
        ],
    }


def sample_chapter_plan():
    story = sample_story()
    openings = [
        "At dawn Maya opened the rooftop gate above the crowded city",
        "Before noon Maya carried fresh soil across the narrow stairwell",
        "After sunset Maya watched the garden glow beneath the quiet clouds",
    ]
    return {
        "chapters": [
            {
                "title": title,
                "summary": summary,
                "opening_words": opening,
            }
            for title, summary, opening in zip(
                ["A New Roof", "Carrying Soil", "Evening Light"],
                [
                    "Maya discovers the rooftop and begins preparing a place to grow.",
                    "Maya and her neighbors carry soil and plant the first beds.",
                    "The neighbors see the garden become a shared place.",
                ],
                openings,
            )
        ]
    }


def sample_split():
    return {
        "chapters": [
            {
                "index": index,
                "opening_words": opening,
            }
            for index, opening in enumerate(
                [
                    "At sunrise Maya measured the empty rooftop beside the old water tank",
                    "By midday Maya carried rich soil up the stairs with her neighbors",
                    "At dusk Maya watched the new garden settle beneath the evening clouds",
                ],
                start=1,
            )
        ]
    }


def sample_scene_payload(narration: str):
    words = word_spans(narration)
    split = 25
    parts = [
        narration[words[0][0] : words[split][0]],
        narration[words[split][0] :],
    ]
    descriptions = [
        "Wide shot of Maya tending the rooftop garden, framed against pale evening clouds and a quiet city skyline, with soft light falling across the timber beds and nearby water barrels.",
        "Medium shot of the rooftop beds in a calm city evening, arranged in a clear foreground and background, with gentle amber light across the plants and nearby rooftops.",
    ]
    return {
        "scenes": [
            {
                "text": parts[0],
                "setting_id": "SET_1",
                "characters": ["CHAR_1"],
                "state_override": "",
                "visual_description": descriptions[0],
            },
            {
                "text": parts[1],
                "setting_id": "SET_1",
                "characters": [],
                "state_override": "",
                "visual_description": descriptions[1],
            },
        ]
    }


class FakeGemmaClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(
        self,
        messages,
        *,
        schema_name=None,
        schema=None,
        temperature=None,
        extra_body=None,
    ):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "schema_name": schema_name,
                "schema": schema,
                "temperature": temperature,
                "extra_body": extra_body,
            }
        )
        reply = self.replies.pop(0)
        if isinstance(reply, ChatReply):
            return reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return ChatReply(content=content, finish_reason="stop")


class FakeTTSClient:
    def __init__(self):
        self.submitted_path = None
        self.resumed_job_id = None

    def submit_file(self, script_path, *, on_job_created=None, on_status=None):
        self.submitted_path = script_path
        submission = TTSJobSubmission(
            job_id="tts-job-123",
            status="queued",
            word_count=count_words(script_path.read_text(encoding="utf-8")),
            estimated_wait_seconds=0.0,
        )
        if on_status:
            on_status({"job_id": submission.job_id, "status": "queued"})
        if on_job_created:
            on_job_created(
                submission.job_id,
                submission.estimated_wait_seconds,
                submission.word_count,
            )
        return submission

    def resume_job(
        self,
        job_id,
        *,
        word_count,
        estimated_wait_seconds,
        on_status=None,
    ):
        self.resumed_job_id = job_id
        if on_status:
            on_status({"job_id": job_id, "status": "completed"})
        return TTSJobResult(
            job_id=job_id,
            wav_bytes=b"RIFF\x04\x00\x00\x00WAVE",
            srt_text="1\n00:00:00,000 --> 00:00:00,300\nHello\n",
            chunks=1,
            word_count=word_count,
            estimated_wait_seconds=estimated_wait_seconds,
        )


def make_project(root: Path) -> GemmaProject:
    settings = replace(
        project_settings(root),
        width=32,
        height=18,
        fps=2,
        drawing_duration_seconds=1.0,
        drawing_region_count=2,
        bw_hold_frames=0,
        color_wipe_frames=1,
        final_hold_frames=0,
    )
    project = GemmaProject.create(
        settings,
        "garden-story",
        "The Hidden Rooftop Garden",
        1.0,
        mode="documentary",
    )
    (project.path / "00_research.txt").write_text(
        "Validated research: rooftop gardens can support plants and neighbors.",
        encoding="utf-8",
    )
    return project


class FakeSceneAssetClient:
    def __init__(self):
        source = np.full((18, 32, 3), 127, dtype=np.uint8)
        depth = np.full((18, 32), 180, dtype=np.uint8)
        self.source_bytes = cv2.imencode(".png", source)[1].tobytes()
        self.depth_bytes = cv2.imencode(".png", depth)[1].tobytes()
        self.image_prompts = []
        self.depth_filenames = []

    def generate_image(self, prompt):
        self.image_prompts.append(prompt)
        return self.source_bytes

    def estimate_depth(self, image_bytes, filename):
        self.depth_filenames.append(filename)
        self.asserted_source_is_png = image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        return self.depth_bytes


class GemmaTests(unittest.TestCase):
    def test_client_sends_complete_history_without_application_token_cap(self):
        settings = project_settings(Path("projects"))
        with patch("explainer_video.gemma.OpenAI") as openai:
            completion = openai.return_value.chat.completions.create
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
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "second"},
            ]
            client.complete(
                messages,
                schema_name="example",
                schema={"type": "object"},
                temperature=0.2,
                extra_body={"repetition_penalty": 1.1},
            )
            request = completion.call_args.kwargs
        self.assertEqual(request["messages"], messages)
        self.assertEqual(request["temperature"], 0.2)
        self.assertEqual(request["extra_body"], {"repetition_penalty": 1.1})
        self.assertNotIn("max_tokens", request)
        self.assertIn("response_format", request)

    def test_parse_json_response_extracts_object_and_ignores_fences_and_think(self):
        payload = parse_json_response(
            '<think>not the answer { "x": 1 }</think>\n```json\n{"ok": true}\n```'
        )
        self.assertEqual(payload, {"ok": True})

    def test_parse_json_response_rejects_truncated_object(self):
        with self.assertRaisesRegex(GemmaValidationError, "incomplete"):
            parse_json_response('{"value": "unfinished"')

    def test_prompt_templates_render_every_stage_and_retry(self):
        values = {
            **mode_vars("what_if"),
            **size_vars(30.0),
            "TITLE": "Test",
            "RESEARCH": "Validated facts",
            "STORY": "story",
            "STYLE_HINT": "none",
            "NAME_LIST": "names",
            "CHAPTERS_LIST": "chapters",
            "FULL_SCRIPT": "script",
            "CHAPTER_STORIES": "chapter stories",
            "CHAPTER_COUNT": 2,
            "CHAPTER_INDEX": 1,
            "CHAPTER_TITLE": "Opening",
            "BIBLE_JSON": "{}",
            "PREVIOUS_SCENE": "none",
            "CHAPTER_STORY": "chapter",
            "CHAPTER_NARRATION": "narration",
            "SETTING_IDS": "SET_1",
            "CHARACTER_IDS": "CHAR_1",
            "TIMED_SCENES": "S001 | 0.0-1.0s | word",
        }
        for stage in STAGES:
            messages = build_messages(stage, **values)
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertNotIn("{TITLE}", messages[0]["content"] + messages[1]["content"])
        repair = build_retry(
            "story_length",
            ACTUAL_WORDS=100,
            TARGET_WORDS=200,
            MIN_WORDS=170,
            MAX_WORDS=230,
        )
        self.assertIn("100 words", repair)
        self.assertIn("200 words", repair)

    def test_stage_zero_creates_empty_research_and_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)),
                "garden-story",
                "The Hidden Rooftop Garden",
                30,
            )
            brief = json.loads(
                (project.path / "00_brief.json").read_text(encoding="utf-8")
            )
            self.assertEqual((project.path / "00_research.txt").read_text(), "")
            self.assertEqual(brief["narration_target_words"], 4350)
            self.assertEqual(brief["story_target_words"], 5220)
            self.assertEqual(brief["story_word_range"], [4437, 6003])
            loaded = GemmaProject.load(project.settings, "garden-story")
            self.assertEqual(loaded.messages, project.messages)

    def test_story_requires_research_and_retries_measured_word_count(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)), "garden-story", "Garden", 1.0
            )
            with self.assertRaisesRegex(ValueError, "00_research.txt"):
                project.generate_story(FakeGemmaClient([]))
            (project.path / "00_research.txt").write_text("Verified facts.", encoding="utf-8")
            valid = sample_story()
            fake = FakeGemmaClient(["too short", valid])
            result = project.generate_story(fake)
            self.assertEqual(result, valid)
            self.assertEqual(len(fake.calls), 2)
            retry_text = " ".join(fake.calls[1]["messages"][-1]["content"].split())
            self.assertIn("contained 2 words", retry_text)
            self.assertTrue((project.path / "01_story.md").is_file())

    def test_story_truncation_continues_before_accepting_text(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)), "garden-story", "Garden", 1.0
            )
            (project.path / "00_research.txt").write_text("Verified facts.", encoding="utf-8")
            story = sample_story()
            words = story.split()
            first = " ".join(words[:80])
            second = " ".join(words[80:])
            fake = FakeGemmaClient(
                [
                    ChatReply(first, "length"),
                    ChatReply(second, "stop"),
                ]
            )
            result = project.generate_story(fake)
            self.assertEqual(count_words(result), count_words(story))
            continuation_text = " ".join(
                fake.calls[1]["messages"][-1]["content"].split()
            )
            self.assertIn("Continue from the exact point", continuation_text)

    def test_bible_validation_enforces_required_fields_and_alias_uniqueness(self):
        bible = sample_bible()
        self.assertEqual(validate_bible(bible), bible)
        invalid = sample_bible()
        invalid["characters"][0]["aliases"] = ["MAYA"]
        with self.assertRaisesRegex(GemmaValidationError, "canonical name"):
            validate_bible(invalid)

    def test_chapter_plan_slices_story_exactly_and_rejects_repeated_anchor(self):
        story = sample_story()
        plan = sample_chapter_plan()
        validated, slices = validate_chapter_plan(
            plan,
            story=story,
            minimum_chapters=3,
            maximum_chapters=4,
        )
        self.assertEqual(validated, plan)
        self.assertEqual("".join(item["story"] for item in slices).strip(), story.strip())
        self.assertEqual(len(slices), 3)
        repeated = json.loads(json.dumps(plan))
        repeated["chapters"][1]["opening_words"] = repeated["chapters"][0]["opening_words"]
        with self.assertRaises(GemmaValidationError):
            validate_chapter_plan(
                repeated,
                story=story,
                minimum_chapters=3,
                maximum_chapters=4,
            )

    def test_narration_split_uses_exact_unique_openings(self):
        script = sample_narration()
        payload = sample_split()
        validated, slices = validate_chapter_split(
            payload,
            script=script,
            chapter_count=3,
        )
        self.assertEqual(validated, payload)
        self.assertEqual("".join(slices).strip(), script.strip())
        self.assertEqual(len(slices), 3)

    def test_scene_validation_checks_exact_text_and_registry(self):
        narration = sample_narration().split("\n\n")[0]
        scene_payload = sample_scene_payload(narration)
        validate_scenes(
            scene_payload,
            narration=narration,
            bible=sample_bible(),
            chapter_num=1,
        )
        invalid = json.loads(json.dumps(scene_payload))
        invalid["scenes"][0]["text"] += " Extra."
        with self.assertRaisesRegex(GemmaValidationError, "exactly cover"):
            validate_scenes(
                invalid,
                narration=narration,
                bible=sample_bible(),
                chapter_num=1,
            )

    def test_scene_copy_fallback_preserves_original_words(self):
        narration = sample_narration().split("\n\n")[0]
        invalid = sample_scene_payload(narration)
        invalid["scenes"][0]["text"] = invalid["scenes"][0]["text"].replace(
            "Maya", "Someone"
        )
        restored = restore_scene_cut_points(invalid, narration)
        validate_scenes(
            restored,
            narration=narration,
            bible=sample_bible(),
            chapter_num=1,
        )
        self.assertEqual(
            " ".join(
                " ".join(scene["text"].split()) for scene in restored["scenes"]
            ),
            " ".join(narration.split()),
        )

    def test_image_prompt_compiler_never_includes_narration(self):
        scene = sample_scene_payload(sample_narration().split("\n\n")[0])["scenes"][0]
        scene.update(
            {
                "scene_id": "S001",
                "chapter_index": 1,
                "voiceover": "This spoken line must not reach the image model.",
            }
        )
        compiled = compile_image_prompts(sample_bible(), [scene])
        prompt = compiled[0]["final_image_prompt"]
        self.assertIn("Action and framing", prompt)
        self.assertIn("Maya:", prompt)
        self.assertNotIn("CHAR_1", prompt)
        self.assertNotIn("SET_1", prompt)
        self.assertNotIn("spoken line", prompt)

    def test_full_workflow_persists_history_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            replies = [
                sample_story(),
                sample_bible(),
                sample_chapter_plan(),
                sample_narration(),
                sample_split(),
            ]
            for chapter_index in range(3):
                chapter_narration = sample_narration().split("\n\n")[chapter_index]
                replies.append(sample_scene_payload(chapter_narration))
            fake = FakeGemmaClient(replies)
            project.generate_story(fake)
            project.generate_bible(fake)
            project.plan_chapters(fake)
            project.generate_narration(fake)
            fake_tts = FakeTTSClient()
            project.split_narration(fake, tts_client=fake_tts)
            project.generate_all_scene_chapters(fake)
            prompts = project.compile_prompts()
            scene_assets_client = FakeSceneAssetClient()

            def fake_encode_mp4(frames, output_path, width, height, fps):
                Path(output_path).write_bytes(b"mock mp4")
                return 1

            with patch(
                "explainer_video.gemma_project.animation_frames",
                return_value=[np.zeros((18, 32, 3), dtype=np.uint8)],
            ), patch(
                "explainer_video.gemma_project.encode_mp4",
                side_effect=fake_encode_mp4,
            ):
                assets = project.generate_scene_assets(scene_assets_client)
                resumed_assets = project.generate_scene_assets(scene_assets_client)
            loaded = GemmaProject.load(project.settings, "garden-story")

            self.assertEqual(len(prompts), 6)
            self.assertEqual(len(assets), 6)
            self.assertEqual(resumed_assets, assets)
            self.assertEqual(len(scene_assets_client.image_prompts), 6)
            self.assertEqual(len(scene_assets_client.depth_filenames), 6)
            self.assertTrue(scene_assets_client.asserted_source_is_png)
            self.assertTrue((loaded.path / "00_research.txt").is_file())
            self.assertTrue((loaded.path / "00_brief.json").is_file())
            self.assertTrue((loaded.path / "03_chapter_stories" / "C01.txt").is_file())
            self.assertTrue((loaded.path / "05_narration" / "C01.txt").is_file())
            self.assertTrue((loaded.path / "06_scenes" / "C03.json").is_file())
            self.assertTrue((loaded.path / "07_image_prompts.json").is_file())
            self.assertTrue(
                (loaded.path / "08_scene_assets" / "C01_S001" / "reveal.mp4").is_file()
            )
            self.assertTrue((loaded.path / "05_tts_job.json").is_file())
            self.assertEqual(fake_tts.submitted_path, loaded.path / "04_full_script.txt")
            self.assertEqual(fake.calls[1]["messages"][0]["role"], "system")
            self.assertGreater(len(fake.calls[-1]["messages"]), 10)
            self.assertIsNotNone(fake.calls[2]["schema"])
            self.assertEqual(fake.calls[5]["schema_name"], None)
            self.assertEqual(
                loaded.status()["next_stage"],
                "collect-tts",
            )
            self.assertEqual(loaded.status()["scene_assets_complete"], 6)

    def test_scene_retry_failure_does_not_save_unvalidated_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            project.generate_story(FakeGemmaClient([sample_story()]))
            project.generate_bible(FakeGemmaClient([sample_bible()]))
            project.plan_chapters(FakeGemmaClient([sample_chapter_plan()]))
            project.generate_narration(FakeGemmaClient([sample_narration()]))
            project.split_narration(FakeGemmaClient([sample_split()]))
            chapter_text = (project.path / "05_narration" / "C01.txt").read_text()
            bad = sample_scene_payload(chapter_text)
            bad["scenes"][0]["setting_id"] = "SET_UNKNOWN"
            fake = FakeGemmaClient([bad, bad, bad, bad])
            with self.assertRaisesRegex(GemmaValidationError, "after 3 retries"):
                project.generate_scene_chapter(fake)
            self.assertFalse((project.path / "06_scenes" / "C01.json").exists())
            self.assertEqual(len(fake.calls), 4)

    def test_word_ranges_use_the_specified_tolerances(self):
        self.assertEqual(word_range(100, 0.15), (85, 115))
        self.assertEqual(word_range(100, 0.10), (90, 110))


if __name__ == "__main__":
    unittest.main()
