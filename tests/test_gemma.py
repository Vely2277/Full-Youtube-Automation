import io
import json
import tempfile
import time
import unittest
import wave
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from explainer_video.api import (
    APIContractError,
    JobFailedError,
    JobSubmissionError,
)
from explainer_video.config import Settings
from explainer_video.gemma import (
    ChatReply,
    GemmaAPIError,
    GemmaClient,
    GemmaValidationError,
    MAX_GENERATION_TOKENS,
    OUTPUT_TOKEN_BUDGET,
    REASONING_BUDGET_MESSAGE,
    REASONING_BUDGET_TOKENS,
    has_repetition_loop,
    parse_json_response,
)
from explainer_video.gemma_cli import _choose_mode, _parser
from explainer_video.gemma_project import GemmaProject, _retry_scene_asset_request
from explainer_video.gemma_prompts import (
    MODE_OPTIONS,
    STAGES,
    build_messages,
    mode_vars,
    normalize_mode,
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
    validate_visuals,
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
    return {
        "scenes": [
            {
                "text": parts[0],
                "setting_id": "SET_1",
                "characters": ["CHAR_1"],
                "state_override": "",
            },
            {
                "text": parts[1],
                "setting_id": "SET_1",
                "characters": [],
                "state_override": "",
            },
        ]
    }


def sample_visuals(scene_ids: list[str]):
    description = (
        "Wide shot of Maya tending the rooftop garden, framed slightly right of "
        "center as she leans over a timber bed to press soil around a young "
        "plant. In the foreground, a weathered watering can and leaf edge frame "
        "the lower corner. Behind her, the city's layered rooftops recede beneath "
        "soft evening cloud. Warm side light falls across the bed. Her silhouette "
        "separates from the cool skyline."
    )
    return {
        "visuals": [
            {"id": scene_id, "visual_description": description}
            for scene_id in scene_ids
        ]
    }


def srt_timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def fake_wav_bytes(duration_ms: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(1000)
        wav_file.writeframes(b"\0\0" * duration_ms)
    return buffer.getvalue()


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
        self.script_text = ""

    def submit_file(self, script_path, *, on_job_created=None, on_status=None):
        self.submitted_path = script_path
        self.script_text = script_path.read_text(encoding="utf-8")
        submission = TTSJobSubmission(
            job_id="tts-job-123",
            status="queued",
            word_count=count_words(self.script_text),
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
        cues = []
        for index, word in enumerate(self.script_text.split()):
            start_ms = index * 450
            end_ms = start_ms + 400
            cues.append(
                f"{index + 1}\n"
                f"{srt_timestamp(start_ms)} --> {srt_timestamp(end_ms)}\n"
                f"{word}"
            )
        return TTSJobResult(
            job_id=job_id,
            wav_bytes=fake_wav_bytes(len(self.script_text.split()) * 450),
            srt_text="\n\n".join(cues) + "\n",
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
    )
    (project.path / "00_research.txt").write_text(
        "Validated research: rooftop gardens can support plants and neighbors.",
        encoding="utf-8",
    )
    return project


class FakeSceneAssetClient:
    def __init__(self, *, image_failures=0, depth_failures=0):
        source = np.full((18, 32, 3), 127, dtype=np.uint8)
        depth = np.full((18, 32), 180, dtype=np.uint8)
        self.source_bytes = cv2.imencode(".png", source)[1].tobytes()
        self.depth_bytes = cv2.imencode(".png", depth)[1].tobytes()
        self.image_prompts = []
        self.first_image_flags = []
        self.depth_filenames = []
        self.image_failures_remaining = image_failures
        self.depth_failures_remaining = depth_failures
        self.events = []

    def generate_image(self, prompt, *, job_state_path=None, first_image=None):
        self.image_prompts.append(prompt)
        self.first_image_flags.append(first_image)
        self.events.append(("image", prompt))
        if self.image_failures_remaining:
            self.image_failures_remaining -= 1
            raise APIContractError("temporary image API failure")
        return self.source_bytes

    def estimate_depth(self, image_bytes, filename, *, job_state_path=None):
        self.depth_filenames.append(filename)
        self.events.append(("depth", filename))
        if self.depth_failures_remaining:
            self.depth_failures_remaining -= 1
            raise APIContractError("temporary depth API failure")
        self.asserted_source_is_png = image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        return self.depth_bytes


class GemmaTests(unittest.TestCase):
    def test_terminal_job_failures_do_not_submit_another_attempt(self):
        for error_type in (JobFailedError, JobSubmissionError):
            with self.subTest(error_type=error_type.__name__):
                attempts = []

                def request():
                    attempts.append("submitted")
                    raise error_type("upstream unavailable")

                with patch(
                    "explainer_video.gemma_project.time.sleep"
                ), self.assertRaisesRegex(
                    RuntimeError,
                    "stopped after one job failure",
                ):
                    _retry_scene_asset_request(
                        "Image generation",
                        "C01_S001",
                        request,
                        lambda response: response,
                    )

                self.assertEqual(attempts, ["submitted"])

    def test_scene_asset_cli_parses_scene_id_selection(self):
        args = _parser().parse_args(
            [
                "generate-scene-assets",
                "--project",
                "rooftop-garden",
                "--scene-ids",
                "S023",
                "S010",
                "S019",
            ]
        )

        self.assertEqual(args.scene_ids, ["S023", "S010", "S019"])

    def test_assemble_video_cli_parses_overwrite_option(self):
        args = _parser().parse_args(
            [
                "assemble-video",
                "--project",
                "rooftop-garden",
                "--overwrite",
            ]
        )

        self.assertTrue(args.overwrite)

    def test_audio_cli_parses_production_commands(self):
        plan_args = _parser().parse_args(
            ["plan-audio", "--project", "rooftop-garden", "--overwrite"]
        )
        review_args = _parser().parse_args(
            ["review-audio", "--project", "rooftop-garden"]
        )
        search_args = _parser().parse_args(
            [
                "search-download-audio",
                "--project",
                "rooftop-garden",
                "--max-results-per-query",
                "8",
            ]
        )

        self.assertTrue(plan_args.overwrite)
        self.assertEqual(review_args.command, "review-audio")
        self.assertEqual(search_args.max_results_per_query, 8)

    def test_long_request_logs_waiting_heartbeat(self):
        class SlowGemmaClient:
            def complete(self, *args, **kwargs):
                time.sleep(0.03)
                return ChatReply(content="reply", finish_reason="stop")

        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            with patch(
                "explainer_video.gemma_project.REQUEST_PROGRESS_INTERVAL_SECONDS",
                0.005,
            ), self.assertLogs(
                "explainer_video.gemma_project", level="INFO"
            ) as progress:
                project.send_chat(SlowGemmaClient(), "hello")

        self.assertTrue(
            any("still waiting for the API response" in item for item in progress.output)
        )
        self.assertTrue(any("response received" in item for item in progress.output))

    def test_client_sets_reasoning_budget_and_generation_limit(self):
        settings = project_settings(Path("projects"))
        with patch("explainer_video.gemma.OpenAI") as openai:
            completion = openai.return_value.chat.completions.create

            class CompletionStream:
                def __enter__(self):
                    return iter(
                        [
                            SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        delta=SimpleNamespace(
                                            content=None,
                                            reasoning_content="discard this",
                                        ),
                                        finish_reason=None,
                                    )
                                ]
                            ),
                            SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        delta=SimpleNamespace(
                                            content='{"ok": true}',
                                        ),
                                        finish_reason=None,
                                    )
                                ]
                            ),
                            SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        delta=SimpleNamespace(content=None),
                                        finish_reason="stop",
                                    )
                                ]
                            ),
                        ]
                    )

                def __exit__(self, exc_type, exc_value, traceback):
                    return False

            completion.return_value = CompletionStream()
            client = GemmaClient(settings)
            messages = [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "second"},
            ]
            reply = client.complete(
                messages,
                schema_name="example",
                schema={"type": "object"},
                temperature=0.2,
                extra_body={"repetition_penalty": 1.1},
            )
            request = completion.call_args.kwargs
        self.assertEqual(reply, ChatReply(content='{"ok": true}', finish_reason="stop"))
        self.assertEqual(request["messages"], messages)
        self.assertEqual(request["temperature"], 0.2)
        self.assertEqual(
            request["extra_body"],
            {
                "repetition_penalty": 1.1,
                "reasoning_budget_tokens": REASONING_BUDGET_TOKENS,
                "reasoning_budget_message": REASONING_BUDGET_MESSAGE,
            },
        )
        self.assertTrue(request["stream"])
        self.assertEqual(
            MAX_GENERATION_TOKENS,
            REASONING_BUDGET_TOKENS + OUTPUT_TOKEN_BUDGET,
        )
        self.assertEqual(
            REASONING_BUDGET_MESSAGE,
            "\n\nthinking budget exceeded, let's answer now\n",
        )
        self.assertEqual(request["max_tokens"], MAX_GENERATION_TOKENS)
        self.assertIn("response_format", request)

    def test_client_accepts_review_specific_generation_limit(self):
        settings = project_settings(Path("projects"))

        class CompletionStream:
            def __enter__(self):
                return iter(
                    [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(content="ok"),
                                    finish_reason="stop",
                                )
                            ]
                        )
                    ]
                )

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        with patch("explainer_video.gemma.OpenAI") as openai:
            completion = openai.return_value.chat.completions.create
            completion.return_value = CompletionStream()
            client = GemmaClient(settings)
            client.complete(
                [{"role": "user", "content": "Review the complete plan."}],
                max_tokens=20_000,
            )

        self.assertEqual(completion.call_args.kwargs["max_tokens"], 20_000)

    def test_streaming_stops_when_output_repeats(self):
        repeated_line = (
            "This exact sentence repeats enough words to reveal a stuck generation loop."
        )
        repeated_output = " ".join([repeated_line] * 3)
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=repeated_output),
                        finish_reason=None,
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="This later chunk must be discarded."),
                        finish_reason="stop",
                    )
                ]
            ),
        ]

        class CompletionStream:
            def __enter__(self):
                return iter(chunks)

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        with patch("explainer_video.gemma.OpenAI") as openai:
            openai.return_value.chat.completions.create.return_value = CompletionStream()
            client = GemmaClient(project_settings(Path("projects")))
            reply = client.complete([{"role": "user", "content": "Write an answer."}])

        self.assertTrue(has_repetition_loop(repeated_output))
        self.assertEqual(reply.finish_reason, "repetition")
        self.assertNotIn("later chunk", reply.content)

    def test_parse_json_response_extracts_object_and_ignores_fences_and_think(self):
        payload = parse_json_response(
            '<think>not the answer { "x": 1 }</think>\n```json\n{"ok": true}\n```'
        )
        self.assertEqual(payload, {"ok": True})

    def test_parse_json_response_rejects_truncated_object(self):
        with self.assertRaisesRegex(GemmaValidationError, "incomplete"):
            parse_json_response('{"value": "unfinished"')

    def test_prompt_templates_render_every_stage(self):
        values = {
            **mode_vars(4),
            **size_vars(30.0),
            "TITLE": "Test",
            "RESEARCH": "Validated facts",
            "STORY": "story",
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
            "PREVIOUS_IMAGE": "none",
            "SCENE_LIST": "S001 | 5.0s | setting SET_1 | characters CHAR_1 | state none | narration",
            "SCENE_COUNT": 1,
            "SHOT_TYPES": "Wide shot, Medium shot",
            "ASPECT_RATIO": "16:9",
            "TIMED_SCENES": "S001 | 0.0-1.0s | word",
        }
        for stage in STAGES:
            messages = build_messages(stage, **values)
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertNotIn("{TITLE}", messages[0]["content"] + messages[1]["content"])

    def test_numeric_modes_select_the_original_mode_guides(self):
        self.assertEqual(MODE_OPTIONS["1"][0], "documentary")
        self.assertEqual(MODE_OPTIONS["4"][0], "what_if")
        self.assertEqual(normalize_mode("4"), "what_if")
        self.assertIn("MODE: what-if scenario.", mode_vars(4)["STORY_GUIDE"])

    def test_cli_displays_numbered_modes_and_accepts_a_number(self):
        output = io.StringIO()
        with patch("builtins.input", side_effect=["0", "4"]), redirect_stdout(output):
            mode = _choose_mode(None)
        self.assertEqual(mode, "what_if")
        self.assertIn("Documentary = 1", output.getvalue())
        self.assertIn("What if = 4", output.getvalue())
        self.assertIn("Invalid choice", output.getvalue())

    def test_stage_zero_creates_optional_notes_targets_and_default_mode(self):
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
            self.assertEqual(brief["mode"], "documentary")
            self.assertEqual(brief["style_hint"], "none")
            loaded = GemmaProject.load(project.settings, "garden-story")
            self.assertEqual(loaded.messages, project.messages)

    def test_story_needs_no_research_and_retries_measured_word_count(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)),
                "garden-story",
                "Garden",
                1.0,
                mode=4,
            )
            valid = sample_story()
            fake = FakeGemmaClient(["too short", valid])
            with self.assertLogs(
                "explainer_video.gemma_project", level="INFO"
            ) as progress:
                result = project.generate_story(fake)
            self.assertEqual(result, valid)
            self.assertEqual(len(fake.calls), 2)
            first_prompt = fake.calls[0]["messages"][-1]["content"]
            self.assertIn("No additional story notes were supplied.", first_prompt)
            self.assertIn("MODE: what-if scenario.", first_prompt)
            self.assertNotIn("exceptional long-form creative writer", first_prompt)
            self.assertEqual(fake.calls[1]["messages"][-1]["content"], first_prompt)
            self.assertTrue((project.path / "01_story.md").is_file())
            loaded = GemmaProject.load(project.settings, "garden-story")
            self.assertEqual(loaded.metadata["mode"], "what_if")
            output = "\n".join(progress.output)
            self.assertIn("sending API request", output)
            self.assertIn("response received", output)
            self.assertIn("story attempt 1/5", output)
            self.assertIn("story attempt 2/5", output)

    def test_api_failure_logs_elapsed_request_and_preserves_project(self):
        class FailingGemmaClient:
            def complete(self, *args, **kwargs):
                raise GemmaAPIError("Connection error")

        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            with self.assertLogs(
                "explainer_video.gemma_project", level="INFO"
            ) as progress:
                with self.assertRaisesRegex(GemmaAPIError, "Connection error"):
                    project.generate_story(FailingGemmaClient())

            self.assertTrue(any("sending API request" in item for item in progress.output))
            self.assertTrue(any("request failed after" in item for item in progress.output))
            self.assertFalse((project.path / "01_story.md").exists())

    def test_story_truncation_retries_with_the_original_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)), "garden-story", "Garden", 1.0
            )
            (project.path / "00_research.txt").write_text("Verified facts.", encoding="utf-8")
            story = sample_story()
            words = story.split()
            first = " ".join(words[:80])
            fake = FakeGemmaClient(
                [
                    ChatReply(first, "length"),
                    ChatReply(story, "stop"),
                ]
            )
            result = project.generate_story(fake)
            self.assertEqual(count_words(result), count_words(story))
            self.assertEqual(
                [
                    message["content"]
                    for message in project.messages
                    if message["role"] == "assistant"
                ],
                [story],
            )
            self.assertEqual(
                fake.calls[1]["messages"][-1]["content"],
                fake.calls[0]["messages"][-1]["content"],
            )

    def test_truncated_story_is_retried_only_once(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)), "garden-story", "Garden", 1.0
            )
            (project.path / "00_research.txt").write_text("Verified facts.", encoding="utf-8")
            fake = FakeGemmaClient(
                [
                    ChatReply("partial story", "length"),
                    ChatReply("partial story again", "length"),
                    ChatReply(sample_story(), "stop"),
                ]
            )

            with self.assertRaisesRegex(GemmaValidationError, "after 2 attempts"):
                project.generate_story(fake)

            self.assertEqual(len(fake.calls), 2)
            self.assertFalse((project.path / "01_story.md").exists())
            self.assertEqual(project.messages, [])

    def test_repeated_story_output_retries_from_the_original_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            project = GemmaProject.create(
                project_settings(Path(directory)), "garden-story", "Garden", 1.0
            )
            (project.path / "00_research.txt").write_text("Verified facts.", encoding="utf-8")
            story = sample_story()
            fake = FakeGemmaClient(
                [
                    ChatReply("repeated partial output", "repetition"),
                    ChatReply(story, "stop"),
                ]
            )

            result = project.generate_story(fake)

            self.assertEqual(result, story)
            self.assertEqual(len(fake.calls), 2)
            self.assertEqual(
                fake.calls[1]["messages"][-1]["content"],
                fake.calls[0]["messages"][-1]["content"],
            )
            self.assertEqual(
                [
                    message["content"]
                    for message in project.messages
                    if message["role"] == "assistant"
                ],
                [story],
            )

    def test_narration_length_retry_adds_count_feedback_to_original_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            project.generate_story(FakeGemmaClient([sample_story()]))
            project.generate_bible(FakeGemmaClient([sample_bible()]))
            project.plan_chapters(FakeGemmaClient([sample_chapter_plan()]))
            short_narration = _fixed_words(
                "At sunrise Maya measured the empty rooftop beside the old water tank",
                120,
                "narration",
            )
            fake = FakeGemmaClient([short_narration, sample_narration()])

            narration = project.generate_narration(fake)

            first_prompt = fake.calls[0]["messages"][-1]["content"]
            retry_prompt = fake.calls[1]["messages"][-1]["content"]
            self.assertEqual(narration, sample_narration())
            self.assertNotIn("The previous draft had", first_prompt)
            self.assertTrue(
                retry_prompt.startswith(
                    first_prompt
                    + "\n\nThe previous draft had 120 words. The required range "
                    "is 131–159; the target is 145.\n"
                )
            )
            self.assertIn(
                "Rewrite the complete voiceover from the beginning",
                retry_prompt,
            )
            self.assertIn(
                "Output only the replacement voiceover.",
                retry_prompt,
            )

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

    def test_scene_validation_restores_source_punctuation_and_checks_words(self):
        narration = sample_narration().split("\n\n")[0]
        scene_payload = sample_scene_payload(narration)
        validated = validate_scenes(
            scene_payload,
            narration=narration,
            bible=sample_bible(),
            chapter_num=1,
        )
        self.assertEqual(
            "".join(scene["text"] for scene in validated["scenes"]),
            narration,
        )
        invalid = json.loads(json.dumps(scene_payload))
        invalid["scenes"][0]["text"] += " Extra."
        with self.assertRaisesRegex(GemmaValidationError, "differs at word"):
            validate_scenes(
                invalid,
                narration=narration,
                bible=sample_bible(),
                chapter_num=1,
            )
        invalid = json.loads(json.dumps(scene_payload))
        invalid["scenes"][0]["text"] = invalid["scenes"][0]["text"].replace(
            "Maya", "maya"
        )
        invalid["scenes"][1]["text"] = (
            invalid["scenes"][1]["text"].rstrip().rstrip(".")
        )
        validated = validate_scenes(
            invalid,
            narration=narration,
            bible=sample_bible(),
            chapter_num=1,
        )
        self.assertEqual(
            "".join(scene["text"] for scene in validated["scenes"]),
            narration,
        )

    def test_visual_validation_requires_exact_order_and_description_shape(self):
        payload = sample_visuals(["S001", "S002"])
        self.assertEqual(
            validate_visuals(payload, expected_scene_ids=["S001", "S002"]),
            payload,
        )
        with self.assertRaisesRegex(GemmaValidationError, "exactly match"):
            validate_visuals(
                sample_visuals(["S002", "S001"]),
                expected_scene_ids=["S001", "S002"],
            )

    def test_scene_validation_allows_semantic_splits_and_unseen_characters(self):
        narration = "Maya reflects quietly."
        scene = {
            "text": narration,
            "setting_id": None,
            "characters": [],
            "state_override": "",
        }
        payload = {"scenes": [scene]}
        validate_scenes(
            payload,
            narration=narration,
            bible=sample_bible(),
            chapter_num=1,
        )
        scene["scene_id"] = "S001"
        scene["visual_description"] = (
            "Wide shot of an empty rooftop under soft evening light, "
            "with the quiet composition emphasizing reflection and stillness "
            "across the open space, with gentle shadows and a calm horizon."
        )
        compiled = compile_image_prompts(sample_bible(), [scene])[0]
        self.assertNotIn("Setting:", compiled["final_image_prompt"])
        self.assertNotIn("Maya:", compiled["final_image_prompt"])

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
            "".join(scene["text"] for scene in restored["scenes"]),
            narration,
        )

    def test_image_prompt_compiler_never_includes_narration(self):
        scene = sample_scene_payload(sample_narration().split("\n\n")[0])["scenes"][0]
        scene.update(
            {
                "scene_id": "S001",
                "chapter_index": 1,
                "voiceover": "This spoken line must not reach the image model.",
                "visual_description": (
                    "Wide shot of Maya tending the rooftop garden beneath evening "
                    "clouds, with layered city rooftops in soft natural light."
                ),
            }
        )
        compiled = compile_image_prompts(sample_bible(), [scene])
        prompt = compiled[0]["final_image_prompt"]
        self.assertIn("Action and framing", prompt)
        self.assertIn("Maya:", prompt)
        self.assertNotIn("CHAR_1", prompt)
        self.assertNotIn("SET_1", prompt)
        self.assertNotIn("spoken line", prompt)

    def test_scene_assets_run_in_phases_retry_and_resume_from_saved_images(self):
        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            prompts = [
                {
                    "scene_id": f"S00{index}",
                    "chapter_index": 1,
                    "source_scene_ids": [f"S00{index}"],
                    "source_chapter_indices": [1],
                    "text": f"Scene {index}",
                    "final_image_prompt": f"Detailed image prompt {index}",
                    "start_time_ms": (index - 1) * 3000,
                    "end_time_ms": index * 3000,
                    "duration_ms": 3000,
                }
                for index in range(1, 3)
            ]
            client = FakeSceneAssetClient(image_failures=1, depth_failures=4)
            animation_calls = []

            def fake_encode_mp4(frames, output_path, width, height, fps):
                client.events.append(("render", Path(output_path).parent.parent.name))
                Path(output_path).write_bytes(b"mock mp4")
                return 1

            def fake_animation_frames(color_bgr, depth_u8, **kwargs):
                animation_calls.append(kwargs)
                return [np.zeros((18, 32, 3), dtype=np.uint8)]

            with patch.object(project, "compile_prompts", return_value=prompts), patch(
                "explainer_video.gemma_project.animation_frames",
                side_effect=fake_animation_frames,
            ), patch(
                "explainer_video.gemma_project.encode_mp4",
                side_effect=fake_encode_mp4,
            ), patch("explainer_video.gemma_project.time.sleep"), self.assertLogs(
                "explainer_video.gemma_project", level="INFO"
            ) as captured_logs:
                with self.assertRaisesRegex(
                    RuntimeError, "Depth estimation .* failed after 4 attempts"
                ):
                    project.generate_scene_assets(client)

                self.assertEqual(
                    [event[0] for event in client.events],
                    ["image", "image", "image", "depth", "depth", "depth", "depth"],
                )
                for prompt in prompts:
                    asset_id = f"C01_{prompt['scene_id']}"
                    self.assertTrue(
                        (
                            project.path
                            / "08_scene_assets"
                            / asset_id
                            / "source.png"
                        ).is_file()
                    )

                client.depth_failures_remaining = 0
                assets = project.generate_scene_assets(client)
                event_count = len(client.events)
                first_source = (
                    project.path
                    / "08_scene_assets"
                    / "C01_S001"
                    / "source.png"
                )
                first_source.write_bytes(b"invalid image data")
                project.generate_scene_assets(client)

            self.assertEqual(len(assets), 2)
            self.assertEqual(
                [event[0] for event in client.events],
                [
                    "image",
                    "image",
                    "image",
                    "depth",
                    "depth",
                    "depth",
                    "depth",
                    "depth",
                    "depth",
                    "render",
                    "render",
                    "image",
                    "depth",
                    "render",
                ],
            )
            self.assertEqual(
                [event[0] for event in client.events[event_count:]],
                ["image", "depth", "render"],
            )
            self.assertEqual(len(client.image_prompts), 4)
            self.assertEqual(len(animation_calls), 3)
            self.assertTrue(
                all(
                    (
                        call["drawing_frames"],
                        call["bw_hold_frames"],
                        call["color_wipe_frames"],
                        call["final_hold_frames"],
                    )
                    == (2, 1, 1, 2)
                    for call in animation_calls
                )
            )
            self.assertTrue(
                any("Image confirmed and saved" in line for line in captured_logs.output)
            )
            self.assertTrue(
                any("Retrying in" in line for line in captured_logs.output)
            )

    def test_scene_assets_can_select_ids_in_project_order(self):
        with tempfile.TemporaryDirectory() as directory:
            project = make_project(Path(directory))
            prompts = [
                {
                    "scene_id": f"S00{index}",
                    "chapter_index": 1,
                    "source_scene_ids": [f"S00{index}"],
                    "source_chapter_indices": [1],
                    "text": f"Scene {index}",
                    "final_image_prompt": f"Detailed image prompt {index}",
                    "start_time_ms": (index - 1) * 3000,
                    "end_time_ms": index * 3000,
                    "duration_ms": 3000,
                }
                for index in range(1, 4)
            ]
            client = FakeSceneAssetClient()
            resumed_client = FakeSceneAssetClient()

            def fake_encode_mp4(frames, output_path, width, height, fps):
                Path(output_path).write_bytes(b"mock mp4")
                return 1

            with patch.object(project, "compile_prompts", return_value=prompts), patch(
                "explainer_video.gemma_project.animation_frames",
                return_value=[np.zeros((18, 32, 3), dtype=np.uint8)],
            ), patch(
                "explainer_video.gemma_project.encode_mp4",
                side_effect=fake_encode_mp4,
            ):
                project.generate_scene_assets(client, scene_ids=["S001"])
                assets = project.generate_scene_assets(
                    resumed_client, scene_ids=["S003", "S001"]
                )
                with self.assertRaisesRegex(ValueError, "Unknown scene ID"):
                    project.generate_scene_assets(
                        resumed_client, scene_ids=["S999"]
                    )

            self.assertEqual(client.image_prompts, ["Detailed image prompt 1"])
            self.assertEqual(resumed_client.image_prompts, ["Detailed image prompt 3"])
            self.assertEqual(resumed_client.first_image_flags, [False])
            self.assertEqual(len(assets), 2)
            self.assertEqual(
                [Path(asset["source_path"]).parent.name for asset in assets],
                ["C01_S001", "C01_S003"],
            )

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
            _, chapter_narrations = validate_chapter_split(
                sample_split(),
                script=sample_narration(),
                chapter_count=3,
            )
            for chapter_narration in chapter_narrations:
                replies.append(sample_scene_payload(chapter_narration))
            fake = FakeGemmaClient(replies)
            project.generate_story(fake)
            project.generate_bible(fake)
            project.plan_chapters(fake)
            project.generate_narration(fake)
            fake_tts = FakeTTSClient()
            project.split_narration(fake, tts_client=fake_tts)
            project.generate_all_scene_chapters(fake)
            self.assertEqual(project.status()["next_stage"], "collect-tts")
            with self.assertRaisesRegex(ValueError, "Collect the completed TTS"):
                project.compile_prompts()
            project.collect_tts(fake_tts)
            self.assertEqual(project.status()["next_stage"], "compile-prompts")
            visual_client = FakeGemmaClient(
                [
                    sample_visuals(["S001", "S002"]),
                    sample_visuals(["S003", "S004"]),
                    sample_visuals(["S005", "S006"]),
                ]
            )
            prompts = project.compile_prompts(visual_client)
            self.assertTrue(
                all(
                    prompt["end_time_ms"] > prompt["start_time_ms"]
                    for prompt in prompts
                )
            )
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
            self.assertEqual(len(visual_client.calls), 3)
            self.assertIn(
                "Wide shot of Maya tending the rooftop garden",
                visual_client.calls[1]["messages"][0]["content"],
            )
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
            self.assertTrue((loaded.path / "06_visuals.json").is_file())
            self.assertEqual(fake_tts.submitted_path, loaded.path / "04_full_script.txt")
            self.assertEqual(fake.calls[1]["messages"][0]["role"], "user")
            self.assertEqual(len(fake.calls[-1]["messages"]), 1)
            self.assertIsNotNone(fake.calls[2]["schema"])
            self.assertEqual(
                fake.calls[5]["schema_name"],
                "gemma_scene_segmentation",
            )
            self.assertEqual(
                loaded.status()["next_stage"],
                "assemble-video",
            )
            (loaded.path / "09_final_video.mp4").write_bytes(b"mock final video")
            self.assertTrue(loaded.status()["final_video_ready"])
            self.assertEqual(loaded.status()["next_stage"], "complete")
            self.assertTrue(loaded.status()["scene_timing_ready"])
            self.assertTrue(loaded.status()["scene_visuals_ready"])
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
            with self.assertRaisesRegex(GemmaValidationError, "after 4 attempts"):
                project.generate_scene_chapter(fake)
            self.assertFalse((project.path / "06_scenes" / "C01.json").exists())
            self.assertEqual(len(fake.calls), 4)

    def test_word_ranges_use_the_specified_tolerances(self):
        self.assertEqual(word_range(100, 0.15), (85, 115))
        self.assertEqual(word_range(100, 0.10), (90, 110))


if __name__ == "__main__":
    unittest.main()
