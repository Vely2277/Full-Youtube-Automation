from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

import cv2

from explainer_video.api import (
    APIContractError,
    JobFailedError,
    JobSubmissionError,
    ServiceClient,
)
from explainer_video.config import Settings
from explainer_video.editor import FINAL_VIDEO_FILENAME
from explainer_video.gemma import (
    ChatReply,
    GemmaClient,
    GemmaAPIError,
    GemmaValidationError,
    OUTPUT_FAILURE_FINISH_REASONS,
    parse_json_response,
)
from explainer_video.gemma_prompts import (
    DEFAULT_ASPECT_RATIO,
    GEMMA_EXTRA_BODY,
    SHOT_TYPES,
    STAGES,
    build_messages,
    format_chapter_stories,
    format_chapters_list,
    format_names,
    format_previous_image,
    format_previous_scene,
    format_scene_list,
    format_ids,
    mode_vars,
    normalize_mode,
    size_vars,
)
from explainer_video.gemma_workflow import (
    BIBLE_SCHEMA,
    CHAPTER_SPLIT_SCHEMA,
    SCENES_SHAPE,
    VISUALS_SCHEMA,
    compile_image_prompts,
    count_words,
    dynamic_chapter_schema,
    validate_bible,
    validate_chapter_plan,
    validate_chapter_split,
    validate_narration_text,
    validate_scenes,
    validate_visuals,
    validate_story_text,
    word_range,
)
from explainer_video.renderer import (
    animation_frames,
    animation_phase_frame_counts,
    fit_image,
    read_color_image,
    read_depth_map,
)
from explainer_video.scene_timing import (
    align_and_merge_scenes,
    wav_duration_ms,
)
from explainer_video.tts import TTSClient, TTSJobResult, TTSJobSubmission
from explainer_video.video import encode_mp4


PROJECT_SCHEMA_VERSION = 3
MAX_RETRIES = 3
MAX_OUTPUT_FAILURE_RETRIES = 1
MAX_TOTAL_ATTEMPTS = MAX_RETRIES + MAX_OUTPUT_FAILURE_RETRIES + 1
REQUEST_PROGRESS_INTERVAL_SECONDS = 30.0
PROJECT_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}\Z")
logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class GemmaCompletionClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema_name: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> ChatReply: ...


class SceneAssetService(Protocol):
    def generate_image(
        self,
        prompt: str,
        *,
        job_state_path: Path | None = None,
        first_image: bool | None = None,
    ) -> bytes: ...

    def estimate_depth(
        self,
        image_bytes: bytes,
        filename: str,
        *,
        job_state_path: Path | None = None,
    ) -> bytes: ...


def _clear_asset_job_state(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    if not path.is_file():
        raise FileExistsError(f"API job state path is not a file: {path}")
    path.unlink()


def _retry_scene_asset_request(
    stage: str,
    asset_id: str,
    request: Callable[[], bytes],
    validate: Callable[[bytes], _T],
    *,
    job_state_path: Path | None = None,
) -> _T:
    max_attempts = MAX_RETRIES + 1
    for attempt in range(1, max_attempts + 1):
        try:
            response = request()
            try:
                return validate(response)
            except ValueError as exc:
                _clear_asset_job_state(job_state_path)
                raise APIContractError(
                    f"{stage} API returned an invalid image: {exc}"
                ) from exc
        except (JobFailedError, JobSubmissionError) as exc:
            raise RuntimeError(
                f"{stage} for {asset_id} stopped after one job failure: {exc}"
            ) from exc
        except APIContractError as exc:
            if attempt == max_attempts:
                raise RuntimeError(
                    f"{stage} for {asset_id} failed after {max_attempts} "
                    f"attempts: {exc}"
                ) from exc
            delay = min(2 ** (attempt - 1), 8)
            logger.warning(
                "%s for %s failed on attempt %d/%d: %s. Retrying in %d seconds.",
                stage,
                asset_id,
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError(f"{stage} for {asset_id} ended without a result.")


def _voiceover_length_retry_prompt(
    initial_prompt: str,
    *,
    actual_words: int,
    target_words: int,
) -> str:
    minimum, maximum = word_range(target_words, 0.10)
    retry_note = (
        f"The previous draft had {actual_words} words. The required range is "
        f"{minimum}–{maximum}; the target is {target_words}.\n"
        "Rewrite the complete voiceover from the beginning, following all original "
        "narration instructions and the supplied story. Aim towards the target; do "
        "not continue the previous draft, pad, or repeat content. Preserve the "
        "required narration format. Output only the replacement voiceover."
    )
    return f"{initial_prompt}\n\n{retry_note}"


def _retry_after_failure(
    reply: ChatReply,
    *,
    output_retry_used: bool,
    validation_retries: int,
) -> tuple[bool, bool, int]:
    if reply.finish_reason in OUTPUT_FAILURE_FINISH_REASONS:
        return not output_retry_used, True, validation_retries
    if output_retry_used or validation_retries >= MAX_RETRIES:
        return False, output_retry_used, validation_retries
    return True, output_retry_used, validation_retries + 1


def _raise_for_incomplete_reply(reply: ChatReply, deliverable: str) -> None:
    if reply.finish_reason == "length":
        raise GemmaValidationError(
            f"{deliverable} response was truncated at the token limit."
        )
    if reply.finish_reason == "repetition":
        raise GemmaValidationError(
            f"{deliverable} response was stopped after repeated output was detected."
        )


def project_path(projects_dir: Path, project_id: str) -> Path:
    if not PROJECT_SLUG_PATTERN.fullmatch(project_id):
        raise ValueError("Project ID must use lowercase letters, numbers, and hyphens.")
    return projects_dir / project_id


@dataclass
class GemmaProject:
    path: Path
    metadata: dict[str, Any]
    messages: list[dict[str, str]]
    settings: Settings

    @classmethod
    def create(
        cls,
        settings: Settings,
        project_id: str,
        title: str,
        target_minutes: float,
        *,
        mode: str | int = "documentary",
        style_hint: str = "none",
    ) -> GemmaProject:
        path = project_path(settings.gemma_projects_dir, project_id)
        if path.exists():
            raise FileExistsError(f"Gemma project already exists: {project_id}")
        if not title.strip():
            raise ValueError("Project title cannot be empty.")
        if not math.isfinite(float(target_minutes)) or target_minutes <= 0:
            raise ValueError("Target runtime must be a positive finite number.")
        mode_name = normalize_mode(mode)
        if not isinstance(style_hint, str):
            raise TypeError("Style hint must be text.")
        targets = size_vars(float(target_minutes), settings.gemma_words_per_minute)
        metadata = {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project_id": project_id,
            "title": title.strip(),
            "mode": mode_name,
            "style_hint": style_hint.strip() or "none",
            "target_minutes": targets["TARGET_MINUTES"],
            "words_per_minute": settings.gemma_words_per_minute,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        brief = _brief_from_metadata(metadata, targets)
        path.mkdir(parents=True)
        try:
            (path / "00_research.txt").write_text("", encoding="utf-8")
            for directory in (
                "03_chapter_stories",
                "05_narration",
                "06_scenes",
                "08_scene_assets",
            ):
                (path / directory).mkdir()
            _atomic_write_json(path / "project.json", metadata)
            _atomic_write_json(path / "00_brief.json", brief)
            _atomic_write_json(path / "messages.json", [])
        except OSError:
            raise
        return cls(
            path=path,
            metadata=metadata,
            messages=[],
            settings=settings,
        )

    @classmethod
    def load(cls, settings: Settings, project_id: str) -> GemmaProject:
        path = project_path(settings.gemma_projects_dir, project_id)
        if not path.is_dir():
            raise FileNotFoundError(f"Gemma project does not exist: {project_id}")
        metadata = _read_json_object(path / "project.json")
        if metadata.get("schema_version") != PROJECT_SCHEMA_VERSION:
            raise ValueError(
                f"Project {project_id} uses an older or unsupported schema. "
                "Its files were left untouched; create a new project for this workflow."
            )
        if metadata.get("project_id") != project_id:
            raise ValueError("Project ID does not match the project folder.")
        if not isinstance(metadata.get("title"), str) or not metadata["title"].strip():
            raise ValueError("Project metadata must contain a non-empty title.")
        normalize_mode(metadata.get("mode", "documentary"))
        minutes = metadata.get("target_minutes")
        wpm = metadata.get("words_per_minute")
        if (
            isinstance(minutes, bool)
            or not isinstance(minutes, (int, float))
            or not math.isfinite(float(minutes))
            or float(minutes) <= 0
        ):
            raise ValueError("Project target runtime must be positive and finite.")
        if (
            isinstance(wpm, bool)
            or not isinstance(wpm, (int, float))
            or not math.isfinite(float(wpm))
            or float(wpm) <= 0
        ):
            raise ValueError("Project words_per_minute must be positive and finite.")
        brief = _read_json_object(path / "00_brief.json")
        expected_targets = size_vars(float(minutes), float(wpm))
        if brief != _brief_from_metadata(metadata, expected_targets):
            raise ValueError("Saved brief does not match the project settings.")
        if not (path / "00_research.txt").is_file():
            raise FileNotFoundError(f"Project research file is missing: {path / '00_research.txt'}")
        messages = _read_messages(path / "messages.json")
        project = cls(path=path, metadata=metadata, messages=messages, settings=settings)
        project._validate_saved_artifacts()
        return project

    @property
    def title(self) -> str:
        return str(self.metadata["title"])

    @property
    def target_minutes(self) -> float:
        return float(self.metadata["target_minutes"])

    @property
    def targets(self) -> dict[str, Any]:
        return size_vars(
            self.target_minutes, float(self.metadata["words_per_minute"])
        )

    def generate_story(self, client: GemmaClient) -> str:
        story_path = self.path / "01_story.md"
        if story_path.exists():
            raise FileExistsError("This project already has an accepted story.")
        research = (self.path / "00_research.txt").read_text(encoding="utf-8").strip()
        values = {
            **mode_vars(self.metadata.get("mode", "documentary")),
            **self.targets,
            "TITLE": self.title,
            "RESEARCH": research or "No additional story notes were supplied.",
        }
        prompt = _stage_user_prompt("story", values)
        story = self._generate_text(
            client,
            prompt,
            stage="story",
            target_words=int(self.targets["STORY_TARGET_WORDS"]),
        )
        _atomic_write_text(story_path, story + "\n")
        return story

    def generate_bible(self, client: GemmaClient) -> dict[str, Any]:
        story = self._load_story()
        values = {
            "TITLE": self.title,
            "STYLE_HINT": self.metadata.get("style_hint", "none"),
            "STORY": story,
        }
        prompt = _stage_user_prompt("bible", values)
        bible = self._request_json(
            client,
            prompt,
            stage="bible",
            schema_name="gemma_story_bible",
            schema=BIBLE_SCHEMA,
            validator=validate_bible,
        )
        _atomic_write_json(self.path / "02_bible.json", bible)
        return bible

    def plan_chapters(self, client: GemmaClient) -> list[dict[str, str]]:
        story = self._load_story()
        self._load_bible()
        if (self.path / "03_chapters.json").exists():
            raise FileExistsError("This project already has an accepted chapter plan.")
        values = {
            **self.targets,
            "TITLE": self.title,
            "STORY": story,
        }
        prompt = _stage_user_prompt("chapters", values)
        schema = dynamic_chapter_schema(
            int(self.targets["MIN_CHAPTERS"]),
            int(self.targets["MAX_CHAPTERS"]),
        )

        def validate(payload: dict[str, Any]) -> dict[str, Any]:
            validated, chapter_stories = validate_chapter_plan(
                payload,
                story=story,
                minimum_chapters=int(self.targets["MIN_CHAPTERS"]),
                maximum_chapters=int(self.targets["MAX_CHAPTERS"]),
            )
            self._pending_chapter_stories = chapter_stories
            return validated

        plan = self._request_json(
            client,
            prompt,
            stage="chapters",
            schema_name="gemma_chapter_plan",
            schema=schema,
            validator=validate,
        )
        chapter_stories = getattr(self, "_pending_chapter_stories", None)
        if not isinstance(chapter_stories, list):
            raise GemmaValidationError("Validated chapter story slices are unavailable.")
        _atomic_write_json(self.path / "03_chapters.json", plan)
        for index, chapter in enumerate(chapter_stories, start=1):
            _atomic_write_text(
                self.path / "03_chapter_stories" / f"C{index:02d}.txt",
                chapter["story"],
            )
        return chapter_stories

    def generate_narration(self, client: GemmaClient) -> str:
        narration_path = self.path / "04_full_script.txt"
        if narration_path.exists():
            raise FileExistsError("This project already has accepted narration.")
        story = self._load_story()
        bible = self._load_bible()
        plan = self._load_chapter_plan()
        chapter_stories = self._load_chapter_stories(plan)
        del chapter_stories
        names = format_names(bible)
        chapters = format_chapters_list(plan["chapters"])
        values = {
            **mode_vars(self.metadata.get("mode", "documentary")),
            **self.targets,
            "TITLE": self.title,
            "NAME_LIST": names,
            "CHAPTERS_LIST": chapters,
            "STORY": story,
        }
        prompt = _stage_user_prompt("narration", values)
        narration = self._generate_text(
            client,
            prompt,
            stage="narration",
            target_words=int(self.targets["NARRATION_TARGET_WORDS"]),
        )
        _atomic_write_text(narration_path, narration + "\n")
        return narration

    def split_narration(
        self,
        client: GemmaClient,
        *,
        tts_client: TTSClient | None = None,
    ) -> list[str]:
        script = self._load_narration()
        plan = self._load_chapter_plan()
        chapter_stories = self._load_chapter_stories(plan)
        if tts_client is not None:
            self.start_tts(tts_client)
        if (self.path / "04_chapter_split.json").exists():
            raise FileExistsError("This project already has an accepted narration split.")
        values = {
            "FULL_SCRIPT": script,
            "CHAPTER_STORIES": format_chapter_stories(chapter_stories),
            "CHAPTER_COUNT": len(plan["chapters"]),
        }
        prompt = _stage_user_prompt("split", values)
        chapter_texts: list[str] = []

        def validate(payload: dict[str, Any]) -> dict[str, Any]:
            validated, slices = validate_chapter_split(
                payload,
                script=script,
                chapter_count=len(plan["chapters"]),
            )
            chapter_texts[:] = slices
            return validated

        split = self._request_json(
            client,
            prompt,
            stage="split",
            schema_name="gemma_narration_chapter_split",
            schema=CHAPTER_SPLIT_SCHEMA,
            validator=validate,
        )
        if len(chapter_texts) != len(plan["chapters"]):
            raise GemmaValidationError("Validated narration chapter slices are unavailable.")
        _atomic_write_json(self.path / "04_chapter_split.json", split)
        for index, text in enumerate(chapter_texts, start=1):
            _atomic_write_text(
                self.path / "05_narration" / f"C{index:02d}.txt",
                text,
            )
        return chapter_texts

    def generate_scene_chapter(
        self, client: GemmaClient
    ) -> dict[str, Any] | None:
        bible = self._load_bible()
        plan = self._load_chapter_plan()
        narration_chapters = self._load_narration_chapters(plan)
        story_chapters = self._load_chapter_stories(plan)
        completed = self._load_scene_chapters(plan, bible, narration_chapters)
        next_index = next(
            (
                index
                for index in range(1, len(plan["chapters"]) + 1)
                if index not in completed
            ),
            None,
        )
        if next_index is None:
            return None

        previous_scenes = [
            scene
            for index in sorted(completed)
            for scene in completed[index]["scenes"]
        ]
        previous_scene = previous_scenes[-1] if previous_scenes else None
        chapter = plan["chapters"][next_index - 1]
        values = {
            **mode_vars(self.metadata.get("mode", "documentary")),
            "CHAPTER_INDEX": next_index,
            "CHAPTER_COUNT": len(plan["chapters"]),
            "CHAPTER_TITLE": chapter["title"],
            "BIBLE_JSON": json.dumps(bible, ensure_ascii=False, indent=2),
            "PREVIOUS_SCENE": format_previous_scene(previous_scene),
            "CHAPTER_STORY": story_chapters[next_index - 1]["story"],
            "CHAPTER_NARRATION": narration_chapters[next_index - 1],
            "SETTING_IDS": format_ids([item["id"] for item in bible["settings"]]),
            "CHARACTER_IDS": format_ids(
                [item["id"] for item in bible["characters"]]
            ),
        }
        prompt = _stage_user_prompt("scenes", values)
        last_error: GemmaValidationError | None = None
        output_retry_used = False
        validation_retries = 0
        attempts_made = 0
        for attempt in range(MAX_TOTAL_ATTEMPTS):
            attempts_made = attempt + 1
            reply = self._send(
                client,
                prompt,
                schema_name="gemma_scene_segmentation",
                schema=SCENES_SHAPE,
                temperature=STAGES["scenes"]["temperature"],
                progress_label=(
                    f"scene chapter {next_index}, attempt "
                    f"{attempts_made}/{MAX_TOTAL_ATTEMPTS}"
                ),
            )
            try:
                _raise_for_incomplete_reply(
                    reply, f"Chapter {next_index} scene JSON"
                )
                payload = parse_json_response(reply.content)
                payload = validate_scenes(
                    payload,
                    narration=narration_chapters[next_index - 1],
                    bible=bible,
                    chapter_num=next_index,
                )
                return self._save_scene_chapter(next_index, payload, completed)
            except GemmaValidationError as exc:
                last_error = exc
                retry, output_retry_used, validation_retries = _retry_after_failure(
                    reply,
                    output_retry_used=output_retry_used,
                    validation_retries=validation_retries,
                )
                if retry:
                    logger.info(
                        "Gemma scene chapter %d failed validation: %s. Retrying "
                        "(%d/%d).",
                        next_index,
                        exc,
                        attempts_made,
                        MAX_TOTAL_ATTEMPTS,
                    )
                else:
                    break

        if last_error is None:
            raise GemmaValidationError("Gemma scenes could not be validated.")
        raise GemmaValidationError(
            f"Chapter {next_index} scene generation failed after "
            f"{attempts_made} attempts: {last_error}"
        ) from last_error

    def generate_all_scene_chapters(self, client: GemmaClient) -> list[dict[str, Any]]:
        generated = []
        while True:
            chapter = self.generate_scene_chapter(client)
            if chapter is None:
                return generated
            generated.append(chapter)

    def compile_prompts(
        self, client: GemmaCompletionClient | None = None
    ) -> list[dict[str, Any]]:
        bible = self._load_bible()
        plan = self._load_chapter_plan()
        narration_chapters = self._load_narration_chapters(plan)
        scene_chapters = self._load_scene_chapters(
            plan, bible, narration_chapters, require_all=True
        )
        manifest = self._time_scene_manifest(
            self._build_scene_manifest(scene_chapters)
        )
        manifest = self._resolve_scene_visuals(
            manifest,
            bible=bible,
            plan=plan,
            client=client,
        )
        if manifest is None:
            raise ValueError(
                "Generate and validate the visual descriptions before compiling "
                "image prompts."
            )
        compiled = compile_image_prompts(bible, manifest)
        _atomic_write_json(self.path / "07_image_prompts.json", compiled)
        return compiled

    def plan_audio(
        self,
        client: GemmaCompletionClient,
        *,
        overwrite: bool = False,
    ) -> Path:
        from explainer_video.audio_workflow import plan_project_audio

        return plan_project_audio(self, client, overwrite=overwrite)

    def review_audio(self, client: GemmaCompletionClient) -> dict[str, Any]:
        from explainer_video.audio_workflow import review_project_audio

        return review_project_audio(self, client)

    def search_download_audio(
        self,
        *,
        max_results_per_query: int = 5,
    ) -> dict[str, Any]:
        from explainer_video.audio_workflow import AUDIO_PLAN_PATH, AUDIO_SOUNDS_PATH

        status = self.status()
        if status["audio_review_ready"] is not True:
            raise ValueError("Complete audio planning and review before searching assets.")
        plan_path = self.path / AUDIO_PLAN_PATH
        plan_bytes = plan_path.read_bytes()
        try:
            plan = json.loads(plan_bytes)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Saved audio plan is invalid JSON: {plan_path}") from exc
        if not isinstance(plan, dict):
            raise ValueError("Saved audio plan must be a JSON object.")
        try:
            from explainer_video.audio_library import search_and_download_audio_assets
        except ModuleNotFoundError as exc:
            if exc.name == "soundfetch":
                raise RuntimeError(
                    "Install the project's requirements to enable audio search/download."
                ) from exc
            raise
        return search_and_download_audio_assets(
            plan,
            self.path / AUDIO_SOUNDS_PATH,
            plan_ref=hashlib.sha256(plan_bytes).hexdigest(),
            max_results_per_query=max_results_per_query,
        )

    def generate_scene_assets(
        self,
        client: SceneAssetService | None = None,
        *,
        gemma_client: GemmaCompletionClient | None = None,
        scene_ids: list[str] | None = None,
    ) -> list[dict[str, str]]:
        settings = self.settings
        settings.validate()
        service = client or ServiceClient(settings)
        prompts = self.compile_prompts(gemma_client)
        if scene_ids is not None:
            if not scene_ids:
                raise ValueError("At least one scene ID must be selected.")
            if len(scene_ids) != len(set(scene_ids)):
                raise ValueError("Scene IDs must not contain duplicates.")
            available_scene_ids = {scene["scene_id"] for scene in prompts}
            unknown_scene_ids = set(scene_ids) - available_scene_ids
            if unknown_scene_ids:
                raise ValueError(
                    "Unknown scene ID(s): "
                    + ", ".join(sorted(unknown_scene_ids))
                )
            selected_scene_ids = set(scene_ids)
            prompts = [
                scene
                for scene in prompts
                if scene["scene_id"] in selected_scene_ids
            ]
        assets_root = self.path / "08_scene_assets"
        assets_root.mkdir(exist_ok=True)
        scene_assets: list[
            tuple[
                dict[str, Any],
                str,
                Path,
                Path,
                Path,
                Path,
                Path,
                Path,
            ]
        ] = []

        for scene in prompts:
            asset_id = f"C{scene['chapter_index']:02d}_{scene['scene_id']}"
            scene_dir = assets_root / asset_id
            source_path = scene_dir / "source.png"
            depth_path = scene_dir / "depth.png"
            image_job_path = scene_dir / "image_job.json"
            depth_job_path = scene_dir / "depth_job.json"
            video_path = scene_dir / "reveal.mp4"
            manifest_path = scene_dir / "scene_manifest.json"
            asset_manifest = _scene_asset_manifest(scene)
            if scene_dir.exists():
                if manifest_path.is_file():
                    if _read_json_object(manifest_path) != asset_manifest:
                        raise FileExistsError(
                            "Scene asset folder does not match the current "
                            f"prompt and timing: {scene_dir}"
                        )
                elif any(scene_dir.iterdir()):
                    raise FileExistsError(
                        "Scene asset folder has files but no matching manifest: "
                        f"{scene_dir}"
                    )
            _atomic_write_json(manifest_path, asset_manifest)
            scene_assets.append(
                (
                    scene,
                    asset_id,
                    scene_dir,
                    source_path,
                    depth_path,
                    video_path,
                    image_job_path,
                    depth_job_path,
                )
            )

        logger.info("Stage 1/3: generating and saving %d scene images.", len(prompts))
        image_generation_started = False
        for index, (
            scene,
            asset_id,
            _,
            source_path,
            depth_path,
            video_path,
            image_job_path,
            depth_job_path,
        ) in enumerate(scene_assets, start=1):
            if source_path.exists() and not source_path.is_file():
                raise FileExistsError(f"Scene image path is not a file: {source_path}")
            if source_path.is_file():
                image_generation_started = True
                try:
                    color_bgr = read_color_image(source_path.read_bytes())
                except ValueError as exc:
                    logger.warning(
                        "Saved image for %s is invalid (%s); generating it again.",
                        asset_id,
                        exc,
                    )
                else:
                    if color_bgr.shape == (settings.height, settings.width, 3):
                        _clear_asset_job_state(image_job_path)
                        logger.info(
                            "Image confirmed (already saved) %d/%d: %s",
                            index,
                            len(prompts),
                            source_path,
                        )
                        continue
                    logger.warning(
                        "Saved image for %s has unexpected dimensions; "
                        "generating it again.",
                        asset_id,
                    )
                source_path.unlink()

            for dependent_path in (depth_path, depth_job_path, video_path):
                if dependent_path.exists():
                    if not dependent_path.is_file():
                        raise FileExistsError(
                            f"Dependent scene asset path is not a file: "
                            f"{dependent_path}"
                        )
                    dependent_path.unlink()

            color_bgr = _retry_scene_asset_request(
                "Image generation",
                asset_id,
                lambda scene=scene, first_image=not image_generation_started: (
                    service.generate_image(
                        scene["final_image_prompt"],
                        job_state_path=image_job_path,
                        first_image=first_image,
                    )
                ),
                lambda image_bytes: fit_image(
                    read_color_image(image_bytes), settings.width, settings.height
                ),
            )
            image_generation_started = True
            source_ok, encoded_source = cv2.imencode(".png", color_bgr)
            if not source_ok:
                raise RuntimeError(
                    f"Could not encode the normalized source for {asset_id}."
                )
            _atomic_write_bytes(source_path, encoded_source.tobytes())
            try:
                saved_color = read_color_image(source_path.read_bytes())
            except ValueError as exc:
                raise RuntimeError(
                    f"Saved image for {asset_id} could not be verified."
                ) from exc
            if saved_color.shape != (settings.height, settings.width, 3):
                raise RuntimeError(
                    f"Saved image for {asset_id} has unexpected dimensions."
                )
            _clear_asset_job_state(image_job_path)
            logger.info(
                "Image confirmed and saved %d/%d: %s",
                index,
                len(prompts),
                source_path,
            )

        logger.info(
            "Stage 2/3: generating and saving %d scene depth maps.", len(prompts)
        )
        for index, (
            _,
            asset_id,
            _,
            source_path,
            depth_path,
            video_path,
            _,
            depth_job_path,
        ) in enumerate(scene_assets, start=1):
            if depth_path.exists() and not depth_path.is_file():
                raise FileExistsError(f"Scene depth path is not a file: {depth_path}")
            if depth_path.is_file():
                try:
                    depth_u8 = read_depth_map(
                        depth_path.read_bytes(), settings.width, settings.height
                    )
                except ValueError as exc:
                    logger.warning(
                        "Saved depth map for %s is invalid (%s); generating it again.",
                        asset_id,
                        exc,
                    )
                    depth_path.unlink()
                else:
                    depth_ok, encoded_depth = cv2.imencode(".png", depth_u8)
                    if not depth_ok:
                        raise RuntimeError(
                            f"Could not normalize the saved depth map for {asset_id}."
                        )
                    _atomic_write_bytes(depth_path, encoded_depth.tobytes())
                    _clear_asset_job_state(depth_job_path)
                    logger.info(
                        "Depth map confirmed (already saved) %d/%d: %s",
                        index,
                        len(prompts),
                        depth_path,
                    )
                    continue

            if video_path.exists():
                if not video_path.is_file():
                    raise FileExistsError(
                        f"Scene video path is not a file: {video_path}"
                    )
                video_path.unlink()

            depth_u8 = _retry_scene_asset_request(
                "Depth estimation",
                asset_id,
                lambda: service.estimate_depth(
                    source_path.read_bytes(),
                    f"{asset_id}.png",
                    job_state_path=depth_job_path,
                ),
                lambda depth_bytes: read_depth_map(
                    depth_bytes, settings.width, settings.height
                ),
            )
            depth_ok, encoded_depth = cv2.imencode(".png", depth_u8)
            if not depth_ok:
                raise RuntimeError(
                    f"Could not encode the normalized depth map for {asset_id}."
                )
            _atomic_write_bytes(depth_path, encoded_depth.tobytes())
            try:
                read_depth_map(
                    depth_path.read_bytes(), settings.width, settings.height
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"Saved depth map for {asset_id} could not be verified."
                ) from exc
            _clear_asset_job_state(depth_job_path)
            logger.info(
                "Depth map confirmed and saved %d/%d: %s",
                index,
                len(prompts),
                depth_path,
            )

        logger.info("Stage 3/3: rendering %d scene videos.", len(prompts))
        completed: list[dict[str, str]] = []
        for index, (
            scene,
            asset_id,
            scene_dir,
            source_path,
            depth_path,
            video_path,
            _,
            _,
        ) in enumerate(scene_assets, start=1):
            if video_path.exists() and not video_path.is_file():
                raise FileExistsError(f"Scene video path is not a file: {video_path}")
            if video_path.is_file() and video_path.stat().st_size > 0:
                logger.info(
                    "Scene video confirmed (already rendered) %d/%d: %s",
                    index,
                    len(prompts),
                    video_path,
                )
            else:
                if video_path.exists():
                    video_path.unlink()
                color_bgr = read_color_image(source_path.read_bytes())
                depth_u8 = read_depth_map(
                    depth_path.read_bytes(), settings.width, settings.height
                )
                (
                    drawing_frames,
                    bw_hold_frames,
                    color_wipe_frames,
                    final_hold_frames,
                ) = animation_phase_frame_counts(
                    scene["start_time_ms"],
                    scene["end_time_ms"],
                    settings.fps,
                )
                frames = animation_frames(
                    color_bgr,
                    depth_u8,
                    depth_threshold=settings.depth_threshold,
                    depth_invert=settings.depth_invert,
                    brush_radius=settings.brush_radius,
                    brush_stride=settings.brush_stride,
                    points_per_frame=settings.points_per_frame,
                    morphology_kernel=settings.morphology_kernel,
                    drawing_frames=drawing_frames,
                    drawing_region_count=settings.drawing_region_count,
                    bw_hold_frames=bw_hold_frames,
                    color_wipe_frames=color_wipe_frames,
                    final_hold_frames=final_hold_frames,
                )
                with tempfile.TemporaryDirectory(
                    prefix=".render-", dir=scene_dir
                ) as temporary:
                    temporary_video = Path(temporary) / "reveal.mp4"
                    encode_mp4(
                        frames,
                        temporary_video,
                        settings.width,
                        settings.height,
                        settings.fps,
                    )
                    if (
                        not temporary_video.is_file()
                        or temporary_video.stat().st_size == 0
                    ):
                        raise RuntimeError(
                            f"Renderer did not produce a valid video for {asset_id}."
                        )
                    os.replace(temporary_video, video_path)
                logger.info(
                    "Scene video rendered %d/%d: %s",
                    index,
                    len(prompts),
                    video_path,
                )

            completed.append(
                {
                    "scene_id": scene["scene_id"],
                    "chapter_index": str(scene["chapter_index"]),
                    "source_path": str(source_path.relative_to(self.path)),
                    "depth_path": str(depth_path.relative_to(self.path)),
                    "video_path": str(video_path.relative_to(self.path)),
                }
            )
        return completed

    def send_chat(self, client: GemmaClient, message: str) -> ChatReply:
        if not message.strip():
            raise ValueError("Chat message cannot be empty.")
        return self._send(
            client,
            message.strip(),
            include_history=True,
            progress_label="chat",
        )

    def start_tts(
        self,
        client: TTSClient,
        *,
        on_job_created: Callable[[str, float, int], None] | None = None,
    ) -> TTSJobSubmission:
        script_path = self.path / "04_full_script.txt"
        if not script_path.is_file():
            raise ValueError("Generate the complete narration before starting TTS.")
        job_path = self.path / "05_tts_job.json"
        if job_path.is_file():
            saved = _read_json_object(job_path)
            status = saved.get("status")
            if status in {"queued", "running", "completed"}:
                return _submission_from_saved(saved)
            if status == "failed":
                raise ValueError(
                    "The saved TTS job failed; inspect 05_tts_job.json before starting another."
                )

        def persist_created(job_id: str, wait_seconds: float, words: int) -> None:
            _atomic_write_json(
                job_path,
                {
                    "job_id": job_id,
                    "status": "queued",
                    "word_count": words,
                    "estimated_wait_seconds": wait_seconds,
                },
            )
            if on_job_created is not None:
                on_job_created(job_id, wait_seconds, words)

        submission = client.submit_file(
            script_path,
            on_job_created=persist_created,
            on_status=lambda status: self._update_tts_status(status),
        )
        _atomic_write_json(
            job_path,
            {
                "job_id": submission.job_id,
                "status": submission.status,
                "word_count": submission.word_count,
                "estimated_wait_seconds": submission.estimated_wait_seconds,
            },
        )
        return submission

    def collect_tts(self, client: TTSClient) -> TTSJobResult:
        job_path = self.path / "05_tts_job.json"
        if not job_path.is_file():
            raise ValueError("No TTS job has been submitted for this project.")
        saved = _read_json_object(job_path)
        job_id = saved.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("Saved TTS job is missing its job ID.")
        if self._tts_audio_ready():
            raise FileExistsError("This project already has downloaded TTS audio.")
        word_count = saved.get("word_count")
        if isinstance(word_count, bool) or not isinstance(word_count, int):
            word_count = count_words(self._load_narration())
        wait_seconds = saved.get("estimated_wait_seconds", 0.0)
        if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, (int, float)):
            wait_seconds = 0.0
        result = client.resume_job(
            job_id,
            word_count=word_count,
            estimated_wait_seconds=float(wait_seconds),
            on_status=self._update_tts_status,
        )
        output_dir = self.path / "05_tts"
        wav_path = output_dir / f"voiceover_{result.job_id}.wav"
        srt_path = output_dir / f"voiceover_{result.job_id}.srt"
        _atomic_write_bytes(wav_path, result.wav_bytes)
        _atomic_write_text(srt_path, result.srt_text)
        _atomic_write_json(
            job_path,
            {
                "job_id": result.job_id,
                "status": "completed",
                "word_count": result.word_count,
                "estimated_wait_seconds": result.estimated_wait_seconds,
                "chunks": result.chunks,
                "wav_path": str(wav_path.relative_to(self.path)),
                "srt_path": str(srt_path.relative_to(self.path)),
            },
        )
        return result

    def run_workflow(
        self,
        client: GemmaClient,
        *,
        tts_client: TTSClient | None = None,
    ) -> list[dict[str, Any]] | None:
        if not (self.path / "01_story.md").is_file():
            self.generate_story(client)
        if not (self.path / "02_bible.json").is_file():
            self.generate_bible(client)
        if not (self.path / "03_chapters.json").is_file():
            self.plan_chapters(client)
        if not (self.path / "04_full_script.txt").is_file():
            self.generate_narration(client)
        if not (self.path / "04_chapter_split.json").is_file():
            self.split_narration(client, tts_client=tts_client)
        self.generate_all_scene_chapters(client)
        if not self._tts_audio_ready():
            return None
        return self.compile_prompts(client)

    def status(self) -> dict[str, Any]:
        story_ready = (self.path / "01_story.md").is_file()
        bible_ready = (self.path / "02_bible.json").is_file()
        chapters_ready = (self.path / "03_chapters.json").is_file()
        narration_ready = (self.path / "04_full_script.txt").is_file()
        split_ready = (self.path / "04_chapter_split.json").is_file()
        plan_count = 0
        scene_count = 0
        plan: dict[str, Any] | None = None
        bible: dict[str, Any] | None = None
        scene_manifest: list[dict[str, Any]] = []
        if chapters_ready:
            plan = self._load_chapter_plan()
            plan_count = len(plan["chapters"])
        if chapters_ready and bible_ready and split_ready:
            bible = self._load_bible()
            scene_manifest = self._build_scene_manifest(
                self._load_scene_chapters(
                    plan,
                    bible,
                    self._load_narration_chapters(plan),
                )
            )
            scene_count = len(scene_manifest)
        scene_chapters = len(list((self.path / "06_scenes").glob("C[0-9][0-9].json")))
        assets_root = self.path / "08_scene_assets"
        final_video_path = self.path / FINAL_VIDEO_FILENAME
        final_video_ready = (
            final_video_path.is_file() and final_video_path.stat().st_size > 0
        )
        job_path = self.path / "05_tts_job.json"
        tts_job = _read_json_object(job_path) if job_path.is_file() else {}
        tts_ready = self._tts_audio_ready()
        timed_manifest: list[dict[str, Any]] | None = None
        if tts_ready and scene_manifest and scene_chapters == plan_count:
            timed_manifest = self._time_scene_manifest(scene_manifest)
            scene_count = len(timed_manifest)
        visualized_manifest = (
            self._resolve_scene_visuals(
                timed_manifest,
                bible=bible,
                plan=plan,
                client=None,
            )
            if bible is not None and plan is not None and timed_manifest is not None
            else None
        )
        expected_prompts = (
            compile_image_prompts(bible, visualized_manifest)
            if bible is not None and visualized_manifest is not None
            else []
        )
        prompts_ready = self._timed_prompts_ready(expected_prompts)
        expected_asset_ids = {
            f"C{scene['chapter_index']:02d}_{scene['scene_id']}": (
                _scene_asset_manifest(scene)
            )
            for scene in expected_prompts
        }
        assets_complete = 0
        if assets_root.is_dir():
            for asset_id, expected_asset in expected_asset_ids.items():
                scene_dir = assets_root / asset_id
                manifest_path = scene_dir / "scene_manifest.json"
                if (
                    all(
                        (scene_dir / name).is_file()
                        for name in (
                            "source.png",
                            "depth.png",
                            "reveal.mp4",
                            "scene_manifest.json",
                        )
                    )
                    and _read_json_object(manifest_path) == expected_asset
                ):
                    assets_complete += 1
        if not story_ready:
            next_stage = "generate-story"
        elif not bible_ready:
            next_stage = "generate-bible"
        elif not chapters_ready:
            next_stage = "plan-chapters"
        elif not narration_ready:
            next_stage = "generate-narration"
        elif not split_ready:
            next_stage = "split-narration"
        elif scene_chapters < plan_count:
            next_stage = "generate-scenes"
        elif not tts_ready:
            next_stage = "collect-tts" if tts_job.get("job_id") else "start-tts"
        elif not prompts_ready:
            next_stage = "compile-prompts"
        elif assets_complete < scene_count:
            next_stage = "generate-scene-assets"
        elif not final_video_ready:
            next_stage = "assemble-video"
        else:
            next_stage = "complete"
        project_status = {
            "project_id": self.metadata["project_id"],
            "title": self.title,
            "mode": normalize_mode(self.metadata.get("mode", "documentary")),
            "target_minutes": self.target_minutes,
            "research_ready": bool(
                (self.path / "00_research.txt").read_text(encoding="utf-8").strip()
            ),
            "story_ready": story_ready,
            "bible_ready": bible_ready,
            "chapter_plan_ready": chapters_ready,
            "narration_ready": narration_ready,
            "narration_split_ready": split_ready,
            "chapters_total": plan_count,
            "scene_chapters_complete": scene_chapters,
            "scenes_total": scene_count,
            "scene_timing_ready": timed_manifest is not None,
            "scene_visuals_ready": visualized_manifest is not None,
            "tts_job_status": tts_job.get("status"),
            "tts_audio_ready": tts_ready,
            "image_prompts_ready": prompts_ready,
            "scene_assets_complete": assets_complete,
            "scene_assets_total": scene_count,
            "final_video_ready": final_video_ready,
            "messages_saved": len(self.messages),
            "next_stage": next_stage,
        }
        from explainer_video.audio_workflow import get_audio_status

        project_status.update(
            get_audio_status(self, project_status=project_status)
        )
        return project_status

    def _generate_text(
        self,
        client: GemmaClient,
        initial_prompt: str,
        *,
        stage: str,
        target_words: int,
    ) -> str:
        last_error: GemmaValidationError | None = None
        output_retry_used = False
        validation_retries = 0
        attempts_made = 0
        retry_prompt = initial_prompt
        for attempt in range(MAX_TOTAL_ATTEMPTS):
            attempts_made = attempt + 1
            text: str | None = None
            reply = self._send(
                client,
                retry_prompt,
                temperature=STAGES[stage]["temperature"],
                progress_label=(
                    f"{stage} attempt {attempts_made}/{MAX_TOTAL_ATTEMPTS}"
                ),
            )
            try:
                text = self._complete_truncated_text(
                    reply,
                    deliverable="story" if stage == "story" else "narration script",
                )
                if stage == "story":
                    return validate_story_text(text, target_words)
                return validate_narration_text(text, target_words)
            except GemmaValidationError as exc:
                last_error = exc
                if stage == "narration" and text is not None:
                    actual_words = count_words(text)
                    minimum, maximum = word_range(target_words, 0.10)
                    if not minimum <= actual_words <= maximum:
                        retry_prompt = _voiceover_length_retry_prompt(
                            initial_prompt,
                            actual_words=actual_words,
                            target_words=target_words,
                        )
                retry, output_retry_used, validation_retries = _retry_after_failure(
                    reply,
                    output_retry_used=output_retry_used,
                    validation_retries=validation_retries,
                )
                if retry:
                    logger.info(
                        "Gemma %s response failed validation: %s. Retrying (%d/%d).",
                        stage,
                        exc,
                        attempts_made,
                        MAX_TOTAL_ATTEMPTS,
                    )
                else:
                    break
        if last_error is None:
            raise GemmaValidationError(f"{stage} generation failed without a response.")
        raise GemmaValidationError(
            f"{stage.title()} did not pass validation after {attempts_made} attempts: "
            f"{last_error}"
        ) from last_error

    def _complete_truncated_text(
        self,
        first_reply: ChatReply,
        *,
        deliverable: str,
    ) -> str:
        _raise_for_incomplete_reply(first_reply, deliverable.title())
        return first_reply.content

    def _request_json(
        self,
        client: GemmaCompletionClient,
        initial_prompt: str,
        *,
        stage: str,
        schema_name: str,
        schema: dict[str, Any],
        validator: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        last_error: GemmaValidationError | None = None
        output_retry_used = False
        validation_retries = 0
        attempts_made = 0
        for attempt in range(MAX_TOTAL_ATTEMPTS):
            attempts_made = attempt + 1
            reply = self._send(
                client,
                initial_prompt,
                schema_name=schema_name,
                schema=schema,
                temperature=STAGES[stage]["temperature"],
                progress_label=(
                    f"{stage} JSON attempt {attempts_made}/{MAX_TOTAL_ATTEMPTS}"
                ),
            )
            try:
                _raise_for_incomplete_reply(reply, "Gemma JSON response")
                payload = parse_json_response(reply.content)
                return validator(payload)
            except GemmaValidationError as exc:
                last_error = exc
                retry, output_retry_used, validation_retries = _retry_after_failure(
                    reply,
                    output_retry_used=output_retry_used,
                    validation_retries=validation_retries,
                )
                if retry:
                    logger.info(
                        "Gemma %s JSON failed validation: %s. Retrying (%d/%d).",
                        stage,
                        exc,
                        attempts_made,
                        MAX_TOTAL_ATTEMPTS,
                    )
                    continue
                break
        if last_error is None:
            raise GemmaValidationError(f"{stage} JSON response could not be validated.")
        raise GemmaValidationError(
            f"{stage.title()} JSON failed validation after {attempts_made} attempts: "
            f"{last_error}"
        ) from last_error

    def _send(
        self,
        client: GemmaCompletionClient,
        user_content: str,
        *,
        include_history: bool = False,
        schema_name: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        progress_label: str = "request",
    ) -> ChatReply:
        user_message = {"role": "user", "content": user_content}
        request_messages = (
            [message for message in self.messages if message["role"] != "system"]
            + [user_message]
            if include_history
            else [user_message]
        )
        logger.info(
            "Gemma %s: sending API request; waiting for response (%d messages).",
            progress_label,
            len(request_messages),
        )
        started = time.monotonic()
        finished = threading.Event()

        def report_wait() -> None:
            while not finished.wait(REQUEST_PROGRESS_INTERVAL_SECONDS):
                logger.info(
                    "Gemma %s: still waiting for the API response (%.0f seconds).",
                    progress_label,
                    time.monotonic() - started,
                )

        heartbeat = threading.Thread(target=report_wait, daemon=True)
        heartbeat.start()
        try:
            reply = client.complete(
                request_messages,
                schema_name=schema_name,
                schema=schema,
                temperature=temperature,
                extra_body=GEMMA_EXTRA_BODY,
            )
        except GemmaAPIError:
            logger.error(
                "Gemma %s: request failed after %.1f seconds.",
                progress_label,
                time.monotonic() - started,
            )
            raise
        finally:
            finished.set()
            heartbeat.join()
        logger.info(
            "Gemma %s: response received after %.1f seconds "
            "(finish_reason=%s, %d characters).",
            progress_label,
            time.monotonic() - started,
            reply.finish_reason or "unknown",
            len(reply.content),
        )
        if reply.finish_reason not in OUTPUT_FAILURE_FINISH_REASONS:
            self.messages.extend(
                [user_message, {"role": "assistant", "content": reply.content}]
            )
            self._save_messages()
        return reply

    def _save_scene_chapter(
        self,
        chapter_index: int,
        payload: dict[str, Any],
        completed: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        path = self.path / "06_scenes" / f"C{chapter_index:02d}.json"
        _atomic_write_json(path, payload)
        completed[chapter_index] = payload
        manifest = self._build_scene_manifest(completed)
        _atomic_write_json(self.path / "06_scenes_manifest.json", manifest)
        return payload

    def _load_story(self) -> str:
        path = self.path / "01_story.md"
        if not path.is_file():
            raise ValueError("Generate the story before continuing.")
        return validate_story_text(
            path.read_text(encoding="utf-8"),
            int(self.targets["STORY_TARGET_WORDS"]),
        )

    def _load_bible(self) -> dict[str, Any]:
        path = self.path / "02_bible.json"
        if not path.is_file():
            raise ValueError("Generate the Story Bible before continuing.")
        return validate_bible(_read_json_object(path))

    def _load_chapter_plan(self) -> dict[str, Any]:
        path = self.path / "03_chapters.json"
        if not path.is_file():
            raise ValueError("Generate the chapter plan before continuing.")
        payload = _read_json_object(path)
        validated, _ = validate_chapter_plan(
            payload,
            story=self._load_story(),
            minimum_chapters=int(self.targets["MIN_CHAPTERS"]),
            maximum_chapters=int(self.targets["MAX_CHAPTERS"]),
        )
        return validated

    def _load_chapter_stories(
        self, plan: dict[str, Any]
    ) -> list[dict[str, str]]:
        path = self.path / "01_story.md"
        story = validate_story_text(
            path.read_text(encoding="utf-8"),
            int(self.targets["STORY_TARGET_WORDS"]),
        )
        _, computed = validate_chapter_plan(
            plan,
            story=story,
            minimum_chapters=int(self.targets["MIN_CHAPTERS"]),
            maximum_chapters=int(self.targets["MAX_CHAPTERS"]),
        )
        for index, chapter in enumerate(computed, start=1):
            chapter_path = self.path / "03_chapter_stories" / f"C{index:02d}.txt"
            if not chapter_path.is_file():
                raise FileNotFoundError(f"Chapter story slice is missing: {chapter_path}")
            saved = chapter_path.read_text(encoding="utf-8")
            if saved != chapter["story"]:
                raise ValueError(
                    f"Saved story slice C{index:02d} does not match the accepted plan."
                )
        return computed

    def _load_narration(self) -> str:
        path = self.path / "04_full_script.txt"
        if not path.is_file():
            raise ValueError("Generate the full narration before continuing.")
        return validate_narration_text(
            path.read_text(encoding="utf-8"),
            int(self.targets["NARRATION_TARGET_WORDS"]),
        )

    def _load_narration_chapters(
        self, plan: dict[str, Any]
    ) -> list[str]:
        script = self._load_narration()
        split_path = self.path / "04_chapter_split.json"
        if not split_path.is_file():
            raise ValueError("Split the accepted narration into chapters first.")
        split, computed = validate_chapter_split(
            _read_json_object(split_path),
            script=script,
            chapter_count=len(plan["chapters"]),
        )
        del split
        for index, text in enumerate(computed, start=1):
            chapter_path = self.path / "05_narration" / f"C{index:02d}.txt"
            if not chapter_path.is_file():
                raise FileNotFoundError(f"Narration slice is missing: {chapter_path}")
            if chapter_path.read_text(encoding="utf-8") != text:
                raise ValueError(
                    f"Saved narration slice C{index:02d} does not match the split."
                )
        return computed

    def _load_scene_chapters(
        self,
        plan: dict[str, Any],
        bible: dict[str, Any],
        narration_chapters: list[str],
        *,
        require_all: bool = False,
    ) -> dict[int, dict[str, Any]]:
        completed = {}
        for index in range(1, len(plan["chapters"]) + 1):
            path = self.path / "06_scenes" / f"C{index:02d}.json"
            if not path.is_file():
                continue
            payload = _read_json_object(path)
            validated = validate_scenes(
                payload,
                narration=narration_chapters[index - 1],
                bible=bible,
                chapter_num=index,
            )
            completed[index] = validated
        if sorted(completed) != list(range(1, len(completed) + 1)):
            raise ValueError(
                "Saved scene chapters are not sequential; restore or review the gap."
            )
        if require_all and len(completed) != len(plan["chapters"]):
            raise ValueError("Generate every chapter's scenes before compiling prompts.")
        return completed

    def _build_scene_manifest(
        self, chapters: dict[int, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        manifest = []
        for chapter_index in sorted(chapters):
            for scene in chapters[chapter_index]["scenes"]:
                manifest.append(
                    {
                        "scene_id": f"S{len(manifest) + 1:03d}",
                        "chapter_index": chapter_index,
                        **scene,
                    }
                )
        return manifest

    def _update_tts_status(self, status: dict[str, object]) -> None:
        path = self.path / "05_tts_job.json"
        current = _read_json_object(path) if path.is_file() else {}
        job_id = status.get("job_id")
        if isinstance(job_id, str):
            current["job_id"] = job_id
        current["status"] = status.get("status", "unknown")
        if isinstance(status.get("error"), str):
            current["error"] = status["error"]
        _atomic_write_json(path, current)

    def _tts_audio_ready(self) -> bool:
        job_path = self.path / "05_tts_job.json"
        if not job_path.is_file():
            return False
        job = _read_json_object(job_path)
        if job.get("status") != "completed":
            return False
        wav_relative, srt_relative = job.get("wav_path"), job.get("srt_path")
        if not isinstance(wav_relative, str) or not isinstance(srt_relative, str):
            return False
        wav_path, srt_path = Path(wav_relative), Path(srt_relative)
        if (
            wav_path.is_absolute()
            or srt_path.is_absolute()
            or ".." in wav_path.parts
            or ".." in srt_path.parts
        ):
            raise ValueError("Saved TTS artifact paths must stay inside the project.")
        return (self.path / wav_path).is_file() and (self.path / srt_path).is_file()

    def _time_scene_manifest(
        self, scenes: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not self._tts_audio_ready():
            raise ValueError(
                "Collect the completed TTS WAV and word-level SRT before "
                "compiling scene timings."
            )
        job = _read_json_object(self.path / "05_tts_job.json")
        srt_path = self._tts_artifact_path(job, "srt_path")
        wav_path = self._tts_artifact_path(job, "wav_path")
        srt_text = (self.path / srt_path).read_text(encoding="utf-8-sig")
        return align_and_merge_scenes(
            self._load_narration(),
            srt_text,
            scenes,
            audio_duration_ms=wav_duration_ms(str(self.path / wav_path)),
        )

    def _resolve_scene_visuals(
        self,
        scenes: list[dict[str, Any]],
        *,
        bible: dict[str, Any],
        plan: dict[str, Any],
        client: GemmaCompletionClient | None,
    ) -> list[dict[str, Any]] | None:
        if not scenes:
            return []

        story_chapters = self._load_chapter_stories(plan)
        chapter_titles = [chapter["title"] for chapter in plan["chapters"]]
        scene_groups: dict[int, list[dict[str, Any]]] = {}
        for scene in scenes:
            scene_groups.setdefault(scene["chapter_index"], []).append(scene)

        cache_path = self.path / "06_visuals.json"
        cache = _load_scene_visual_cache(cache_path)
        cached_groups = cache["groups"]
        visual_by_id: dict[str, str] = {}
        previous_scene: dict[str, Any] | None = None

        for chapter_index, group_scenes in scene_groups.items():
            source_chapters = list(
                dict.fromkeys(
                    source_index
                    for scene in group_scenes
                    for source_index in scene.get(
                        "source_chapter_indices", [chapter_index]
                    )
                )
            )
            chapter_story = "\n\n".join(
                f"CHAPTER {source_index}: {chapter_titles[source_index - 1]}\n"
                f"{story_chapters[source_index - 1]['story']}"
                for source_index in source_chapters
            )
            chapter_title = " / ".join(
                chapter_titles[source_index - 1]
                for source_index in source_chapters
            )
            values = {
                **mode_vars(self.metadata.get("mode", "documentary")),
                "CHAPTER_INDEX": chapter_index,
                "CHAPTER_COUNT": len(plan["chapters"]),
                "CHAPTER_TITLE": chapter_title,
                "BIBLE_JSON": json.dumps(bible, ensure_ascii=False, indent=2),
                "PREVIOUS_IMAGE": format_previous_image(previous_scene),
                "CHAPTER_STORY": chapter_story,
                "SCENE_LIST": format_scene_list(group_scenes),
                "SCENE_COUNT": len(group_scenes),
                "SHOT_TYPES": ", ".join(SHOT_TYPES),
                "ASPECT_RATIO": DEFAULT_ASPECT_RATIO,
            }
            prompt = _stage_user_prompt("visuals", values)
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            scene_ids = [scene["scene_id"] for scene in group_scenes]
            cache_key = str(chapter_index)
            cached_group = cached_groups.get(cache_key)
            visuals: dict[str, Any] | None = None
            if cached_group is not None:
                if not isinstance(cached_group, dict) or set(cached_group) != {
                    "prompt_sha256",
                    "visuals",
                }:
                    raise ValueError(
                        f"Saved visual cache for chapter {chapter_index} is malformed."
                    )
                if cached_group["prompt_sha256"] == prompt_hash:
                    visuals = validate_visuals(
                        {"visuals": cached_group["visuals"]},
                        expected_scene_ids=scene_ids,
                    )

            if visuals is None:
                if client is None:
                    return None
                visuals = self._request_json(
                    client,
                    prompt,
                    stage="visuals",
                    schema_name="gemma_scene_visuals",
                    schema=VISUALS_SCHEMA,
                    validator=lambda payload: validate_visuals(
                        payload,
                        expected_scene_ids=scene_ids,
                    ),
                )
                cached_groups[cache_key] = {
                    "prompt_sha256": prompt_hash,
                    "visuals": visuals["visuals"],
                }
                _atomic_write_json(
                    cache_path,
                    {"schema_version": 1, "groups": cached_groups},
                )

            for visual in visuals["visuals"]:
                visual_by_id[visual["id"]] = visual["visual_description"]
            previous_scene = {
                **group_scenes[-1],
                "visual_description": visual_by_id[group_scenes[-1]["scene_id"]],
            }

        return [
            {**scene, "visual_description": visual_by_id[scene["scene_id"]]}
            for scene in scenes
        ]

    def _tts_artifact_path(self, job: dict[str, Any], key: str) -> Path:
        relative = job.get(key)
        if not isinstance(relative, str):
            raise ValueError(f"Completed TTS job is missing its {key}.")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"Saved TTS {key} must stay inside the project."
            )
        return path

    def _timed_prompts_ready(
        self, expected_prompts: list[dict[str, Any]]
    ) -> bool:
        path = self.path / "07_image_prompts.json"
        if not expected_prompts or not path.is_file():
            return False
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, list) or len(saved) != len(expected_prompts):
            return False
        return saved == expected_prompts

    def _validate_saved_artifacts(self) -> None:
        story_path = self.path / "01_story.md"
        bible_path = self.path / "02_bible.json"
        plan_path = self.path / "03_chapters.json"
        narration_path = self.path / "04_full_script.txt"
        split_path = self.path / "04_chapter_split.json"
        if bible_path.is_file() and not story_path.is_file():
            raise ValueError("Bible exists but the story is missing.")
        if plan_path.is_file() and not bible_path.is_file():
            raise ValueError("Chapter plan exists but the Bible is missing.")
        if narration_path.is_file() and not plan_path.is_file():
            raise ValueError("Narration exists but the chapter plan is missing.")
        if split_path.is_file() and not narration_path.is_file():
            raise ValueError("Narration split exists but the full script is missing.")
        if story_path.is_file():
            self._load_story()
        if bible_path.is_file():
            self._load_bible()
        if plan_path.is_file():
            plan = self._load_chapter_plan()
            self._load_chapter_stories(plan)
        if narration_path.is_file():
            self._load_narration()
        if split_path.is_file():
            plan = self._load_chapter_plan()
            self._load_narration_chapters(plan)
        if plan_path.is_file() and bible_path.is_file() and split_path.is_file():
            plan = self._load_chapter_plan()
            self._load_scene_chapters(
                plan,
                self._load_bible(),
                self._load_narration_chapters(plan),
            )

    def _save_messages(self) -> None:
        _atomic_write_json(self.path / "messages.json", self.messages)


def _stage_user_prompt(stage: str, values: dict[str, Any]) -> str:
    messages = build_messages(stage, **values)
    return (
        "<stage_instructions>\n"
        + messages[0]["content"]
        + "\n</stage_instructions>\n\n"
        + messages[1]["content"]
    )


def _brief_from_metadata(
    metadata: dict[str, Any], targets: dict[str, Any]
) -> dict[str, Any]:
    story_target = int(targets["STORY_TARGET_WORDS"])
    narration_target = int(targets["NARRATION_TARGET_WORDS"])
    brief = {
        "title": metadata["title"],
        "target_minutes": metadata["target_minutes"],
        "words_per_minute": metadata["words_per_minute"],
        "narration_target_words": narration_target,
        "narration_word_range": list(word_range(narration_target, 0.10)),
        "story_target_words": story_target,
        "story_word_range": list(word_range(story_target, 0.15)),
        "chapter_count_range": [
            targets["MIN_CHAPTERS"],
            targets["MAX_CHAPTERS"],
        ],
    }
    if "mode" in metadata:
        brief["mode"] = normalize_mode(metadata["mode"])
    if "style_hint" in metadata:
        brief["style_hint"] = metadata["style_hint"]
    return brief


def _submission_from_saved(saved: dict[str, Any]) -> TTSJobSubmission:
    job_id = saved.get("job_id")
    status = saved.get("status")
    words = saved.get("word_count")
    wait = saved.get("estimated_wait_seconds")
    if (
        not isinstance(job_id, str)
        or not isinstance(status, str)
        or isinstance(words, bool)
        or not isinstance(words, int)
        or isinstance(wait, bool)
        or not isinstance(wait, (int, float))
    ):
        raise ValueError("Saved TTS job metadata is invalid.")
    return TTSJobSubmission(job_id, status, words, float(wait))


def _read_messages(path: Path) -> list[dict[str, str]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"Could not read conversation history: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid conversation JSON in {path}.") from exc
    if not isinstance(value, list):
        raise ValueError(f"Conversation history in {path} must be a list.")
    messages = []
    for index, item in enumerate(value):
        if (
            not isinstance(item, dict)
            or item.get("role") not in {"system", "user", "assistant"}
            or not isinstance(item.get("content"), str)
        ):
            raise ValueError(f"Invalid message at index {index} in {path}.")
        messages.append({"role": item["role"], "content": item["content"]})
    return messages


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"Could not read project file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in project file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Project file must contain a JSON object: {path}")
    return value


def _load_scene_visual_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "groups": {}}
    cache = _read_json_object(path)
    if (
        set(cache) != {"schema_version", "groups"}
        or cache.get("schema_version") != 1
        or not isinstance(cache.get("groups"), dict)
    ):
        raise ValueError(f"Invalid scene visual cache format: {path}")
    return cache


def _scene_asset_manifest(scene: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "scene_id",
        "chapter_index",
        "source_scene_ids",
        "source_chapter_indices",
        "text",
        "final_image_prompt",
        "start_time_ms",
        "end_time_ms",
        "duration_ms",
    )
    return {field: scene.get(field) for field in fields}


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_text(value, encoding="utf-8")
        temporary_path.replace(path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_bytes(value)
        temporary_path.replace(path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise
