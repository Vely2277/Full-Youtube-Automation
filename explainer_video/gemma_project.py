from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2

from explainer_video.api import ServiceClient
from explainer_video.config import Settings
from explainer_video.gemma import (
    STORY_SYSTEM_PROMPT,
    ChatReply,
    GemmaClient,
    GemmaValidationError,
    parse_json_response,
)
from explainer_video.gemma_prompts import (
    GEMMA_EXTRA_BODY,
    MODES,
    STAGES,
    build_messages,
    build_retry,
    format_chapter_stories,
    format_chapters_list,
    format_names,
    format_previous_scene,
    format_ids,
    mode_vars,
    size_vars,
)
from explainer_video.gemma_workflow import (
    BIBLE_SCHEMA,
    CHAPTER_SPLIT_SCHEMA,
    SCENES_SHAPE,
    compile_image_prompts,
    count_words,
    dynamic_chapter_schema,
    restore_scene_cut_points,
    validate_bible,
    validate_chapter_plan,
    validate_chapter_split,
    validate_narration_text,
    validate_scenes,
    validate_story_text,
    word_range,
)
from explainer_video.renderer import (
    animation_frames,
    fit_image,
    read_color_image,
    read_depth_map,
)
from explainer_video.tts import TTSClient, TTSJobResult, TTSJobSubmission
from explainer_video.video import encode_mp4


PROJECT_SCHEMA_VERSION = 3
MAX_RETRIES = 3
PROJECT_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}\Z")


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
        mode: str = "documentary",
        style_hint: str = "none",
    ) -> GemmaProject:
        path = project_path(settings.gemma_projects_dir, project_id)
        if path.exists():
            raise FileExistsError(f"Gemma project already exists: {project_id}")
        if not title.strip():
            raise ValueError("Project title cannot be empty.")
        if mode not in MODES:
            raise ValueError("Mode must be documentary, story, fiction, or what_if.")
        if not math.isfinite(float(target_minutes)) or target_minutes <= 0:
            raise ValueError("Target runtime must be a positive finite number.")
        targets = size_vars(float(target_minutes), settings.gemma_words_per_minute)
        metadata = {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project_id": project_id,
            "title": title.strip(),
            "mode": mode,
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
            _atomic_write_json(
                path / "messages.json",
                [{"role": "system", "content": STORY_SYSTEM_PROMPT}],
            )
        except OSError:
            raise
        return cls(
            path=path,
            metadata=metadata,
            messages=[{"role": "system", "content": STORY_SYSTEM_PROMPT}],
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
        if metadata.get("mode") not in MODES:
            raise ValueError("Project metadata contains an unsupported mode.")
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
        if not research:
            raise ValueError(
                "Add your validated research to 00_research.txt before generating the story."
            )
        values = {
            **mode_vars(self.metadata["mode"]),
            **self.targets,
            "TITLE": self.title,
            "RESEARCH": research,
        }
        prompt = _stage_user_prompt("story", values)
        story = self._generate_text(
            client,
            prompt,
            stage="story",
            target_words=int(self.targets["STORY_TARGET_WORDS"]),
            tolerance=0.15,
        )
        _atomic_write_text(story_path, story + "\n")
        return story

    def generate_bible(self, client: GemmaClient) -> dict[str, Any]:
        story = self._load_story()
        values = {
            "TITLE": self.title,
            "STYLE_HINT": self.metadata["style_hint"],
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
            **mode_vars(self.metadata["mode"]),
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
            tolerance=0.10,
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
            **mode_vars(self.metadata["mode"]),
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
        last_payload: dict[str, Any] | None = None
        last_error: GemmaValidationError | None = None
        request_prompt = prompt
        for attempt in range(MAX_RETRIES + 1):
            reply = self._send(
                client,
                request_prompt,
                temperature=STAGES["scenes"]["temperature"],
            )
            try:
                if reply.finish_reason == "length":
                    raise GemmaValidationError(
                        f"Chapter {next_index} scene JSON was truncated."
                    )
                payload = parse_json_response(reply.content)
                last_payload = payload
                validate_scenes(
                    payload,
                    narration=narration_chapters[next_index - 1],
                    bible=bible,
                    chapter_num=next_index,
                )
                return self._save_scene_chapter(next_index, payload, completed)
            except GemmaValidationError as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    request_prompt = self._scene_repair_prompt(
                        exc, next_index, attempt
                    )

        if (
            last_payload is not None
            and last_error is not None
            and "exactly cover its narration" in str(last_error)
        ):
            repaired = restore_scene_cut_points(
                last_payload, narration_chapters[next_index - 1]
            )
            validate_scenes(
                repaired,
                narration=narration_chapters[next_index - 1],
                bible=bible,
                chapter_num=next_index,
            )
            return self._save_scene_chapter(next_index, repaired, completed)
        if last_error is None:
            raise GemmaValidationError("Gemma scenes could not be validated.")
        raise GemmaValidationError(
            f"Chapter {next_index} scene generation failed after "
            f"{MAX_RETRIES} retries: {last_error}"
        ) from last_error

    def generate_all_scene_chapters(self, client: GemmaClient) -> list[dict[str, Any]]:
        generated = []
        while True:
            chapter = self.generate_scene_chapter(client)
            if chapter is None:
                return generated
            generated.append(chapter)

    def compile_prompts(self) -> list[dict[str, Any]]:
        bible = self._load_bible()
        plan = self._load_chapter_plan()
        narration_chapters = self._load_narration_chapters(plan)
        scene_chapters = self._load_scene_chapters(
            plan, bible, narration_chapters, require_all=True
        )
        manifest = self._build_scene_manifest(scene_chapters)
        compiled = compile_image_prompts(bible, manifest)
        _atomic_write_json(self.path / "07_image_prompts.json", compiled)
        return compiled

    def generate_scene_assets(
        self, client: ServiceClient | None = None
    ) -> list[dict[str, str]]:
        settings = self.settings
        settings.validate()
        service = client or ServiceClient(settings)
        prompts = self.compile_prompts()
        assets_root = self.path / "08_scene_assets"
        assets_root.mkdir(exist_ok=True)
        completed: list[dict[str, str]] = []

        for scene in prompts:
            asset_id = f"C{scene['chapter_index']:02d}_{scene['scene_id']}"
            scene_dir = assets_root / asset_id
            source_path = scene_dir / "source.png"
            depth_path = scene_dir / "depth.png"
            video_path = scene_dir / "reveal.mp4"
            if scene_dir.exists():
                if all(path.is_file() for path in (source_path, depth_path, video_path)):
                    completed.append(
                        {
                            "scene_id": scene["scene_id"],
                            "chapter_index": str(scene["chapter_index"]),
                            "source_path": str(source_path.relative_to(self.path)),
                            "depth_path": str(depth_path.relative_to(self.path)),
                            "video_path": str(video_path.relative_to(self.path)),
                        }
                    )
                    continue
                raise FileExistsError(
                    f"Scene asset folder is incomplete and will not be overwritten: "
                    f"{scene_dir}"
                )

            with tempfile.TemporaryDirectory(
                prefix=f".{asset_id}-", dir=assets_root
            ) as temporary:
                temporary_dir = Path(temporary)
                source_bytes = service.generate_image(scene["final_image_prompt"])
                color_bgr = fit_image(
                    read_color_image(source_bytes), settings.width, settings.height
                )
                source_ok, encoded_source = cv2.imencode(".png", color_bgr)
                if not source_ok:
                    raise RuntimeError(
                        f"Could not encode the normalized source for {asset_id}."
                    )
                source_png = encoded_source.tobytes()
                (temporary_dir / "source.png").write_bytes(source_png)

                depth_bytes = service.estimate_depth(
                    source_png, f"{asset_id}.png"
                )
                depth_u8 = read_depth_map(
                    depth_bytes, settings.width, settings.height
                )
                depth_ok, encoded_depth = cv2.imencode(".png", depth_u8)
                if not depth_ok:
                    raise RuntimeError(
                        f"Could not encode the normalized depth map for {asset_id}."
                    )
                (temporary_dir / "depth.png").write_bytes(encoded_depth.tobytes())

                frames = animation_frames(
                    color_bgr,
                    depth_u8,
                    depth_threshold=settings.depth_threshold,
                    depth_invert=settings.depth_invert,
                    brush_radius=settings.brush_radius,
                    brush_stride=settings.brush_stride,
                    points_per_frame=settings.points_per_frame,
                    morphology_kernel=settings.morphology_kernel,
                    drawing_frames=max(
                        2, round(settings.drawing_duration_seconds * settings.fps)
                    ),
                    drawing_region_count=settings.drawing_region_count,
                    bw_hold_frames=settings.bw_hold_frames,
                    color_wipe_frames=settings.color_wipe_frames,
                    final_hold_frames=settings.final_hold_frames,
                )
                encode_mp4(
                    frames,
                    temporary_dir / "reveal.mp4",
                    settings.width,
                    settings.height,
                    settings.fps,
                )
                os.replace(temporary_dir, scene_dir)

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
        return self._send(client, message.strip())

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
    ) -> list[dict[str, Any]]:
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
        return self.compile_prompts()

    def status(self) -> dict[str, Any]:
        story_ready = (self.path / "01_story.md").is_file()
        bible_ready = (self.path / "02_bible.json").is_file()
        chapters_ready = (self.path / "03_chapters.json").is_file()
        narration_ready = (self.path / "04_full_script.txt").is_file()
        split_ready = (self.path / "04_chapter_split.json").is_file()
        plan_count = 0
        scene_count = 0
        if chapters_ready:
            plan_count = len(self._load_chapter_plan()["chapters"])
        if chapters_ready and bible_ready and split_ready:
            scene_count = len(
                self._build_scene_manifest(
                    self._load_scene_chapters(
                        self._load_chapter_plan(),
                        self._load_bible(),
                        self._load_narration_chapters(self._load_chapter_plan()),
                    )
                )
            )
        scene_chapters = len(list((self.path / "06_scenes").glob("C[0-9][0-9].json")))
        assets_root = self.path / "08_scene_assets"
        asset_directories = [
            path for path in assets_root.iterdir() if path.is_dir()
        ] if assets_root.is_dir() else []
        assets_complete = sum(
            all((path / name).is_file() for name in ("source.png", "depth.png", "reveal.mp4"))
            for path in asset_directories
        )
        job_path = self.path / "05_tts_job.json"
        tts_job = _read_json_object(job_path) if job_path.is_file() else {}
        tts_ready = self._tts_audio_ready()
        prompts_ready = (self.path / "07_image_prompts.json").is_file()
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
        elif not prompts_ready:
            next_stage = "compile-prompts"
        elif assets_complete < scene_count:
            next_stage = "generate-scene-assets"
        elif not tts_ready:
            next_stage = "collect-tts" if tts_job.get("job_id") else "start-tts"
        else:
            next_stage = "complete"
        return {
            "project_id": self.metadata["project_id"],
            "title": self.title,
            "mode": self.metadata["mode"],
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
            "tts_job_status": tts_job.get("status"),
            "tts_audio_ready": tts_ready,
            "image_prompts_ready": prompts_ready,
            "scene_assets_complete": assets_complete,
            "scene_assets_total": scene_count,
            "messages_saved": len(self.messages),
            "next_stage": next_stage,
        }

    def _generate_text(
        self,
        client: GemmaClient,
        initial_prompt: str,
        *,
        stage: str,
        target_words: int,
        tolerance: float,
    ) -> str:
        prompt = initial_prompt
        last_error: GemmaValidationError | None = None
        for attempt in range(MAX_RETRIES + 1):
            reply = self._send(
                client,
                prompt,
                temperature=STAGES[stage]["temperature"],
            )
            try:
                text = self._complete_truncated_text(
                    client,
                    reply,
                    stage=stage,
                    deliverable="story" if stage == "story" else "narration script",
                )
                if stage == "story":
                    return validate_story_text(text, target_words)
                return validate_narration_text(text, target_words)
            except GemmaValidationError as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    minimum, maximum = word_range(target_words, tolerance)
                    retry_kind = "story_length" if stage == "story" else "narration_length"
                    prompt = build_retry(
                        retry_kind,
                        ACTUAL_WORDS=count_words(reply.content),
                        TARGET_WORDS=target_words,
                        MIN_WORDS=minimum,
                        MAX_WORDS=maximum,
                    )
        if last_error is None:
            raise GemmaValidationError(f"{stage} generation failed without a response.")
        raise GemmaValidationError(
            f"{stage.title()} did not pass validation after {MAX_RETRIES} retries: "
            f"{last_error}"
        ) from last_error

    def _complete_truncated_text(
        self,
        client: GemmaClient,
        first_reply: ChatReply,
        *,
        stage: str,
        deliverable: str,
    ) -> str:
        parts = [first_reply.content]
        reply = first_reply
        for _ in range(MAX_RETRIES):
            if reply.finish_reason != "length":
                return _join_continuations(parts)
            continuation = build_retry(
                "continuation",
                DELIVERABLE=deliverable,
            )
            reply = self._send(
                client,
                continuation,
                temperature=STAGES[stage]["temperature"],
            )
            parts.append(reply.content)
        if reply.finish_reason == "length":
            raise GemmaValidationError(
                f"{deliverable.title()} remains truncated after {MAX_RETRIES} "
                "continuation retries; it was not saved."
            )
        return _join_continuations(parts)

    def _request_json(
        self,
        client: GemmaClient,
        initial_prompt: str,
        *,
        stage: str,
        schema_name: str,
        schema: dict[str, Any],
        validator: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        prompt = initial_prompt
        last_error: GemmaValidationError | None = None
        for attempt in range(MAX_RETRIES + 1):
            reply = self._send(
                client,
                prompt,
                schema_name=schema_name,
                schema=schema,
                temperature=STAGES[stage]["temperature"],
            )
            try:
                if reply.finish_reason == "length":
                    raise GemmaValidationError(
                        "Gemma JSON response was truncated by the endpoint."
                    )
                payload = parse_json_response(reply.content)
                return validator(payload)
            except GemmaValidationError as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    prompt = self._json_repair_prompt(stage, exc)
        if last_error is None:
            raise GemmaValidationError(f"{stage} JSON response could not be validated.")
        raise GemmaValidationError(
            f"{stage.title()} JSON failed validation after {MAX_RETRIES} retries: "
            f"{last_error}"
        ) from last_error

    def _json_repair_prompt(
        self, stage: str, error: GemmaValidationError
    ) -> str:
        text = str(error)
        anchor_match = re.search(r"(?:chapter|split chapter) (\d+)", text, re.IGNORECASE)
        if "opening" in text.lower() and anchor_match:
            prompt = build_retry(
                "anchor",
                CHAPTER_INDEX=anchor_match.group(1),
                ANCHOR_ERROR=text,
            )
            return (
                prompt
                + "\nReturn the complete corrected JSON object for this stage."
            )
        return build_retry("json", VALIDATION_ERROR=text)

    def _scene_repair_prompt(
        self,
        error: GemmaValidationError,
        chapter_index: int,
        attempt: int,
    ) -> str:
        detail = str(error)
        if "exactly cover its narration" in detail:
            return build_retry("scene_copy", VALIDATION_ERROR=detail)
        if "word" in detail.lower() or "sentence" in detail.lower():
            return build_retry("scene_size", VALIDATION_ERROR=detail)
        if "character" in detail.lower() or "setting" in detail.lower() or "ID" in detail:
            return build_retry("json", VALIDATION_ERROR=detail)
        return build_retry("json", VALIDATION_ERROR=detail)

    def _send(
        self,
        client: GemmaClient,
        user_content: str,
        *,
        schema_name: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> ChatReply:
        next_messages = [
            *self.messages,
            {"role": "user", "content": user_content},
        ]
        reply = client.complete(
            next_messages,
            schema_name=schema_name,
            schema=schema,
            temperature=temperature,
            extra_body=GEMMA_EXTRA_BODY,
        )
        next_messages.append({"role": "assistant", "content": reply.content})
        self.messages = next_messages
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
            validate_scenes(
                payload,
                narration=narration_chapters[index - 1],
                bible=bible,
                chapter_num=index,
            )
            completed[index] = payload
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
    return {
        "title": metadata["title"],
        "mode": metadata["mode"],
        "style_hint": metadata["style_hint"],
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


def _join_continuations(parts: list[str]) -> str:
    result = parts[0].rstrip()
    for part in parts[1:]:
        continuation = part.lstrip()
        if not continuation:
            continue
        left_words = result.split()
        right_words = continuation.split()
        overlap = 0
        for size in range(min(40, len(left_words), len(right_words)), 0, -1):
            if [word.casefold() for word in left_words[-size:]] == [
                word.casefold() for word in right_words[:size]
            ]:
                overlap = size
                break
        if overlap:
            continuation = " ".join(right_words[overlap:])
        if continuation:
            result += (" " if result and not result.endswith(("\n", " ")) else "") + continuation
    return result.strip()


def _read_messages(path: Path) -> list[dict[str, str]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"Could not read conversation history: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid conversation JSON in {path}.") from exc
    if not isinstance(value, list) or not value:
        raise ValueError(f"Conversation history in {path} must be a non-empty list.")
    messages = []
    for index, item in enumerate(value):
        if (
            not isinstance(item, dict)
            or item.get("role") not in {"system", "user", "assistant"}
            or not isinstance(item.get("content"), str)
        ):
            raise ValueError(f"Invalid message at index {index} in {path}.")
        messages.append({"role": item["role"], "content": item["content"]})
    if messages[0]["role"] != "system":
        raise ValueError(f"Conversation history in {path} must start with system.")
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
