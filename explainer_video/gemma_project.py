from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from explainer_video.config import Settings
from explainer_video.gemma import (
    CHAPTER_SCENES_SCHEMA,
    STORY_BIBLE_SCHEMA,
    STORY_SYSTEM_PROMPT,
    VOICEOVER_SCHEMA,
    ChatReply,
    GemmaClient,
    GemmaValidationError,
    compile_image_prompts,
    expected_chapter_minutes,
    parse_json_response,
    validate_chapter_scenes,
    validate_full_story,
    validate_story_bible,
    validate_voiceover_chapter,
)
from explainer_video.tts import TTSClient, TTSJobResult


PROJECT_SCHEMA_VERSION = 2
PROJECT_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}\Z")


def project_path(projects_dir: Path, project_id: str) -> Path:
    if not PROJECT_SLUG_PATTERN.fullmatch(project_id):
        raise ValueError(
            "Project ID must use lowercase letters, numbers, and hyphens."
        )
    return projects_dir / project_id


@dataclass
class GemmaProject:
    path: Path
    metadata: dict[str, Any]
    messages: list[dict[str, str]]
    story: str | None
    story_bible: dict[str, Any] | None
    settings: Settings

    @classmethod
    def create(
        cls,
        settings: Settings,
        project_id: str,
        topic: str,
        target_minutes: float,
    ) -> GemmaProject:
        path = project_path(settings.gemma_projects_dir, project_id)
        if path.exists():
            raise FileExistsError(f"Gemma project already exists: {project_id}")
        if not topic.strip():
            raise ValueError("Project topic cannot be empty.")
        chapter_targets = expected_chapter_minutes(target_minutes)
        path.mkdir(parents=True)
        (path / "03_raw_chapters").mkdir()
        (path / "04_voiceover_chapters").mkdir()

        metadata = {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project_id": project_id,
            "topic": topic.strip(),
            "target_minutes": round(float(target_minutes), 2),
            "chapter_targets_minutes": chapter_targets,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        project = cls(
            path=path,
            metadata=metadata,
            messages=[{"role": "system", "content": STORY_SYSTEM_PROMPT}],
            story=None,
            story_bible=None,
            settings=settings,
        )
        project._save_metadata()
        project._save_messages()
        return project

    @classmethod
    def load(cls, settings: Settings, project_id: str) -> GemmaProject:
        path = project_path(settings.gemma_projects_dir, project_id)
        if not path.is_dir():
            raise FileNotFoundError(f"Gemma project does not exist: {project_id}")
        metadata = _read_json_object(path / "project.json")
        if metadata.get("schema_version") != PROJECT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported project schema in {path / 'project.json'}."
            )
        if metadata.get("project_id") != project_id:
            raise ValueError("Project ID does not match the project folder.")
        if not isinstance(metadata.get("topic"), str) or not metadata["topic"].strip():
            raise ValueError("Project metadata must contain a non-empty topic.")
        target_minutes = metadata.get("target_minutes")
        if isinstance(target_minutes, bool) or not isinstance(
            target_minutes, (int, float)
        ):
            raise ValueError("Project metadata target_minutes must be numeric.")
        expected_targets = expected_chapter_minutes(float(target_minutes))
        if metadata.get("chapter_targets_minutes") != expected_targets:
            raise ValueError("Project chapter targets do not match its target runtime.")

        messages = _read_messages(path / "messages.json")
        story_path = path / "01_full_story.md"
        story = validate_full_story(story_path.read_text(encoding="utf-8")) if (
            story_path.is_file()
        ) else None
        bible_path = path / "02_story_bible.json"
        story_bible = _read_json_object(bible_path) if bible_path.is_file() else None
        if story_bible is not None:
            if story is None:
                raise ValueError("Story Bible exists but the full story is missing.")
            validate_story_bible(story_bible, float(target_minutes))
        return cls(
            path=path,
            metadata=metadata,
            messages=messages,
            story=story,
            story_bible=story_bible,
            settings=settings,
        )

    def generate_full_story(self, client: GemmaClient) -> str:
        if self.story is not None:
            raise FileExistsError("This project already has a full story.")
        target_minutes = float(self.metadata["target_minutes"])
        chapter_targets = self.metadata["chapter_targets_minutes"]
        prompt = (
            "Write the complete, finished story for this explainer-video project. "
            "This is the first production stage: write the full narrative before "
            "creating its Story Bible or breaking it into visual scenes.\n"
            f"Topic: {self.metadata['topic']}\n"
            f"Target runtime: {target_minutes:g} minutes\n"
            f"Story parts and target minutes: {json.dumps(chapter_targets)}\n\n"
            "Write polished, coherent prose with a clear title and labeled chapter "
            "sections matching those parts. Complete the full beginning-to-ending "
            "narrative, including the resolution; do not return an outline, a Story "
            "Bible, scene descriptions, image prompts, or voiceover fragments. Keep "
            "the events and character details consistent throughout. Aim for roughly "
            f"{round(target_minutes * 145)} words overall, adjusting naturally for "
            "the topic and runtime."
        )
        reply = self._send(client, prompt)
        if reply.finish_reason == "length":
            raise GemmaValidationError(
                "Gemma stopped at the output-token limit; the incomplete story was "
                "not saved. Increase GEMMA_MAX_TOKENS and run generate-story again."
            )
        story = validate_full_story(reply.content)
        _atomic_write_text(self.path / "01_full_story.md", story + "\n")
        self.story = story
        return story

    def create_story_bible(self, client: GemmaClient) -> dict[str, Any]:
        if self.story is None:
            raise ValueError("Generate the complete story before its Story Bible.")
        if self.story_bible is not None:
            raise FileExistsError("This project already has a Story Bible.")
        target_minutes = float(self.metadata["target_minutes"])
        chapter_targets = self.metadata["chapter_targets_minutes"]
        prompt = (
            "Extract the master Story Bible from the complete story already included "
            "in this conversation. Do not change its plot, invent contradictory "
            "facts, or write new story scenes.\n"
            f"Required chapter target minutes, in order: {chapter_targets}\n"
            "Follow the supplied JSON Schema exactly. Include one chapter outline "
            "for each target and preserve the story's chronological order. Each "
            "chapter needs plot_beats that cover its complete portion of the story. "
            "For characters, use sequential IDs such as CHAR_1_MARCUS and CHAR_2_ELENA; "
            "the uppercase suffix must match the name, and numbering starts at 1. "
            "Keep each visual_lock focused on stable identity traits and consistent "
            "illustration details. Use sequential setting IDs such as SET_1_ROOFTOP. "
            "The global_art_style must be suitable for consistent 16:9 explainer art. "
            f"Use the exact target_minutes values {chapter_targets} (runtime "
            f"{target_minutes:g} minutes)."
        )

        def validate(payload: dict[str, Any]) -> dict[str, Any]:
            return validate_story_bible(payload, target_minutes)

        bible = self._request_structured(
            client,
            prompt,
            schema_name="gemma_story_bible",
            schema=STORY_BIBLE_SCHEMA,
            validator=validate,
        )
        _atomic_write_json(self.path / "02_story_bible.json", bible)
        self.story_bible = bible
        return bible

    def send_chat(self, client: GemmaClient, user_message: str) -> ChatReply:
        if not user_message.strip():
            raise ValueError("Chat message cannot be empty.")
        return self._send(client, user_message.strip())

    def generate_next_chapter(self, client: GemmaClient) -> dict[str, Any] | None:
        if self.story is None:
            raise ValueError("Generate the full story before generating chapters.")
        if self.story_bible is None:
            raise ValueError("Generate the Story Bible before generating chapters.")
        targets = self.metadata["chapter_targets_minutes"]
        existing = self._load_completed_chapters()
        next_num = next(
            (number for number in range(1, len(targets) + 1) if number not in existing),
            None,
        )
        if next_num is None:
            return None

        chapter_minutes = float(targets[next_num - 1])
        outline = self.story_bible["chapters"][next_num - 1]
        previous_chapters = [existing[number] for number in sorted(existing)]
        rolling_summary = [
            item["chapter_summary_for_next"] for item in previous_chapters
        ]
        previous_tail = [
            scene for item in previous_chapters for scene in item["scenes"][-2:]
        ][-2:]
        bible_context = {
            "title": self.story_bible["title"],
            "global_art_style": self.story_bible["global_art_style"],
            "characters": self.story_bible["characters"],
            "settings": self.story_bible["settings"],
        }
        prompt = (
            f"Create the visual scene breakdown for Chapter {next_num}. This is "
            "scene generation only; narration will be generated in a later phase.\n"
            f"Story Bible context: {json.dumps(bible_context, ensure_ascii=False)}\n"
            f"Chapter outline: {json.dumps(outline, ensure_ascii=False)}\n"
            f"Chapter target: {chapter_minutes:g} minutes.\n"
            f"Rolling summary of completed chapters: "
            f"{json.dumps(rolling_summary, ensure_ascii=False)}\n"
            f"Previous scene tail: {json.dumps(previous_tail, ensure_ascii=False)}\n\n"
            "Return one JSON chapter object matching the supplied schema. Cover the "
            "chapter's plot beats in order and end at its planned handoff. Use only "
            "the Bible's character IDs and setting IDs. characters_present must "
            "contain only characters visibly in that shot. image_prompt describes "
            "only visible action, pose, composition, and scene-specific lighting or "
            "color; Python adds the fixed character, setting, and art-style locks. "
            "Do not include narration, text, captions, or lettering in image_prompt. "
            "Do not redefine base character appearance or clothing there; use "
            "state_override only for a deliberate temporary outfit or state change. "
            "Use 4-10 seconds per scene, target roughly 30-38 scenes for a five-minute "
            "chapter (scaled to runtime), and make their total target duration cover "
            "the chapter. Include a concise chapter_summary_for_next."
        )

        def validate(payload: dict[str, Any]) -> dict[str, Any]:
            return validate_chapter_scenes(
                payload,
                chapter_num=next_num,
                chapter_minutes=chapter_minutes,
                bible=self.story_bible or {},
            )

        chapter = self._request_structured(
            client,
            prompt,
            schema_name="gemma_chapter_scenes",
            schema=CHAPTER_SCENES_SCHEMA,
            validator=validate,
        )
        _atomic_write_json(
            self.path / "03_raw_chapters" / f"ch_{next_num:02d}.json", chapter
        )
        existing[next_num] = chapter
        scenes = self._build_scene_manifest(existing)
        _atomic_write_json(self.path / "03_scenes.json", scenes)
        return {
            "chapter": chapter,
            "compiled_scenes": [
                scene
                for scene in scenes
                if scene["chapter_num"] == next_num
            ],
        }

    def generate_all_chapters(self, client: GemmaClient) -> list[dict[str, Any]]:
        generated: list[dict[str, Any]] = []
        while True:
            result = self.generate_next_chapter(client)
            if result is None:
                return generated
            generated.append(result)

    def generate_next_voiceover(self, client: GemmaClient) -> dict[str, Any] | None:
        if self.story is None or self.story_bible is None:
            raise ValueError("Generate the full story and Story Bible first.")
        chapters = self._load_completed_chapters()
        chapter_count = len(self.metadata["chapter_targets_minutes"])
        if len(chapters) != chapter_count:
            raise ValueError(
                "Generate every chapter's visual scenes before generating voiceover."
            )
        scenes = self._build_scene_manifest(chapters)
        voiceovers = self._load_voiceover_chapters(chapters, scenes)
        next_num = next(
            (number for number in range(1, chapter_count + 1) if number not in voiceovers),
            None,
        )
        if next_num is None:
            return None

        chapter_scenes = [
            scene for scene in scenes if scene["chapter_num"] == next_num
        ]
        outline = self.story_bible["chapters"][next_num - 1]
        previous_voiceover = [
            item
            for number in sorted(voiceovers)
            for item in voiceovers[number]["scene_voiceovers"]
        ][-3:]
        prompt_scenes = [
            {
                "scene_id": scene["scene_id"],
                "target_sec": scene["target_sec"],
                "setting_id": scene["setting_id"],
                "characters_present": scene["characters_present"],
                "image_prompt": scene["image_prompt"],
            }
            for scene in chapter_scenes
        ]
        prompt = (
            f"Write the complete spoken voiceover for Chapter {next_num}, now that "
            "all chapter visuals have been planned. This is a separate voiceover "
            "phase; do not change, repeat, or return image prompts.\n"
            f"Chapter outline: {json.dumps(outline, ensure_ascii=False)}\n"
            f"Ordered visual scenes to narrate: "
            f"{json.dumps(prompt_scenes, ensure_ascii=False)}\n"
            f"Voiceover immediately before this chapter: "
            f"{json.dumps(previous_voiceover, ensure_ascii=False)}\n\n"
            "Return one JSON object matching the supplied schema. Include exactly "
            "one non-empty voiceover for every listed scene_id, in exactly the same "
            "order, with no missing, duplicate, or extra IDs. Write natural, "
            "connected narration that follows the story and describes what the "
            "audience should understand, not merely what is already visible. Keep "
            "continuity with the prior voiceover. Aim for about 2.5 spoken words per "
            "scene target second, allowing natural variation. Return only these "
            "scene-mapped spoken words; no stage directions, timing, or image text."
        )
        expected_ids = [scene["scene_id"] for scene in chapter_scenes]

        def validate(payload: dict[str, Any]) -> dict[str, Any]:
            return validate_voiceover_chapter(
                payload,
                chapter_num=next_num,
                expected_scene_ids=expected_ids,
            )

        result = self._request_structured(
            client,
            prompt,
            schema_name="gemma_scene_voiceover",
            schema=VOICEOVER_SCHEMA,
            validator=validate,
        )
        _atomic_write_json(
            self.path / "04_voiceover_chapters" / f"ch_{next_num:02d}.json",
            result,
        )
        voiceovers[next_num] = result
        if len(voiceovers) == chapter_count:
            self._save_full_voiceover(scenes, voiceovers)
        return result

    def generate_all_voiceovers(self, client: GemmaClient) -> list[dict[str, Any]]:
        generated: list[dict[str, Any]] = []
        while True:
            result = self.generate_next_voiceover(client)
            if result is None:
                return generated
            generated.append(result)

    def compile_prompts(self) -> list[dict[str, Any]]:
        if self.story_bible is None:
            raise ValueError("Generate the Story Bible before compiling image prompts.")
        chapters = self._load_completed_chapters()
        chapter_count = len(self.metadata["chapter_targets_minutes"])
        if len(chapters) != chapter_count:
            raise ValueError("Generate all visual scene chapters first.")
        scenes = self._build_scene_manifest(chapters)
        voiceovers = self._load_voiceover_chapters(chapters, scenes)
        if len(voiceovers) != chapter_count:
            raise ValueError("Generate the complete scene-matched voiceover first.")
        voiceover_by_id = {
            item["scene_id"]: item["voiceover"]
            for number in sorted(voiceovers)
            for item in voiceovers[number]["scene_voiceovers"]
        }
        merged_scenes = [
            {**scene, "voiceover": voiceover_by_id[scene["scene_id"]]}
            for scene in scenes
        ]
        compiled = compile_image_prompts(self.story_bible, merged_scenes)
        _atomic_write_json(self.path / "05_image_prompts.json", compiled)
        return compiled

    def generate_voiceover_audio(
        self,
        client: TTSClient,
        *,
        on_job_created: Callable[[str, float, int], None] | None = None,
        on_status: Callable[[dict[str, object]], None] | None = None,
    ) -> TTSJobResult:
        if not self.status()["full_voiceover_ready"]:
            raise ValueError(
                "Generate and validate the complete scene-mapped voiceover first."
            )
        script_path = self.path / "04_full_voiceover_script.txt"
        job_path = self.path / "06_tts_job.json"

        def persist_job_created(job_id: str, wait_seconds: float, words: int) -> None:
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

        def persist_status(status: dict[str, object]) -> None:
            job_id = status.get("job_id")
            current = (
                _read_json_object(job_path)
                if job_path.is_file()
                else {"job_id": job_id}
            )
            current["status"] = status.get("status", "unknown")
            if isinstance(status.get("error"), str):
                current["error"] = status["error"]
            _atomic_write_json(job_path, current)
            if on_status is not None:
                on_status(status)

        existing_job = (
            _read_json_object(job_path) if job_path.is_file() else {}
        )
        existing_status = existing_job.get("status")
        if existing_status == "completed" and self._tts_audio_ready():
            raise FileExistsError("This project already has completed TTS audio.")
        if existing_status in {"queued", "running", "completed"}:
            job_id = existing_job.get("job_id")
            if not isinstance(job_id, str) or not job_id:
                raise ValueError("Saved TTS job is missing its job ID.")
            words = existing_job.get("word_count")
            if isinstance(words, bool) or not isinstance(words, int) or words < 1:
                words = len(script_path.read_text(encoding="utf-8").split())
            estimated_wait = existing_job.get("estimated_wait_seconds")
            if (
                isinstance(estimated_wait, bool)
                or not isinstance(estimated_wait, (int, float))
                or estimated_wait < 0
            ):
                estimated_wait = 0.0
            if on_job_created is not None:
                on_job_created(job_id, float(estimated_wait), words)
            result = client.resume_job(
                job_id,
                word_count=words,
                estimated_wait_seconds=float(estimated_wait),
                on_status=persist_status,
            )
        else:
            result = client.generate_from_file(
                script_path,
                on_job_created=persist_job_created,
                on_status=persist_status,
            )
        output_dir = self.path / "06_tts"
        wav_path = output_dir / f"voiceover_{result.job_id}.wav"
        srt_path = output_dir / f"voiceover_{result.job_id}.srt"
        _atomic_write_bytes(wav_path, result.wav_bytes)
        _atomic_write_text(srt_path, result.srt_text)
        _atomic_write_json(
            job_path,
            {
                "job_id": result.job_id,
                "status": "completed",
                "chunks": result.chunks,
                "word_count": result.word_count,
                "estimated_wait_seconds": result.estimated_wait_seconds,
                "wav_path": str(wav_path.relative_to(self.path)),
                "srt_path": str(srt_path.relative_to(self.path)),
            },
        )
        return result

    def _request_structured(
        self,
        client: GemmaClient,
        prompt: str,
        *,
        schema_name: str,
        schema: dict[str, Any],
        validator: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        current_prompt = prompt
        last_error: GemmaValidationError | None = None
        for attempt in range(2):
            reply = self._send(
                client,
                current_prompt,
                schema_name=schema_name,
                schema=schema,
            )
            try:
                if reply.finish_reason == "length":
                    raise GemmaValidationError(
                        "Gemma response reached its output-token limit."
                    )
                payload = parse_json_response(reply.content)
                return validator(payload)
            except GemmaValidationError as exc:
                last_error = exc
                if attempt == 0:
                    current_prompt = (
                        "Your previous response failed validation: "
                        f"{exc}\nReturn a corrected complete JSON object matching "
                        "the same schema. Do not omit any required information."
                    )
        if last_error is None:
            raise GemmaValidationError("Gemma response could not be validated.")
        raise last_error

    def _send(
        self,
        client: GemmaClient,
        user_content: str,
        *,
        schema_name: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> ChatReply:
        next_messages = [
            *self.messages,
            {"role": "user", "content": user_content},
        ]
        reply = client.complete(
            next_messages,
            schema_name=schema_name,
            schema=schema,
        )
        next_messages.append({"role": "assistant", "content": reply.content})
        self.messages = next_messages
        self._save_messages()
        return reply

    def _load_completed_chapters(self) -> dict[int, dict[str, Any]]:
        if self.story_bible is None:
            return {}
        completed: dict[int, dict[str, Any]] = {}
        chapter_dir = self.path / "03_raw_chapters"
        for number, chapter_minutes in enumerate(
            self.metadata["chapter_targets_minutes"], start=1
        ):
            file_path = chapter_dir / f"ch_{number:02d}.json"
            if not file_path.exists():
                continue
            chapter = _read_json_object(file_path)
            validate_chapter_scenes(
                chapter,
                chapter_num=number,
                chapter_minutes=float(chapter_minutes),
                bible=self.story_bible,
            )
            completed[number] = chapter
        expected_numbers = list(range(1, len(completed) + 1))
        if sorted(completed) != expected_numbers:
            raise ValueError(
                "Saved chapter files are not sequential; restore or remove the "
                "incomplete chapter before continuing."
            )
        return completed

    def _build_scene_manifest(
        self, chapters: dict[int, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        scenes: list[dict[str, Any]] = []
        for number in sorted(chapters):
            for scene in chapters[number]["scenes"]:
                scenes.append(
                    {
                        "scene_id": f"scene_{len(scenes) + 1:04d}",
                        "chapter_num": number,
                        **scene,
                    }
                )
        return scenes

    def _load_voiceover_chapters(
        self,
        chapters: dict[int, dict[str, Any]],
        scenes: list[dict[str, Any]],
    ) -> dict[int, dict[str, Any]]:
        voiceover_dir = self.path / "04_voiceover_chapters"
        loaded: dict[int, dict[str, Any]] = {}
        for number in sorted(chapters):
            file_path = voiceover_dir / f"ch_{number:02d}.json"
            if not file_path.is_file():
                continue
            expected_ids = [
                scene["scene_id"]
                for scene in scenes
                if scene["chapter_num"] == number
            ]
            voiceover_chapter = _read_json_object(file_path)
            validate_voiceover_chapter(
                voiceover_chapter,
                chapter_num=number,
                expected_scene_ids=expected_ids,
            )
            loaded[number] = voiceover_chapter
        expected_numbers = list(range(1, len(loaded) + 1))
        if sorted(loaded) != expected_numbers:
            raise ValueError(
                "Saved voiceover chapters are not sequential; restore or remove "
                "the incomplete chapter before continuing."
            )
        return loaded

    def _save_full_voiceover(
        self,
        scenes: list[dict[str, Any]],
        voiceovers: dict[int, dict[str, Any]],
    ) -> None:
        voiceover_by_id = {
            item["scene_id"]: item["voiceover"]
            for number in sorted(voiceovers)
            for item in voiceovers[number]["scene_voiceovers"]
        }
        mapped_scenes = [
            {**scene, "voiceover": voiceover_by_id[scene["scene_id"]]}
            for scene in scenes
        ]
        _atomic_write_json(self.path / "04_voiceover_scenes.json", mapped_scenes)
        chapter_texts = []
        for number in sorted(voiceovers):
            chapter_texts.append(
                " ".join(
                    item["voiceover"].strip()
                    for item in voiceovers[number]["scene_voiceovers"]
                )
            )
        _atomic_write_text(
            self.path / "04_full_voiceover_script.txt",
            "\n\n".join(chapter_texts).strip() + "\n",
        )
        _atomic_write_json(self.path / "03_scenes.json", mapped_scenes)

    def status(self) -> dict[str, Any]:
        completed = self._load_completed_chapters() if self.story_bible else {}
        scenes = self._build_scene_manifest(completed)
        voiceovers = (
            self._load_voiceover_chapters(completed, scenes) if completed else {}
        )
        chapter_count = len(self.metadata["chapter_targets_minutes"])
        all_chapters = len(completed) == chapter_count
        all_voiceovers = len(voiceovers) == chapter_count
        tts_audio_ready = self._tts_audio_ready()
        return {
            "project_id": self.metadata["project_id"],
            "topic": self.metadata["topic"],
            "target_minutes": self.metadata["target_minutes"],
            "full_story_ready": self.story is not None,
            "story_bible_ready": self.story_bible is not None,
            "chapters_total": chapter_count,
            "chapters_complete": len(completed),
            "scenes_total": len(scenes),
            "voiceover_chapters_complete": len(voiceovers),
            "full_voiceover_ready": all_voiceovers
            and (self.path / "04_full_voiceover_script.txt").is_file(),
            "tts_audio_ready": tts_audio_ready,
            "image_prompts_ready": (self.path / "05_image_prompts.json").is_file(),
            "next_stage": _next_stage(
                self.story is not None,
                self.story_bible is not None,
                all_chapters,
                all_voiceovers,
                (self.path / "05_image_prompts.json").is_file(),
                tts_audio_ready,
            ),
            "messages_saved": len(self.messages),
        }

    def _tts_audio_ready(self) -> bool:
        job_path = self.path / "06_tts_job.json"
        if not job_path.is_file():
            return False
        job = _read_json_object(job_path)
        if job.get("status") != "completed":
            return False
        wav_relative = job.get("wav_path")
        srt_relative = job.get("srt_path")
        if not isinstance(wav_relative, str) or not isinstance(srt_relative, str):
            return False
        wav_path = Path(wav_relative)
        srt_path = Path(srt_relative)
        if (
            wav_path.is_absolute()
            or srt_path.is_absolute()
            or ".." in wav_path.parts
            or ".." in srt_path.parts
        ):
            raise ValueError("Saved TTS artifact paths must stay inside the project.")
        return (
            (self.path / wav_path).is_file()
            and (self.path / srt_path).is_file()
        )

    def _save_metadata(self) -> None:
        _atomic_write_json(self.path / "project.json", self.metadata)

    def _save_messages(self) -> None:
        _atomic_write_json(self.path / "messages.json", self.messages)


def _next_stage(
    story_ready: bool,
    bible_ready: bool,
    chapters_ready: bool,
    voiceover_ready: bool,
    prompts_ready: bool,
    tts_audio_ready: bool,
) -> str:
    if not story_ready:
        return "generate-story"
    if not bible_ready:
        return "generate-bible"
    if not chapters_ready:
        return "all-chapters"
    if not voiceover_ready:
        return "all-voiceover"
    if not prompts_ready:
        return "compile-prompts"
    if not tts_audio_ready:
        return "generate-tts"
    return "align-scenes"


def _read_messages(path: Path) -> list[dict[str, str]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"Could not read conversation history: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid conversation JSON in {path}.") from exc
    if not isinstance(value, list) or not value:
        raise ValueError(f"Conversation history in {path} must be a non-empty list.")
    messages: list[dict[str, str]] = []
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
