from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from explainer_video.audio_transitions import (
    AudioTransitionCatalog,
    load_audio_transition_catalog,
)
from explainer_video.config import Settings


class AudioProjectInputError(ValueError):
    """Raised when a saved project cannot provide a complete audio-planning input."""


class AudioProject(Protocol):
    path: Path
    title: str
    metadata: dict[str, Any]

    def status(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ProjectAudioInput:
    project_id: str
    fixture: dict[str, Any]
    scene_count: int
    narration_word_count: int
    timeline_duration_ms: int


def validate_audio_input(value: Any) -> dict[str, Any]:
    required_keys = {
        "title",
        "story_summary",
        "sound_brief",
        "request_scope",
        "music_direction_lock",
        "carry_over",
        "other_chapters_outline",
        "scenes",
    }
    if not isinstance(value, dict) or set(value) != required_keys:
        raise AudioProjectInputError(
            "Audio input must contain exactly: " + ", ".join(sorted(required_keys))
        )
    for key in required_keys - {"scenes"}:
        if not isinstance(value[key], str) or not value[key].strip():
            raise AudioProjectInputError(
                f"Audio input field {key!r} must be non-empty text."
            )

    scenes = value["scenes"]
    if not isinstance(scenes, list) or not scenes:
        raise AudioProjectInputError("Audio input must contain at least one scene.")
    scene_ids: set[str] = set()
    previous_start = -math.inf
    for index, scene in enumerate(scenes, start=1):
        scene_keys = {"scene_id", "start_seconds", "end_seconds", "voiceover", "visual"}
        if not isinstance(scene, dict) or set(scene) != scene_keys:
            raise AudioProjectInputError(
                f"Audio input scene {index} must contain exactly: "
                + ", ".join(sorted(scene_keys))
            )
        scene_id = scene["scene_id"]
        if (
            not isinstance(scene_id, str)
            or not scene_id.strip()
            or scene_id in scene_ids
        ):
            raise AudioProjectInputError(
                f"Audio input scene {index} has an invalid or duplicate ID."
            )
        scene_ids.add(scene_id)
        for key in ("voiceover", "visual"):
            if not isinstance(scene[key], str) or not scene[key].strip():
                raise AudioProjectInputError(
                    f"Audio input scene {scene_id} needs non-empty {key} text."
                )
        start = scene["start_seconds"]
        end = scene["end_seconds"]
        if (
            type(start) not in (int, float)
            or type(end) not in (int, float)
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < previous_start
            or end <= start
        ):
            raise AudioProjectInputError(
                f"Audio input scene {scene_id} has invalid or unordered times."
            )
        previous_start = start
    return value


def build_audio_messages(
    prompt_text: str,
    fixture: dict[str, Any],
    *,
    transition_catalog: AudioTransitionCatalog | None = None,
) -> list[dict[str, str]]:
    validate_audio_input(fixture)
    if transition_catalog is None:
        transition_catalog = load_audio_transition_catalog()
    lines = [
        f"Title: {fixture['title']}",
        f"Story summary: {fixture['story_summary']}",
        f"PROJECT SOUND BRIEF: {fixture['sound_brief']}",
        f"REQUEST SCOPE: {fixture['request_scope']}",
        f"MUSIC DIRECTION LOCK: {fixture['music_direction_lock']}",
        f"CARRY-OVER: {fixture['carry_over']}",
        f"OTHER CHAPTERS OUTLINE: {fixture['other_chapters_outline']}",
        "Scenes:",
    ]
    for scene in fixture["scenes"]:
        lines.extend(
            [
                (
                    f"[{scene['scene_id']}] start {scene['start_seconds']:.3f}s "
                    f"| end {scene['end_seconds']:.3f}s"
                ),
                f"VOICEOVER: {scene['voiceover']}",
                f"VISUAL: {scene['visual']}",
            ]
        )
    lines.extend(["", "TRANSITION PROMPT:", transition_catalog.text])
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": "\n".join(lines)},
    ]


def build_project_audio_input(project: AudioProject) -> ProjectAudioInput:
    status = project.status()
    required_stages = (
        "tts_audio_ready",
        "scene_timing_ready",
        "scene_visuals_ready",
        "image_prompts_ready",
    )
    unavailable = [stage for stage in required_stages if status.get(stage) is not True]
    if unavailable:
        raise AudioProjectInputError(
            "Project is not ready for whole-project audio planning; complete: "
            + ", ".join(unavailable)
        )

    project_id = project.metadata.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        raise AudioProjectInputError("Saved project metadata has no valid project ID.")
    chapters_data = _read_json(project.path / "03_chapters.json")
    chapters = chapters_data.get("chapters") if isinstance(chapters_data, dict) else None
    if not isinstance(chapters, list) or not chapters:
        raise AudioProjectInputError("Saved project has no validated chapter summaries.")

    summary_parts: list[str] = []
    for index, chapter in enumerate(chapters, start=1):
        if not isinstance(chapter, dict):
            raise AudioProjectInputError(f"Chapter {index} summary is invalid.")
        title = chapter.get("title")
        summary = chapter.get("summary")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(summary, str)
            or not summary.strip()
        ):
            raise AudioProjectInputError(
                f"Chapter {index} needs a title and summary for whole-story context."
            )
        summary_parts.append(f"Chapter {index}: {title.strip()} - {summary.strip()}")

    timed_scenes = _read_json(project.path / "07_image_prompts.json")
    if not isinstance(timed_scenes, list) or not timed_scenes:
        raise AudioProjectInputError("Saved project has no timed visual scenes.")
    scenes: list[dict[str, Any]] = []
    expected_start_ms = 0
    narration_word_count = 0
    seen_scene_ids: set[str] = set()
    for index, timed_scene in enumerate(timed_scenes, start=1):
        if not isinstance(timed_scene, dict):
            raise AudioProjectInputError(f"Timed scene {index} is not an object.")
        scene_id = timed_scene.get("scene_id")
        start_ms = timed_scene.get("start_time_ms")
        end_ms = timed_scene.get("end_time_ms")
        voiceover = timed_scene.get("text")
        visual = timed_scene.get("visual_description")
        if (
            not isinstance(scene_id, str)
            or not scene_id.strip()
            or scene_id in seen_scene_ids
        ):
            raise AudioProjectInputError(
                f"Timed scene {index} has an invalid or duplicate scene ID."
            )
        if (
            type(start_ms) is not int
            or type(end_ms) is not int
            or start_ms != expected_start_ms
            or end_ms <= start_ms
        ):
            raise AudioProjectInputError(
                f"Timed scene {scene_id} does not continue the saved narration timeline."
            )
        if not isinstance(voiceover, str) or not voiceover.strip():
            raise AudioProjectInputError(
                f"Timed scene {scene_id} has no final voiceover text."
            )
        if not isinstance(visual, str) or not visual.strip():
            raise AudioProjectInputError(
                f"Timed scene {scene_id} has no visual description."
            )
        seen_scene_ids.add(scene_id)
        narration_word_count += len(voiceover.split())
        scenes.append(
            {
                "scene_id": scene_id,
                "start_seconds": start_ms / 1000.0,
                "end_seconds": end_ms / 1000.0,
                "voiceover": voiceover,
                "visual": visual,
            }
        )
        expected_start_ms = end_ms

    fixture = validate_audio_input(
        {
            "title": project.title,
            "story_summary": "\n".join(summary_parts),
            "sound_brief": "none",
            "request_scope": "WHOLE PROJECT",
            "music_direction_lock": "none",
            "carry_over": "none",
            "other_chapters_outline": "none",
            "scenes": scenes,
        }
    )
    return ProjectAudioInput(
        project_id=project_id,
        fixture=fixture,
        scene_count=len(scenes),
        narration_word_count=narration_word_count,
        timeline_duration_ms=expected_start_ms,
    )


def load_project_audio_input(
    settings: Settings,
    project_id: str,
) -> ProjectAudioInput:
    from explainer_video.gemma_project import GemmaProject

    project = GemmaProject.load(settings, project_id)
    return build_project_audio_input(project)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise AudioProjectInputError(f"Saved project JSON is invalid: {path.name}") from exc
