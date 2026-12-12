from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from openai import OpenAI, OpenAIError

from explainer_video.config import Settings


class GemmaAPIError(RuntimeError):
    """Raised when the configured Gemma endpoint cannot complete a request."""


class GemmaValidationError(ValueError):
    """Raised when a Gemma response does not satisfy the project contract."""


REASONING_BUDGET_TOKENS = 5000
OUTPUT_TOKEN_BUDGET = 4000
MAX_GENERATION_TOKENS = REASONING_BUDGET_TOKENS + OUTPUT_TOKEN_BUDGET
REASONING_BUDGET_MESSAGE = (
    "\n\nthinking budget exceeded, let's answer now\n"
)
_REPETITION_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\w\s]", re.IGNORECASE)
OUTPUT_FAILURE_FINISH_REASONS = {"length", "repetition"}


@dataclass(frozen=True)
class ChatReply:
    content: str
    finish_reason: str | None


def has_repetition_loop(content: str) -> bool:
    tokens = _REPETITION_TOKEN_RE.findall(content.casefold())[-512:]
    for period in range(1, min(64, len(tokens) // 3) + 1):
        repetitions = 12 if period == 1 else 4 if period < 8 else 3
        if len(tokens) < period * repetitions:
            continue
        pattern = tokens[-period:]
        if not any(token.isalnum() for token in pattern):
            continue
        start = len(tokens) - period * repetitions
        if all(
            tokens[start + index * period : start + (index + 1) * period] == pattern
            for index in range(repetitions)
        ):
            return True
    return False


STORY_BIBLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "global_art_style", "characters", "settings", "chapters"],
    "properties": {
        "title": {"type": "string"},
        "global_art_style": {"type": "string"},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "name", "visual_lock"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "visual_lock": {"type": "string"},
                },
            },
        },
        "settings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "visual_lock"],
                "properties": {
                    "id": {"type": "string"},
                    "visual_lock": {"type": "string"},
                },
            },
        },
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "chapter_num",
                    "chapter_title",
                    "target_minutes",
                    "plot_beats",
                ],
                "properties": {
                    "chapter_num": {"type": "integer"},
                    "chapter_title": {"type": "string"},
                    "target_minutes": {"type": "number"},
                    "plot_beats": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}


CHAPTER_SCENES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chapter_num", "chapter_summary_for_next", "scenes"],
    "properties": {
        "chapter_num": {"type": "integer"},
        "chapter_summary_for_next": {"type": "string"},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "target_sec",
                    "setting_id",
                    "characters_present",
                    "state_override",
                    "image_prompt",
                ],
                "properties": {
                    "target_sec": {"type": "integer", "minimum": 4, "maximum": 10},
                    "setting_id": {"type": "string"},
                    "characters_present": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "state_override": {"type": "string"},
                    "image_prompt": {"type": "string"},
                },
            },
        },
    },
}


VOICEOVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chapter_num", "scene_voiceovers"],
    "properties": {
        "chapter_num": {"type": "integer"},
        "scene_voiceovers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["scene_id", "voiceover"],
                "properties": {
                    "scene_id": {"type": "string"},
                    "voiceover": {"type": "string"},
                },
            },
        },
    },
}


def expected_chapter_minutes(target_minutes: float) -> list[float]:
    target_minutes = round(target_minutes, 2)
    if not math.isfinite(target_minutes) or target_minutes < 0.01:
        raise ValueError("Target runtime must be a positive number of minutes.")
    chapter_count = math.ceil(target_minutes / 5.0)
    remaining = target_minutes
    targets: list[float] = []
    for _ in range(chapter_count):
        chapter_minutes = min(5.0, remaining)
        targets.append(round(chapter_minutes, 2))
        remaining = round(remaining - chapter_minutes, 2)
    return targets


class GemmaClient:
    def __init__(self, settings: Settings):
        if not settings.gemma_api_base_url:
            raise ValueError("GEMMA_API_BASE_URL is not configured in .env.")
        if not settings.gemma_api_token:
            raise ValueError("GEMMA_API_TOKEN is not configured in .env.")
        parsed_url = urlsplit(settings.gemma_api_base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("GEMMA_API_BASE_URL must be an absolute http(s) URL.")
        if not settings.gemma_model:
            raise ValueError("GEMMA_MODEL cannot be empty.")

        self.settings = settings
        self.client = OpenAI(
            base_url=settings.gemma_api_base_url,
            api_key=settings.gemma_api_token,
            timeout=settings.gemma_api_timeout_seconds,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema_name: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> ChatReply:
        if not messages:
            raise ValueError("At least one chat message is required.")
        if (schema_name is None) != (schema is None):
            raise ValueError("Schema name and schema must be supplied together.")
        if max_tokens is not None and (
            type(max_tokens) is not int or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        request: dict[str, Any] = {
            "model": self.settings.gemma_model,
            "messages": messages,
            "max_tokens": max_tokens or MAX_GENERATION_TOKENS,
        }
        if temperature is not None:
            request["temperature"] = temperature
        request["extra_body"] = {
            **(extra_body or {}),
            "reasoning_budget_tokens": REASONING_BUDGET_TOKENS,
            "reasoning_budget_message": REASONING_BUDGET_MESSAGE,
        }
        if schema is not None and schema_name is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }

        content_parts: list[str] = []
        repetition_window = ""
        finish_reason: str | None = None
        try:
            with self.client.chat.completions.create(
                **request,
                stream=True,
            ) as stream:
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    content = choice.delta.content
                    if isinstance(content, str):
                        content_parts.append(content)
                        repetition_window = (repetition_window + content)[-8192:]
                        if has_repetition_loop(repetition_window):
                            finish_reason = "repetition"
                            break
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
        except OpenAIError as exc:
            raise GemmaAPIError(f"Gemma chat request failed: {exc}") from exc

        content = "".join(content_parts)
        if not content.strip():
            raise GemmaAPIError("Gemma returned an empty or non-text chat response.")
        return ChatReply(content=content.strip(), finish_reason=finish_reason)


def parse_json_response(content: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()
    start = cleaned.find("{")
    if start < 0:
        raise GemmaValidationError("Gemma response contains no JSON object.")

    depth = 0
    in_string = False
    escaped = False
    end = -1
    for index in range(start, len(cleaned)):
        character = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
    if end < 0:
        raise GemmaValidationError("Gemma JSON response is incomplete.")
    try:
        value = json.loads(cleaned[start:end])
    except json.JSONDecodeError as exc:
        raise GemmaValidationError(
            f"Gemma returned invalid JSON at line {exc.lineno}, column {exc.colno}."
        ) from exc
    if not isinstance(value, dict):
        raise GemmaValidationError("Gemma JSON response must be an object.")
    return value


def validate_full_story(story: str) -> str:
    normalized = story.strip()
    if len(normalized) < 100:
        raise GemmaValidationError(
            "Gemma's complete story is too short to continue the project."
        )
    return normalized


def validate_story_bible(
    bible: dict[str, Any], target_minutes: float
) -> dict[str, Any]:
    _require_exact_keys(
        bible,
        {"title", "global_art_style", "characters", "settings", "chapters"},
        "story bible",
    )
    _require_nonempty_string(bible, "title", "story bible")
    _require_nonempty_string(bible, "global_art_style", "story bible")
    characters = _require_list(bible, "characters", "story bible")
    settings = _require_list(bible, "settings", "story bible")
    chapters = _require_list(bible, "chapters", "story bible")
    _validate_registry(characters, "character", "CHAR_", require_name=True)
    _validate_registry(settings, "setting", "SET_", require_name=False)
    if not settings:
        raise GemmaValidationError("Story Bible must define at least one setting.")

    expected_targets = expected_chapter_minutes(target_minutes)
    if len(chapters) != len(expected_targets):
        raise GemmaValidationError(
            f"Story Bible must contain {len(expected_targets)} chapters."
        )
    for chapter_num, (chapter, expected_minutes) in enumerate(
        zip(chapters, expected_targets), start=1
    ):
        if not isinstance(chapter, dict):
            raise GemmaValidationError("Every chapter outline must be an object.")
        _require_exact_keys(
            chapter,
            {"chapter_num", "chapter_title", "target_minutes", "plot_beats"},
            f"chapter outline {chapter_num}",
        )
        _require_integer(chapter, "chapter_num", f"chapter outline {chapter_num}")
        if chapter["chapter_num"] != chapter_num:
            raise GemmaValidationError("Chapter numbers must be sequential from 1.")
        _require_nonempty_string(chapter, "chapter_title", f"chapter {chapter_num}")
        beats = chapter.get("plot_beats")
        if (
            not isinstance(beats, list)
            or not beats
            or any(not isinstance(beat, str) or not beat.strip() for beat in beats)
        ):
            raise GemmaValidationError(
                f"Chapter {chapter_num} must have non-empty plot_beats."
            )
        actual_minutes = chapter.get("target_minutes")
        if (
            isinstance(actual_minutes, bool)
            or not isinstance(actual_minutes, (float, int))
            or not math.isfinite(float(actual_minutes))
            or not math.isclose(
                float(actual_minutes), expected_minutes, abs_tol=0.02
            )
        ):
            raise GemmaValidationError(
                f"Chapter {chapter_num} must target {expected_minutes:g} minutes."
            )
    return bible


def validate_chapter_scenes(
    chapter: dict[str, Any],
    *,
    chapter_num: int,
    chapter_minutes: float,
    bible: dict[str, Any],
) -> dict[str, Any]:
    _require_exact_keys(
        chapter,
        {"chapter_num", "chapter_summary_for_next", "scenes"},
        f"chapter {chapter_num}",
    )
    _require_integer(chapter, "chapter_num", f"chapter {chapter_num}")
    if chapter["chapter_num"] != chapter_num:
        raise GemmaValidationError(f"Expected chapter_num {chapter_num}.")
    _require_nonempty_string(chapter, "chapter_summary_for_next", "chapter")
    scenes = _require_list(chapter, "scenes", "chapter")
    minimum_scenes = max(1, math.ceil(chapter_minutes * 6))
    maximum_scenes = max(minimum_scenes, math.ceil(chapter_minutes * 8))
    if not minimum_scenes <= len(scenes) <= maximum_scenes:
        raise GemmaValidationError(
            f"Chapter {chapter_num} has {len(scenes)} scenes; it needs "
            f"{minimum_scenes}-{maximum_scenes} for its {chapter_minutes:g}-minute "
            "target."
        )

    character_ids = {item["id"] for item in bible["characters"]}
    setting_ids = {item["id"] for item in bible["settings"]}
    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise GemmaValidationError(f"Scene {index} must be an object.")
        _require_exact_keys(
            scene,
            {
                "target_sec",
                "setting_id",
                "characters_present",
                "state_override",
                "image_prompt",
            },
            f"scene {index}",
        )
        _require_integer(scene, "target_sec", f"scene {index}")
        if not 4 <= scene["target_sec"] <= 10:
            raise GemmaValidationError(
                f"Scene {index} target_sec must be between 4 and 10."
            )
        _require_nonempty_string(scene, "setting_id", f"scene {index}")
        if scene["setting_id"] not in setting_ids:
            raise GemmaValidationError(
                f"Scene {index} refers to unknown setting {scene['setting_id']!r}."
            )
        _require_nonempty_string(scene, "image_prompt", f"scene {index}")
        if not isinstance(scene.get("state_override"), str):
            raise GemmaValidationError(
                f"Scene {index} state_override must be a string."
            )
        present = scene.get("characters_present")
        if (
            not isinstance(present, list)
            or any(not isinstance(identifier, str) for identifier in present)
        ):
            raise GemmaValidationError(
                f"Scene {index} characters_present must be a list of IDs."
            )
        if len(present) != len(set(present)):
            raise GemmaValidationError(
                f"Scene {index} contains duplicate character IDs."
            )
        unknown = set(present) - character_ids
        if unknown:
            raise GemmaValidationError(
                f"Scene {index} refers to unknown character IDs: "
                + ", ".join(sorted(unknown))
            )
    target_seconds = sum(scene["target_sec"] for scene in scenes)
    expected_seconds = chapter_minutes * 60
    if not expected_seconds * 0.7 <= target_seconds <= expected_seconds * 1.3:
        raise GemmaValidationError(
            f"Chapter {chapter_num} scene durations total {target_seconds} seconds; "
            f"they must cover roughly 70%-130% of the {expected_seconds:g}-second "
            "chapter target."
        )
    return chapter


def validate_voiceover_chapter(
    voiceover_chapter: dict[str, Any],
    *,
    chapter_num: int,
    expected_scene_ids: list[str],
) -> dict[str, Any]:
    _require_exact_keys(
        voiceover_chapter,
        {"chapter_num", "scene_voiceovers"},
        f"voiceover chapter {chapter_num}",
    )
    _require_integer(
        voiceover_chapter, "chapter_num", f"voiceover chapter {chapter_num}"
    )
    if voiceover_chapter["chapter_num"] != chapter_num:
        raise GemmaValidationError(
            f"Expected voiceover chapter_num {chapter_num}."
        )
    items = _require_list(voiceover_chapter, "scene_voiceovers", "voiceover chapter")
    actual_scene_ids: list[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise GemmaValidationError(
                f"Voiceover entry {index} must be an object."
            )
        _require_exact_keys(item, {"scene_id", "voiceover"}, f"voiceover entry {index}")
        actual_scene_ids.append(
            _require_nonempty_string(item, "scene_id", f"voiceover entry {index}")
        )
        _require_nonempty_string(item, "voiceover", f"voiceover entry {index}")
    if actual_scene_ids != expected_scene_ids:
        raise GemmaValidationError(
            "Voiceover scene IDs must exactly match the chapter's ordered scene IDs."
        )
    return voiceover_chapter


def compile_image_prompts(
    bible: dict[str, Any], scenes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    characters = {
        character["id"]: f"{character['name']} ({character['id']}): "
        f"{character['visual_lock']}"
        for character in bible["characters"]
    }
    settings = {
        setting["id"]: setting["visual_lock"] for setting in bible["settings"]
    }
    compiled: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for scene in scenes:
        scene_id = scene["scene_id"]
        if scene_id in seen_ids:
            raise GemmaValidationError(f"Duplicate scene ID: {scene_id}.")
        seen_ids.add(scene_id)
        character_descriptions = [
            characters[identifier] for identifier in scene["characters_present"]
        ]
        prompt_parts = [
            bible["global_art_style"].strip().rstrip("."),
            f"Setting: {settings[scene['setting_id']].strip().rstrip('.')}",
        ]
        if character_descriptions:
            prompt_parts.append("Characters: " + "; ".join(character_descriptions))
        state_override = scene["state_override"].strip()
        if state_override:
            prompt_parts.append(
                "Temporary state or outfit override for this scene: "
                + state_override.rstrip(".")
            )
        prompt_parts.extend(
            [
                "Action and framing: " + scene["image_prompt"].strip().rstrip("."),
                "No words, lettering, labels, numbers, logos, or watermark",
            ]
        )
        compiled.append(
            {
                **scene,
                "final_image_prompt": ". ".join(prompt_parts) + ".",
            }
        )
    return compiled


def _validate_registry(
    items: list[Any], label: str, prefix: str, *, require_name: bool
) -> None:
    seen_ids: set[str] = set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise GemmaValidationError(f"Story Bible {label} {index} must be an object.")
        expected_keys = {"id", "visual_lock"}
        if require_name:
            expected_keys.add("name")
        _require_exact_keys(item, expected_keys, f"{label} {index}")
        identifier = _require_nonempty_string(item, "id", f"{label} {index}")
        if identifier in seen_ids:
            raise GemmaValidationError(f"Duplicate {label} ID: {identifier}.")
        match = re.fullmatch(rf"{prefix}(\d+)_([A-Z0-9_]+)", identifier)
        if match is None or int(match.group(1)) != index:
            raise GemmaValidationError(
                f"{label.title()} IDs must be numbered sequentially as "
                f"{prefix}{index}_NAME."
            )
        if require_name:
            name = _require_nonempty_string(item, "name", f"{label} {index}")
            name_slug = re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")
            if match.group(2) != name_slug:
                raise GemmaValidationError(
                    f"{label.title()} ID {identifier} must include the name {name!r}."
                )
        _require_nonempty_string(item, "visual_lock", f"{label} {index}")
        seen_ids.add(identifier)


def _require_list(payload: dict[str, Any], key: str, context: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise GemmaValidationError(f"{context} field {key!r} must be a list.")
    return value


def _require_integer(payload: dict[str, Any], key: str, context: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise GemmaValidationError(f"{context} field {key!r} must be an integer.")
    return value


def _require_nonempty_string(
    payload: dict[str, Any], key: str, context: str
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise GemmaValidationError(
            f"{context} field {key!r} must be a non-empty string."
        )
    return value.strip()


def _require_exact_keys(
    payload: dict[str, Any], expected: set[str], context: str
) -> None:
    actual = set(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if extra:
            details.append("unexpected: " + ", ".join(extra))
        raise GemmaValidationError(
            f"{context} has invalid fields ({'; '.join(details)})."
        )
