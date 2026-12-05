from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

from explainer_video.gemma import GemmaValidationError


_WORD_RE = re.compile(r"\b[\w]+(?:['’][\w]+)*\b", re.UNICODE)
_SHOT_TYPES = {
    "Wide shot",
    "Medium shot",
    "Close-up",
    "Extreme close-up",
    "Aerial shot",
    "Low-angle shot",
    "High-angle shot",
    "Over-the-shoulder shot",
}

BIBLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["art_style", "characters", "settings"],
    "properties": {
        "art_style": {"type": "string"},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "name", "aliases", "description"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "description": {"type": "string"},
                },
            },
        },
        "settings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "name", "description"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                },
            },
        },
    },
}

CHAPTER_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chapters"],
    "properties": {
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "summary", "opening_words"],
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "opening_words": {"type": "string"},
                },
            },
        }
    },
}

CHAPTER_SPLIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chapters"],
    "properties": {
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["index", "opening_words"],
                "properties": {
                    "index": {"type": "integer"},
                    "opening_words": {"type": "string"},
                },
            },
        }
    },
}

SCENES_SHAPE: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scenes"],
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "text",
                    "setting_id",
                    "characters",
                    "state_override",
                ],
                "properties": {
                    "text": {"type": "string"},
                    "setting_id": {"type": ["string", "null"]},
                    "characters": {"type": "array", "items": {"type": "string"}},
                    "state_override": {"type": "string"},
                },
            },
        }
    },
}

VISUALS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["visuals"],
    "properties": {
        "visuals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "visual_description"],
                "properties": {
                    "id": {"type": "string"},
                    "visual_description": {"type": "string"},
                },
            },
        }
    },
}


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in _WORD_RE.finditer(text)]


def count_words(text: str) -> int:
    return len(word_spans(text))


def word_range(target: int, tolerance: float) -> tuple[int, int]:
    if target < 1 or not 0 <= tolerance < 1:
        raise ValueError("Word target and tolerance are invalid.")
    return (
        math.ceil(target * (1 - tolerance) - 1e-9),
        math.floor(target * (1 + tolerance) + 1e-9),
    )


def size_vars(minutes: float, words_per_minute: float) -> dict[str, int | float]:
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Target runtime must be a positive finite number.")
    if not math.isfinite(words_per_minute) or words_per_minute <= 0:
        raise ValueError("Words per minute must be a positive finite number.")
    narration_words = round(minutes * words_per_minute)
    story_words = round(narration_words * 1.2)
    minimum_chapters = max(3, round(minutes / 4.5))
    maximum_chapters = max(minimum_chapters + 1, round(minutes / 3))
    return {
        "TARGET_MINUTES": int(minutes) if minutes.is_integer() else minutes,
        "NARRATION_TARGET_WORDS": narration_words,
        "STORY_TARGET_WORDS": story_words,
        "NARRATION_PARAGRAPHS": max(1, round(narration_words / 80)),
        "STORY_PARAGRAPHS": max(1, round(story_words / 150)),
        "MIN_CHAPTERS": minimum_chapters,
        "MAX_CHAPTERS": maximum_chapters,
    }


def dynamic_chapter_schema(minimum: int, maximum: int) -> dict[str, Any]:
    schema = _copy_schema(CHAPTER_PLAN_SCHEMA)
    schema["properties"]["chapters"]["minItems"] = minimum
    schema["properties"]["chapters"]["maxItems"] = maximum
    return schema


def validate_story_text(text: str, target_words: int) -> str:
    result = text.strip()
    if not result:
        raise GemmaValidationError("Story is empty.")
    if result.startswith(("#", "```")):
        raise GemmaValidationError("Story must be plain prose without markdown.")
    actual = count_words(result)
    minimum, maximum = word_range(target_words, 0.15)
    if not minimum <= actual <= maximum:
        raise GemmaValidationError(
            f"Story has {actual} words; the accepted range is {minimum}-{maximum} "
            f"around the {target_words}-word target."
        )
    return result


def validate_narration_text(text: str, target_words: int) -> str:
    result = text.strip()
    if not result:
        raise GemmaValidationError("Narration is empty.")
    if result.startswith(("#", "```")):
        raise GemmaValidationError("Narration must be plain text without markdown.")
    if re.search(r"\d", result):
        raise GemmaValidationError(
            "Narration contains digits; write numbers as spoken words."
        )
    minimum, maximum = word_range(target_words, 0.10)
    actual = count_words(result)
    if not minimum <= actual <= maximum:
        raise GemmaValidationError(
            f"Narration has {actual} words; the accepted range is {minimum}-{maximum} "
            f"around the {target_words}-word target."
        )
    return result


def validate_bible(payload: dict[str, Any]) -> dict[str, Any]:
    _exact_keys(payload, {"art_style", "characters", "settings"}, "Bible")
    _bounded_text(payload, "art_style", "Bible art_style", 40, 70)
    characters = _list(payload, "characters", "Bible")
    settings = _list(payload, "settings", "Bible")
    if len(characters) > 12:
        raise GemmaValidationError("Bible may contain at most 12 characters.")
    if not settings:
        raise GemmaValidationError("Bible must contain at least one setting.")
    if len(settings) > 12:
        raise GemmaValidationError("Bible may contain at most 12 settings.")

    canonical_names: dict[str, str] = {}
    for index, character in enumerate(characters, start=1):
        context = f"character {index}"
        if not isinstance(character, dict):
            raise GemmaValidationError(f"Bible {context} must be an object.")
        _exact_keys(
            character,
            {"id", "name", "aliases", "description"},
            context,
        )
        _fixed_id(character, "id", "CHAR_", index, context)
        name = _required_text(character, "name", context)
        _add_unique_alias(canonical_names, name, character["id"])
        aliases = _list(character, "aliases", context)
        if any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise GemmaValidationError(
                f"{context} aliases must contain only non-empty strings."
            )
        for alias in aliases:
            if alias.strip().casefold() == name.casefold():
                raise GemmaValidationError(
                    f"{context} aliases must not repeat its canonical name."
                )
            _add_unique_alias(canonical_names, alias.strip(), character["id"])
        _bounded_text(character, "description", context, 40, 70)

    setting_names: set[str] = set()
    for index, setting in enumerate(settings, start=1):
        context = f"setting {index}"
        if not isinstance(setting, dict):
            raise GemmaValidationError(f"Bible {context} must be an object.")
        _exact_keys(setting, {"id", "name", "description"}, context)
        _fixed_id(setting, "id", "SET_", index, context)
        name = _required_text(setting, "name", context)
        normalized_name = name.casefold()
        if normalized_name in setting_names:
            raise GemmaValidationError(f"Duplicate setting name: {name!r}.")
        setting_names.add(normalized_name)
        _bounded_text(setting, "description", context, 40, 70)
    return payload


def validate_chapter_plan(
    payload: dict[str, Any],
    *,
    story: str,
    minimum_chapters: int,
    maximum_chapters: int,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    _exact_keys(payload, {"chapters"}, "chapter plan")
    chapters = _list(payload, "chapters", "chapter plan")
    if not minimum_chapters <= len(chapters) <= maximum_chapters:
        raise GemmaValidationError(
            f"Chapter plan has {len(chapters)} chapters; expected "
            f"{minimum_chapters}-{maximum_chapters}."
        )

    anchors: list[str] = []
    starts: list[int] = []
    for index, chapter in enumerate(chapters, start=1):
        context = f"chapter {index}"
        if not isinstance(chapter, dict):
            raise GemmaValidationError(f"{context} must be an object.")
        _exact_keys(chapter, {"title", "summary", "opening_words"}, context)
        title = _required_text(chapter, "title", context)
        title_count = count_words(title)
        if not 2 <= title_count <= 6:
            raise GemmaValidationError(f"{context} title must contain 2-6 words.")
        summary = _required_text(chapter, "summary", context)
        if count_words(summary) > 25:
            raise GemmaValidationError(f"{context} summary must be at most 25 words.")
        anchor = _validate_anchor(chapter, context)
        anchors.append(anchor)
        starts.append(_unique_occurrence(story, anchor, context))

    _validate_anchor_order(starts, anchors, story, "chapter plan")
    if starts[0] != _first_word_offset(story):
        raise GemmaValidationError("Chapter 1 must begin at the first word of the story.")
    _validate_sentence_starts(starts, story, "chapter plan")
    story_chapters = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(story)
        story_chapters.append(
            {
                "title": chapters[index]["title"].strip(),
                "summary": chapters[index]["summary"].strip(),
                "story": story[start:end],
            }
        )
    if "".join(chapter["story"] for chapter in story_chapters).strip() != story.strip():
        raise GemmaValidationError("Chapter slicing lost or repeated story text.")
    return payload, story_chapters


def validate_chapter_split(
    payload: dict[str, Any],
    *,
    script: str,
    chapter_count: int,
) -> tuple[dict[str, Any], list[str]]:
    _exact_keys(payload, {"chapters"}, "chapter split")
    chapters = _list(payload, "chapters", "chapter split")
    if len(chapters) != chapter_count:
        raise GemmaValidationError(
            f"Chapter split must contain exactly {chapter_count} entries."
        )
    anchors: list[str] = []
    starts: list[int] = []
    for index, chapter in enumerate(chapters, start=1):
        context = f"split chapter {index}"
        if not isinstance(chapter, dict):
            raise GemmaValidationError(f"{context} must be an object.")
        _exact_keys(chapter, {"index", "opening_words"}, context)
        value = chapter.get("index")
        if isinstance(value, bool) or not isinstance(value, int) or value != index:
            raise GemmaValidationError(
                f"{context} index must be the integer {index}."
            )
        anchor = _validate_anchor(chapter, context)
        anchors.append(anchor)
        starts.append(_unique_occurrence(script, anchor, context))

    _validate_anchor_order(starts, anchors, script, "chapter split")
    if starts[0] != _first_word_offset(script):
        raise GemmaValidationError(
            "Narration chapter 1 must begin at the first word of the script."
        )
    _validate_sentence_starts(starts, script, "chapter split")
    chapter_texts = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(script)
        chapter_texts.append(script[start:end])
    if "".join(chapter_texts).strip() != script.strip():
        raise GemmaValidationError("Chapter splitting lost or repeated narration.")
    return payload, chapter_texts


def validate_scenes(
    payload: dict[str, Any],
    *,
    narration: str,
    bible: dict[str, Any],
    chapter_num: int,
) -> dict[str, Any]:
    _exact_keys(payload, {"scenes"}, f"chapter {chapter_num} scenes")
    scenes = _list(payload, "scenes", f"chapter {chapter_num} scenes")
    if not scenes:
        raise GemmaValidationError(f"Chapter {chapter_num} must have scenes.")
    setting_ids = {setting["id"] for setting in bible["settings"]}
    character_ids = {character["id"] for character in bible["characters"]}
    source_spans = word_spans(narration)
    if not source_spans:
        raise GemmaValidationError(
            f"Chapter {chapter_num} narration contains no words."
        )
    cursor = 0
    validated_scenes = []
    for index, scene in enumerate(scenes, start=1):
        context = f"chapter {chapter_num} scene {index}"
        if not isinstance(scene, dict):
            raise GemmaValidationError(f"{context} must be an object.")
        expected_keys = {"text", "setting_id", "characters", "state_override"}
        # Older saved scene files included a visual description in this stage.
        if set(scene) == expected_keys | {"visual_description"}:
            scene = {key: value for key, value in scene.items() if key != "visual_description"}
        _exact_keys(scene, expected_keys, context)
        narration_text = scene.get("text")
        if not isinstance(narration_text, str) or not narration_text.strip():
            raise GemmaValidationError(
                f"{context} field 'text' must be non-empty text."
            )
        scene_words = _normalized_word_tokens(narration_text)
        if not scene_words:
            raise GemmaValidationError(f"{context} must contain narration words.")
        end_cursor = cursor + len(scene_words)
        expected_words = [
            _normalized_word_tokens(narration[start:end])[0]
            for start, end in source_spans[cursor:end_cursor]
        ]
        if scene_words != expected_words:
            mismatch = next(
                (
                    offset
                    for offset, (actual, expected) in enumerate(
                        zip(scene_words, expected_words), start=1
                    )
                    if actual != expected
                ),
                min(len(scene_words), len(expected_words)) + 1,
            )
            expected = (
                expected_words[mismatch - 1]
                if mismatch <= len(expected_words)
                else "<end of narration>"
            )
            actual = (
                scene_words[mismatch - 1]
                if mismatch <= len(scene_words)
                else "<end of scene>"
            )
            raise GemmaValidationError(
                f"{context} narration differs at word {cursor + mismatch}: "
                f"expected {expected!r}, found {actual!r}."
            )
        if end_cursor > len(source_spans):
            raise GemmaValidationError(
                f"{context} contains more words than remain in the narration."
            )
        source_start = 0 if cursor == 0 else source_spans[cursor][0]
        source_end = (
            source_spans[end_cursor][0]
            if end_cursor < len(source_spans)
            else len(narration)
        )
        scene = {**scene, "text": narration[source_start:source_end]}
        cursor = end_cursor
        setting_id = scene.get("setting_id")
        if setting_id is not None and (
            not isinstance(setting_id, str) or setting_id not in setting_ids
        ):
            raise GemmaValidationError(
                f"{context} refers to unknown setting ID {setting_id!r}."
            )
        visible = _list(scene, "characters", context)
        if any(not isinstance(identifier, str) for identifier in visible):
            raise GemmaValidationError(
                f"{context} characters must contain only IDs."
            )
        if len(visible) != len(set(visible)):
            raise GemmaValidationError(f"{context} contains duplicate character IDs.")
        unknown = set(visible) - character_ids
        if unknown:
            raise GemmaValidationError(
                f"{context} refers to unknown character ID(s): "
                + ", ".join(sorted(unknown))
            )
        override = scene.get("state_override")
        if not isinstance(override, str):
            raise GemmaValidationError(
                f"{context} state_override must be a string."
            )
        validated_scenes.append(scene)

    if cursor != len(source_spans):
        raise GemmaValidationError(
            f"Chapter {chapter_num} scenes cover {cursor} of "
            f"{len(source_spans)} narration words."
        )
    return {"scenes": validated_scenes}


def validate_visuals(
    payload: dict[str, Any],
    *,
    expected_scene_ids: list[str],
) -> dict[str, Any]:
    _exact_keys(payload, {"visuals"}, "scene visuals")
    visuals = _list(payload, "visuals", "scene visuals")
    actual_scene_ids = []
    validated_visuals = []
    for index, visual in enumerate(visuals, start=1):
        context = f"scene visual {index}"
        if not isinstance(visual, dict):
            raise GemmaValidationError(f"{context} must be an object.")
        _exact_keys(visual, {"id", "visual_description"}, context)
        identifier = _required_text(visual, "id", context)
        actual_scene_ids.append(identifier)
        description = _bounded_text(
            visual, "visual_description", context, 60, 100
        )
        if not any(description.startswith(shot) for shot in _SHOT_TYPES):
            raise GemmaValidationError(
                f"{context} visual_description must begin with a supported shot type."
            )
        sentence_count = len(
            [part for part in re.split(r"(?<=[.!?])\s+", description) if part.strip()]
        )
        if not 2 <= sentence_count <= 6:
            raise GemmaValidationError(
                f"{context} visual_description must contain 2-6 sentences."
            )
        validated_visuals.append(
            {"id": identifier, "visual_description": description}
        )
    if actual_scene_ids != expected_scene_ids:
        raise GemmaValidationError(
            "Visual IDs must exactly match the finalized scene IDs in order."
        )
    return {"visuals": validated_visuals}


def _normalized_word_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text)
    return [
        "".join(character for character in match.group().casefold() if character.isalnum())
        for match in _WORD_RE.finditer(normalized)
    ]


def restore_scene_cut_points(
    payload: dict[str, Any], narration: str
) -> dict[str, Any]:
    scenes = payload.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise GemmaValidationError("Cannot restore cut points without scene entries.")
    spans = word_spans(narration)
    if len(spans) < len(scenes):
        raise GemmaValidationError(
            "Cannot restore scene cut points: fewer narration words than scenes."
        )
    weights = [
        max(1, count_words(scene.get("text", "")) if isinstance(scene, dict) else 0)
        for scene in scenes
    ]
    source_word_count = len(spans)
    counts = _allocate_scene_word_counts(weights, source_word_count)
    cursor = 0
    restored = []
    for scene, count in zip(scenes, counts):
        start = spans[cursor][0]
        end = (
            spans[cursor + count][0]
            if cursor + count < source_word_count
            else len(narration)
        )
        restored.append({**scene, "text": narration[start:end]})
        cursor += count
    if cursor != source_word_count:
        raise GemmaValidationError("Scene fallback did not consume all narration words.")
    return {"scenes": restored}


def compile_image_prompts(
    bible: dict[str, Any], scenes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    characters = {
        character["id"]: f"{character['name']}: "
        f"{character['description'].strip()}"
        for character in bible["characters"]
    }
    settings = {
        setting["id"]: setting["description"].strip()
        for setting in bible["settings"]
    }
    compiled = []
    seen: set[str] = set()
    for scene in scenes:
        scene_id = scene["scene_id"]
        if scene_id in seen:
            raise GemmaValidationError(f"Duplicate scene ID: {scene_id}.")
        seen.add(scene_id)
        prompt_parts = [bible["art_style"].strip().rstrip(".")]
        setting_ids = scene.get("setting_ids")
        if setting_ids is None:
            setting_ids = (
                [scene["setting_id"]]
                if scene["setting_id"] is not None
                else []
            )
        setting_descriptions = [
            settings[identifier].rstrip(".") for identifier in setting_ids
        ]
        if setting_descriptions:
            prompt_parts.append("Setting: " + "; ".join(setting_descriptions))
        visible = [
            characters[identifier] for identifier in scene["characters"]
        ]
        if visible:
            prompt_parts.append("Characters: " + "; ".join(visible))
        if scene["state_override"].strip():
            prompt_parts.append(
                "Temporary state: " + scene["state_override"].strip().rstrip(".")
            )
        prompt_parts.extend(
            [
                "Action and framing: "
                + scene["visual_description"].strip().rstrip("."),
                "No readable text, lettering, labels, numbers, logos or watermark",
            ]
        )
        compiled.append(
            {
                **scene,
                "final_image_prompt": ". ".join(prompt_parts) + ".",
            }
        )
    return compiled


def _allocate_scene_word_counts(weights: list[int], total: int) -> list[int]:
    count = len(weights)
    if total > count * 30:
        raise GemmaValidationError(
            "Scene fallback cannot preserve cuts within the 30-word maximum."
        )
    if total < count * 10:
        if total < count:
            raise GemmaValidationError(
                "Scene fallback cannot assign at least one word to every scene."
            )
        minimum_counts = [10] * (count - 1) + [1]
    else:
        minimum_counts = [10] * count
    if sum(minimum_counts) > total:
        minimum_counts = [1] * count
    weight_total = sum(weights)
    exact = [weight * total / weight_total for weight in weights]
    counts = [
        min(30, max(minimum_counts[index], int(round(value))))
        for index, value in enumerate(exact)
    ]
    while sum(counts) < total:
        candidates = [i for i, value in enumerate(counts) if value < 30]
        if not candidates:
            raise GemmaValidationError("Scene fallback exceeded the cut capacity.")
        selected = max(candidates, key=lambda i: exact[i] - counts[i])
        counts[selected] += 1
    while sum(counts) > total:
        candidates = [
            i for i, value in enumerate(counts) if value > minimum_counts[i]
        ]
        if not candidates:
            raise GemmaValidationError("Scene fallback cannot fit the source words.")
        selected = max(candidates, key=lambda i: counts[i] - exact[i])
        counts[selected] -= 1
    return counts


def _validate_anchor(item: dict[str, Any], context: str) -> str:
    anchor = _required_text(item, "opening_words", context)
    words = count_words(anchor)
    if not 10 <= words <= 20:
        raise GemmaValidationError(
            f"{context} opening_words must contain 10 words, extended up to 20 "
            "only to make it unique."
        )
    return anchor


def _unique_occurrence(source: str, anchor: str, context: str) -> int:
    occurrences = []
    start = 0
    while True:
        found = source.find(anchor, start)
        if found < 0:
            break
        occurrences.append(found)
        start = found + 1
    if not occurrences:
        raise GemmaValidationError(
            f"{context} opening was not found exactly in its source; copy it verbatim."
        )
    if len(occurrences) > 1:
        raise GemmaValidationError(
            f"{context} opening occurs more than once; extend it with following "
            "source words until it is unique."
        )
    return occurrences[0]


def _validate_anchor_order(
    starts: list[int], anchors: list[str], source: str, context: str
) -> None:
    del anchors, source
    for index in range(1, len(starts)):
        if starts[index] <= starts[index - 1]:
            raise GemmaValidationError(
                f"{context} openings must be in strictly increasing source order."
            )


def _validate_sentence_starts(starts: list[int], source: str, context: str) -> None:
    for index, start in enumerate(starts[1:], start=2):
        prefix = source[:start].rstrip().rstrip("\"'”’»)]}")
        if prefix and prefix[-1] not in ".!?":
            raise GemmaValidationError(
                f"{context} chapter {index} opening must begin at a sentence boundary."
            )


def _first_word_offset(text: str) -> int:
    match = _WORD_RE.search(text)
    if match is None:
        raise GemmaValidationError("Source text contains no words.")
    return match.start()


def _add_unique_alias(registry: dict[str, str], value: str, identifier: str) -> None:
    key = value.casefold()
    existing = registry.get(key)
    if existing is not None and existing != identifier:
        raise GemmaValidationError(
            f"Character name or alias {value!r} is ambiguous between Bible entries."
        )
    registry[key] = identifier


def _fixed_id(
    payload: dict[str, Any],
    key: str,
    prefix: str,
    index: int,
    context: str,
) -> str:
    value = _required_text(payload, key, context)
    if value != f"{prefix}{index}":
        raise GemmaValidationError(
            f"{context} ID must be exactly {prefix}{index} in order of first appearance."
        )
    return value


def _bounded_text(
    payload: dict[str, Any],
    key: str,
    context: str,
    minimum_words: int,
    maximum_words: int,
) -> str:
    value = _required_text(payload, key, context)
    count = count_words(value)
    if not minimum_words <= count <= maximum_words:
        raise GemmaValidationError(
            f"{context} must contain {minimum_words}-{maximum_words} words; got {count}."
        )
    return value


def _required_text(payload: dict[str, Any], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise GemmaValidationError(f"{context} field {key!r} must be non-empty text.")
    return value.strip()


def _list(payload: dict[str, Any], key: str, context: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise GemmaValidationError(f"{context} field {key!r} must be a list.")
    return value


def _exact_keys(payload: dict[str, Any], expected: set[str], context: str) -> None:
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


def _copy_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if isinstance(schema, dict):
        return {key: _copy_schema(value) for key, value in schema.items()}
    if isinstance(schema, list):
        return [_copy_schema(value) for value in schema]
    return schema
