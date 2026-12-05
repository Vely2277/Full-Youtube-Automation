from __future__ import annotations

import html
import re
import unicodedata
import wave
from typing import Any


_WORD_RE = re.compile(r"\b[\w]+(?:['’][\w]+)*\b", re.UNICODE)
_SRT_TIME_RE = re.compile(
    r"(?P<start>\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2,}:\d{2}:\d{2},\d{3})"
)


class SceneTimingError(ValueError):
    """Raised when the SRT cannot be mapped reliably onto scene narration."""


def align_and_merge_scenes(
    narration: str,
    srt_text: str,
    scenes: list[dict[str, Any]],
    *,
    minimum_scene_ms: int = 3000,
    audio_duration_ms: int | None = None,
) -> list[dict[str, Any]]:
    if minimum_scene_ms < 1:
        raise ValueError("Minimum scene duration must be positive.")
    if audio_duration_ms is not None and audio_duration_ms < 1:
        raise ValueError("Audio duration must be positive.")
    if not narration.strip():
        raise SceneTimingError("Cannot time scenes against empty narration.")
    if not scenes:
        raise SceneTimingError("Cannot time an empty scene list.")

    cues = _parse_word_srt(srt_text)
    narration_words = _words(narration)
    cue_words = [cue["word"] for cue in cues]
    _require_matching_words(narration_words, cue_words, "full narration and SRT")

    aligned: list[dict[str, Any]] = []
    word_cursor = 0
    for scene in scenes:
        scene_id = scene.get("scene_id")
        text = scene.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SceneTimingError(f"Scene {scene_id!r} has no narration text.")
        scene_words = _words(text)
        if not scene_words:
            raise SceneTimingError(f"Scene {scene_id!r} contains no spoken words.")
        word_end = word_cursor + len(scene_words)
        expected = cue_words[word_cursor:word_end]
        _require_matching_words(
            scene_words,
            expected,
            f"scene {scene_id!r} and its SRT word range",
            offset=word_cursor,
        )
        if word_end > len(cues):
            raise SceneTimingError(
                f"Scene {scene_id!r} contains more words than remain in the SRT."
            )

        scene_cues = cues[word_cursor:word_end]
        timed_scene = dict(scene)
        timed_scene["source_scene_ids"] = [scene_id]
        timed_scene["source_chapter_indices"] = [scene["chapter_index"]]
        timed_scene["source_setting_ids"] = (
            [scene["setting_id"]] if scene["setting_id"] is not None else []
        )
        timed_scene["voiceover_start_ms"] = scene_cues[0]["start_ms"]
        timed_scene["voiceover_end_ms"] = scene_cues[-1]["end_ms"]
        aligned.append(timed_scene)
        word_cursor = word_end

    if word_cursor != len(cues):
        raise SceneTimingError(
            f"Scene narration accounts for {word_cursor} of {len(cues)} SRT words."
        )

    for index, scene in enumerate(aligned):
        start_ms = 0 if index == 0 else scene["voiceover_start_ms"]
        if index + 1 < len(aligned):
            end_ms = aligned[index + 1]["voiceover_start_ms"]
            if end_ms < scene["voiceover_end_ms"]:
                raise SceneTimingError(
                    f"Scene {scene['scene_id']!r} overlaps the next scene's "
                    "voice-over timing."
                )
        else:
            end_ms = scene["voiceover_end_ms"]
        if end_ms < start_ms:
            raise SceneTimingError(
                f"Scene {scene['scene_id']!r} has an invalid time range."
            )
        _set_display_range(scene, start_ms, end_ms)

    if audio_duration_ms is not None:
        last_scene = aligned[-1]
        if audio_duration_ms < last_scene["voiceover_end_ms"] - 100:
            raise SceneTimingError(
                "The WAV ends before the final SRT word cue."
            )
        _set_display_range(
            last_scene,
            last_scene["start_time_ms"],
            max(audio_duration_ms, last_scene["voiceover_end_ms"]),
        )

    merged = _merge_short_scenes(aligned, minimum_scene_ms)
    for index, scene in enumerate(merged, start=1):
        scene["scene_id"] = f"S{index:03d}"
    return merged


def _parse_word_srt(srt_text: str) -> list[dict[str, Any]]:
    if not isinstance(srt_text, str) or not srt_text.strip():
        raise SceneTimingError("The saved SRT is empty.")

    cues: list[dict[str, Any]] = []
    previous_end_ms = -1
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    for block_index, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3 or not lines[0].isdigit():
            raise SceneTimingError(
                f"SRT block {block_index} is malformed or missing its cue number."
            )
        match = _SRT_TIME_RE.fullmatch(lines[1])
        if match is None:
            raise SceneTimingError(
                f"SRT block {block_index} has an invalid timestamp range."
            )
        start_ms = _timestamp_ms(match.group("start"), block_index)
        end_ms = _timestamp_ms(match.group("end"), block_index)
        if end_ms < start_ms:
            raise SceneTimingError(
                f"SRT block {block_index} has a non-positive time range."
            )
        if start_ms < previous_end_ms:
            raise SceneTimingError(
                f"SRT block {block_index} overlaps or precedes the previous word."
            )

        caption = " ".join(lines[2:])
        caption = re.sub(r"<[^>]*>", " ", caption)
        caption = re.sub(r"\{\\[^}]*\}", " ", caption)
        words = _words(html.unescape(caption))
        if len(words) != 1:
            raise SceneTimingError(
                f"SRT block {block_index} must contain exactly one word for "
                "word-level scene timing."
            )
        cues.append(
            {"word": words[0], "start_ms": start_ms, "end_ms": end_ms}
        )
        previous_end_ms = end_ms

    if not cues:
        raise SceneTimingError("The SRT contains no word-level cues.")
    return cues


def _timestamp_ms(value: str, block_index: int) -> int:
    hours, minutes, remainder = value.split(":")
    seconds, milliseconds = remainder.split(",")
    minute_value = int(minutes)
    second_value = int(seconds)
    if minute_value >= 60 or second_value >= 60:
        raise SceneTimingError(
            f"SRT block {block_index} has an out-of-range timestamp."
        )
    return (
        ((int(hours) * 60 + minute_value) * 60 + second_value) * 1000
        + int(milliseconds)
    )


def wav_duration_ms(path: str) -> int:
    try:
        with wave.open(path, "rb") as wav_file:
            if wav_file.getframerate() < 1 or wav_file.getnframes() < 1:
                raise SceneTimingError("The saved TTS WAV contains no audio frames.")
            return round(wav_file.getnframes() * 1000 / wav_file.getframerate())
    except (wave.Error, EOFError, OSError) as exc:
        raise SceneTimingError("The saved TTS WAV is corrupt or unreadable.") from exc


def _words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).replace("’", "'")
    return [word.casefold() for word in _WORD_RE.findall(normalized)]


def _require_matching_words(
    expected: list[str],
    actual: list[str],
    context: str,
    *,
    offset: int = 0,
) -> None:
    if len(expected) != len(actual):
        raise SceneTimingError(
            f"{context} has different word counts ({len(expected)} and "
            f"{len(actual)})."
        )
    for index, (expected_word, actual_word) in enumerate(
        zip(expected, actual), start=1
    ):
        if expected_word != actual_word:
            raise SceneTimingError(
                f"{context} differs at word {offset + index}: expected "
                f"{expected_word!r}, found {actual_word!r}."
            )


def _set_display_range(
    scene: dict[str, Any], start_ms: int, end_ms: int
) -> None:
    scene["start_time_ms"] = start_ms
    scene["end_time_ms"] = end_ms
    scene["duration_ms"] = end_ms - start_ms
    scene["start_time_seconds"] = start_ms / 1000
    scene["end_time_seconds"] = end_ms / 1000
    scene["duration_seconds"] = (end_ms - start_ms) / 1000


def _merge_short_scenes(
    scenes: list[dict[str, Any]], minimum_scene_ms: int
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    for scene in scenes:
        if pending is not None:
            pending = _merge_scene_pair(pending, scene)
            if pending["duration_ms"] >= minimum_scene_ms:
                merged.append(pending)
                pending = None
            continue

        if scene["duration_ms"] >= minimum_scene_ms:
            merged.append(dict(scene))
        elif merged:
            merged[-1] = _merge_scene_pair(merged[-1], scene)
        else:
            pending = dict(scene)

    if pending is not None:
        if not merged:
            raise SceneTimingError(
                "The full narration has no adjacent scene to absorb its only "
                "scene shorter than 3 seconds."
            )
        merged[-1] = _merge_scene_pair(merged[-1], pending)
    return merged


def _merge_scene_pair(
    earlier: dict[str, Any], later: dict[str, Any]
) -> dict[str, Any]:
    combined = dict(earlier)
    combined["text"] = earlier["text"] + later["text"]
    combined["source_scene_ids"] = [
        *earlier["source_scene_ids"],
        *later["source_scene_ids"],
    ]
    combined["source_chapter_indices"] = list(
        dict.fromkeys(
            [
                *earlier.get(
                    "source_chapter_indices", [earlier["chapter_index"]]
                ),
                *later.get("source_chapter_indices", [later["chapter_index"]]),
            ]
        )
    )

    combined["source_setting_ids"] = list(
        dict.fromkeys(
            [
                *earlier.get(
                    "source_setting_ids",
                    [earlier["setting_id"]]
                    if earlier["setting_id"] is not None
                    else [],
                ),
                *later.get(
                    "source_setting_ids",
                    [later["setting_id"]]
                    if later["setting_id"] is not None
                    else [],
                ),
            ]
        )
    )
    combined["setting_id"] = (
        combined["source_setting_ids"][0]
        if len(combined["source_setting_ids"]) == 1
        else None
    )
    combined["setting_ids"] = list(combined["source_setting_ids"])
    combined["characters"] = list(
        dict.fromkeys([*earlier["characters"], *later["characters"]])
    )
    overrides = list(
        dict.fromkeys(
            value
            for value in (
                earlier["state_override"].strip(),
                later["state_override"].strip(),
            )
            if value
        )
    )
    combined["state_override"] = "; ".join(overrides)

    descriptions = [
        description.strip().rstrip(".")
        for description in (
            earlier["visual_description"],
            later["visual_description"],
        )
        if description.strip()
    ]
    if len(descriptions) == 1:
        combined["visual_description"] = descriptions[0] + "."
    else:
        combined["visual_description"] = (
            "Single still image representing both consecutive narration beats, "
            "without panels or a sequence. Primary composition: "
            + descriptions[0]
            + ". Incorporate the adjacent beat's supported subject or action "
            "as a secondary visual element where it fits naturally: "
            + descriptions[1]
            + "."
        )

    combined["voiceover_end_ms"] = later["voiceover_end_ms"]
    _set_display_range(
        combined,
        earlier["start_time_ms"],
        later["end_time_ms"],
    )
    return combined
