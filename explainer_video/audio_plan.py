from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from jsonschema import Draft202012Validator, SchemaError, ValidationError

from explainer_video.config import Settings
from explainer_video.gemma import (
    ChatReply,
    GemmaAPIError,
    GemmaClient,
    GemmaValidationError,
    parse_json_response,
)
from explainer_video.audio_project import (
    AudioProjectInputError,
    build_audio_messages as build_messages,
    load_project_audio_input,
    validate_audio_input,
)
from explainer_video.audio_transitions import (
    AudioTransitionCatalog,
    load_audio_transition_catalog,
    validate_audio_transition_ids,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_PATH = ROOT / "proposed audio prompt.txt"
DEFAULT_FIXTURE_PATH = ROOT / "tests" / "fixtures" / "audio_prompt_smoke.json"
SCHEMA_HEADING = "FORMAL JSON SCHEMA (Draft 2020-12)"
EXAMPLE_ANSWER_MARKER = "Example answer:\n"
EXAMPLE_END_MARKER = "\n\nReturn only one JSON object"


class AudioPlanError(ValueError):
    """Raised when the audio prompt or generated plan is invalid."""


AudioPromptTestError = AudioPlanError


@dataclass(frozen=True)
class AudioPromptAssets:
    prompt_text: str
    schema: dict[str, Any]
    example_answer: dict[str, Any]
    transition_catalog: AudioTransitionCatalog


class AudioCompletionClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema_name: str,
        schema: dict[str, Any],
        temperature: float | None = None,
    ) -> ChatReply: ...


def load_prompt_assets(path: Path = DEFAULT_PROMPT_PATH) -> AudioPromptAssets:
    text = path.read_text(encoding="utf-8")
    transition_catalog = load_audio_transition_catalog()
    heading_index = text.find(SCHEMA_HEADING)
    if heading_index < 0:
        raise AudioPromptTestError(f"Formal JSON Schema heading not found in {path}.")

    fence_start = text.find("```json", heading_index)
    if fence_start < 0:
        raise AudioPromptTestError(f"JSON code fence not found after schema heading in {path}.")
    schema_start = fence_start + len("```json")
    schema_end = text.find("```", schema_start)
    if schema_end < 0:
        raise AudioPromptTestError(f"Unclosed JSON Schema code fence in {path}.")
    schema = json.loads(text[schema_start:schema_end].strip())
    if not isinstance(schema, dict):
        raise AudioPromptTestError("The embedded JSON Schema must be an object.")
    Draft202012Validator.check_schema(schema)

    answer_start = text.find(EXAMPLE_ANSWER_MARKER)
    if answer_start < 0:
        raise AudioPromptTestError(f"Embedded example answer not found in {path}.")
    answer_start += len(EXAMPLE_ANSWER_MARKER)
    answer_end = text.find(EXAMPLE_END_MARKER, answer_start)
    if answer_end < 0:
        raise AudioPromptTestError(f"Embedded example answer terminator not found in {path}.")
    example_answer = json.loads(text[answer_start:answer_end].strip())
    if not isinstance(example_answer, dict):
        raise AudioPromptTestError("The embedded example answer must be a JSON object.")
    try:
        Draft202012Validator(schema).validate(example_answer)
    except ValidationError as exc:
        raise AudioPromptTestError(
            f"Embedded example does not conform to the JSON Schema: {exc.message}"
        ) from exc

    return AudioPromptAssets(
        prompt_text=text.strip(),
        schema=schema,
        example_answer=example_answer,
        transition_catalog=transition_catalog,
    )


def load_smoke_fixture(path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AudioPromptTestError(f"Smoke fixture is not valid JSON: {path}") from exc
    try:
        return validate_audio_input(fixture)
    except AudioProjectInputError as exc:
        raise AudioPromptTestError(str(exc)) from exc


def validate_audio_plan(
    plan: dict[str, Any],
    *,
    schema: dict[str, Any],
    fixture: dict[str, Any],
    transition_catalog: AudioTransitionCatalog | None = None,
) -> None:
    try:
        Draft202012Validator(schema).validate(plan)
    except ValidationError as exc:
        path = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise AudioPromptTestError(
            f"JSON Schema violation at {path}: {exc.message}"
        ) from exc
    if transition_catalog is None:
        transition_catalog = load_audio_transition_catalog()
    try:
        validate_audio_transition_ids(plan, transition_catalog)
    except ValueError as exc:
        raise AudioPromptTestError(str(exc)) from exc

    expected_scope = fixture["request_scope"]
    if expected_scope == "WHOLE PROJECT":
        expected_plan_scope = ("whole_project", None)
    else:
        match = re.fullmatch(r"CHAPTER (\d+) OF (\d+)", expected_scope)
        if match is None:
            raise AudioPromptTestError(
                "Smoke fixture request_scope must be WHOLE PROJECT or CHAPTER n OF N."
            )
        expected_plan_scope = ("chapter", int(match.group(1)))
    actual_plan_scope = (
        plan["plan_scope"]["scope"],
        plan["plan_scope"]["chapter_index"],
    )
    if actual_plan_scope != expected_plan_scope:
        raise AudioPromptTestError(
            f"plan_scope is {actual_plan_scope!r}; expected {expected_plan_scope!r}."
        )

    scenes = fixture["scenes"]
    scene_index = {scene["scene_id"]: index for index, scene in enumerate(scenes)}
    scene_by_id = {scene["scene_id"]: scene for scene in scenes}
    for collection, key, label in (
        (plan["music_sections"], "section_id", "Music section"),
        (plan["ambience_beds"], "ambience_id", "Ambience bed"),
        (plan["sound_effects"], "effect_id", "Sound effect"),
    ):
        identifiers = [item[key] for item in collection]
        if len(identifiers) != len(set(identifiers)):
            raise AudioPromptTestError(f"{label} IDs must be unique.")

    def check_range(item: dict[str, Any], label: str) -> tuple[int, int]:
        start_id = item["start_scene_id"]
        end_id = item["end_scene_id"]
        if start_id not in scene_index or end_id not in scene_index:
            raise AudioPromptTestError(
                f"{label} references a scene outside the supplied input."
            )
        start = scene_index[start_id]
        end = scene_index[end_id]
        if start > end:
            raise AudioPromptTestError(f"{label} ends before it starts.")
        return start, end

    previous_music_end = -1
    previous_music_start = -1
    music_sections = plan["music_sections"]
    for section_index, section in enumerate(music_sections):
        start, end = check_range(section, "Music section")
        if start <= previous_music_start or start <= previous_music_end:
            raise AudioPromptTestError(
                "Music sections must be ordered by start scene and must not overlap."
            )
        if section["transition_in"] == "crossfade" and (
            section_index == 0 or start != previous_music_end + 1
        ):
            raise AudioPromptTestError(
                "A music section may crossfade in only after the previous section."
            )
        if section["transition_out"] == "crossfade":
            if section_index + 1 == len(music_sections):
                raise AudioPromptTestError(
                    "The final music section cannot crossfade out without a next section."
                )
            next_start = scene_index.get(music_sections[section_index + 1]["start_scene_id"])
            if next_start != end + 1:
                raise AudioPromptTestError(
                    "Music may crossfade out only when the next section starts at the next scene."
                )
        previous_music_start = start
        previous_music_end = end
    _validate_transition_pairs(music_sections, scene_index, "Music section")

    previous_ambience_start = -1
    previous_ambience_end = -1
    previous_bed: dict[str, Any] | None = None
    for bed in plan["ambience_beds"]:
        start, end = check_range(bed, "Ambience bed")
        if start < previous_ambience_start or start <= previous_ambience_end:
            raise AudioPromptTestError(
                "Ambience beds must be ordered and must not overlap."
            )
        if (
            previous_bed is not None
            and start == previous_ambience_end + 1
            and (previous_bed["transition_out"], bed["transition_in"])
            not in {("crossfade", "crossfade"), ("cut", "cut")}
        ):
            raise AudioPromptTestError(
                "Adjacent ambience beds must use a matched crossfade or cut at their shared boundary."
            )
        previous_ambience_start = start
        previous_ambience_end = end
        previous_bed = bed
        covered_scenes = scenes[start : end + 1]
        _validate_evidence(bed, [scene["voiceover"] for scene in covered_scenes], "ambience bed")
        if bed["anchor"]["type"] == "phrase":
            _validate_phrase_anchor(
                bed["anchor"]["phrase"],
                scenes[start]["voiceover"],
                f"Ambience bed {bed['ambience_id']}",
            )
    _validate_transition_pairs(plan["ambience_beds"], scene_index, "Ambience bed")

    seen_transition_boundaries: set[tuple[str, str]] = set()
    previous_transition_boundary = -1
    for cue in plan["scene_transition_cues"]:
        from_scene_id = cue["from_scene_id"]
        to_scene_id = cue["to_scene_id"]
        if from_scene_id not in scene_index or to_scene_id not in scene_index:
            raise AudioPromptTestError(
                "Scene transition cue references a scene outside the supplied input."
            )
        from_index = scene_index[from_scene_id]
        to_index = scene_index[to_scene_id]
        if to_index != from_index + 1:
            raise AudioPromptTestError(
                "Scene transition cues must connect consecutive scenes in story order."
            )
        boundary = (from_scene_id, to_scene_id)
        if boundary in seen_transition_boundaries:
            raise AudioPromptTestError(
                "Only one scene transition cue is allowed per scene boundary."
            )
        if from_index < previous_transition_boundary:
            raise AudioPromptTestError(
                "Scene transition cues must be ordered by scene boundary."
            )
        seen_transition_boundaries.add(boundary)
        previous_transition_boundary = from_index
        neighboring_scenes = [scenes[from_index], scenes[to_index]]
        _validate_evidence(
            cue,
            [scene["voiceover"] for scene in neighboring_scenes],
            "scene transition cue",
        )
        visual_detail = cue["visual_detail"]
        if visual_detail is not None and not any(
            visual_detail in scene["visual"] for scene in neighboring_scenes
        ):
            raise AudioPromptTestError(
                "Scene transition cue visual_detail is not copied from either neighboring scene."
            )

    previous_effect_key = (-1, -1)
    for effect in plan["sound_effects"]:
        scene_id = effect["scene_id"]
        if scene_id not in scene_by_id:
            raise AudioPromptTestError(
                f"Sound effect {effect['effect_id']} references unknown scene {scene_id!r}."
            )
        scene = scene_by_id[scene_id]
        anchor = effect["anchor"]
        phrase_position = 0
        if anchor["type"] == "phrase":
            phrase_position = _validate_phrase_anchor(
                anchor["phrase"],
                scene["voiceover"],
                f"Sound effect {effect['effect_id']}",
            ) + len(anchor["phrase"])
        elif anchor["type"] == "scene_end":
            phrase_position = len(scene["voiceover"])
        sort_key = (scene_index[scene_id], phrase_position)
        if sort_key < previous_effect_key:
            raise AudioPromptTestError(
                "Sound effects must be ordered by scene and narration order."
            )
        previous_effect_key = sort_key
        _validate_evidence(effect, [scene["voiceover"]], "sound effect")


def _validate_evidence(item: dict[str, Any], voiceovers: list[str], label: str) -> None:
    evidence = item["narration_evidence"]
    if evidence is not None and not any(evidence in voiceover for voiceover in voiceovers):
        raise AudioPromptTestError(
            f"{label.capitalize()} narration_evidence is not copied from the supplied voiceover."
        )


def _validate_transition_pairs(
    cues: list[dict[str, Any]],
    scene_index: dict[str, int],
    label: str,
) -> None:
    for index, cue in enumerate(cues):
        start = scene_index[cue["start_scene_id"]]
        end = scene_index[cue["end_scene_id"]]
        transition_in = cue["transition_in"]
        transition_out = cue["transition_out"]
        if transition_in in {"crossfade", "cut"}:
            if (
                index == 0
                or start != scene_index[cues[index - 1]["end_scene_id"]] + 1
                or cues[index - 1]["transition_out"] != transition_in
            ):
                raise AudioPromptTestError(
                    f"{label} {transition_in} in must match the preceding cue at an adjacent boundary."
                )
        if transition_out in {"crossfade", "cut"}:
            if (
                index + 1 == len(cues)
                or scene_index[cues[index + 1]["start_scene_id"]] != end + 1
                or cues[index + 1]["transition_in"] != transition_out
            ):
                raise AudioPromptTestError(
                    f"{label} {transition_out} out must match the following cue at an adjacent boundary."
                )


def _validate_phrase_anchor(phrase: str, voiceover: str, label: str) -> int:
    if not 1 <= len(phrase.split()) <= 8 or not phrase[0].isalnum() or not phrase[-1].isalnum():
        raise AudioPromptTestError(
            f"{label} phrase anchor must be 1 to 8 words without edge punctuation."
        )
    position = voiceover.find(phrase)
    if position < 0 or voiceover.count(phrase) != 1:
        raise AudioPromptTestError(
            f"{label} phrase anchor must occur exactly once in that scene's voiceover."
        )
    return position


def run_audio_smoke_test(
    client: AudioCompletionClient,
    assets: AudioPromptAssets,
    fixture: dict[str, Any],
    *,
    on_response: Callable[[ChatReply], None] | None = None,
) -> dict[str, Any]:
    reply = client.complete(
        build_messages(
            assets.prompt_text,
            fixture,
            transition_catalog=assets.transition_catalog,
        ),
        schema_name="audio_plan_smoke_test",
        schema=assets.schema,
        temperature=0.3,
    )
    if on_response is not None:
        on_response(reply)
    if reply.finish_reason in {"length", "repetition"}:
        raise AudioPromptTestError(
            f"Gemma response ended early (finish_reason={reply.finish_reason})."
        )
    plan = parse_json_response(reply.content)
    validate_audio_plan(
        plan,
        schema=assets.schema,
        fixture=fixture,
        transition_catalog=assets.transition_catalog,
    )
    return plan


def save_audio_response(response: str, directory: Path) -> Path:
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r"audio_script_validation_(\d+)\.txt$")
    existing_numbers = (
        int(match.group(1))
        for path in directory.iterdir()
        if (match := pattern.fullmatch(path.name)) is not None
    )
    number = max(existing_numbers, default=0) + 1
    while True:
        path = directory / f"audio_script_validation_{number}.txt"
        try:
            with path.open("x", encoding="utf-8", newline="") as output:
                output.write(response)
            return path
        except FileExistsError:
            number += 1


def save_audio_plan(plan: dict[str, Any], path: Path, *, overwrite: bool = False) -> Path:
    path = path.expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(f"Audio plan already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        json.dump(plan, temporary_file, ensure_ascii=False, indent=2)
        temporary_file.write("\n")
    try:
        if path.exists() and not overwrite:
            raise FileExistsError(f"Audio plan already exists: {path}")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the proposed audio prompt with a fixture or the complete saved project."
        )
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send the selected fixture or complete project to Gemma.",
    )
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_PATH)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--project",
        help="Build one WHOLE PROJECT request from a saved Gemma project ID.",
    )
    input_group.add_argument("--fixture-file", type=Path)
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Save a validated live plan as JSON for the separate audio-library test.",
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Replace the existing output plan file.",
    )
    args = parser.parse_args(argv)

    try:
        assets = load_prompt_assets(args.prompt_file)
        settings = None
        project_input = None
        if args.project:
            settings = Settings.from_env()
            project_input = load_project_audio_input(settings, args.project)
            fixture = project_input.fixture
        else:
            fixture = load_smoke_fixture(args.fixture_file or DEFAULT_FIXTURE_PATH)
        messages = build_messages(
            assets.prompt_text,
            fixture,
            transition_catalog=assets.transition_catalog,
        )
        if not args.live:
            print("PASS: prompt schema and embedded example validate.")
            if project_input is None:
                print(f"Prepared a {len(fixture['scenes'])}-scene fixture.")
            else:
                print(
                    f"Prepared project {project_input.project_id}: "
                    f"{project_input.scene_count} scenes, "
                    f"{project_input.narration_word_count} narration words, "
                    f"{project_input.timeline_duration_ms / 1000:.1f} seconds."
                )
            print(f"Complete user message: {len(messages[1]['content'])} characters.")
            print(f"System prompt: {len(messages[0]['content'])} characters.")
            print("No API request was sent. Add --live to run the Gemma test.")
            return 0

        if settings is None:
            settings = Settings.from_env()
        if args.output_file is not None:
            response_directory = args.output_file.parent
        elif args.project:
            response_directory = settings.gemma_projects_dir / args.project / "10_audio"
        else:
            response_directory = ROOT / "workspace" / "audio_prompt_responses"

        def save_response(reply: ChatReply) -> None:
            response_path = save_audio_response(reply.content, response_directory)
            print(f"Raw Gemma response saved to {response_path}.", file=sys.stderr)

        plan = run_audio_smoke_test(
            GemmaClient(settings),
            assets,
            fixture,
            on_response=save_response,
        )
        if args.output_file is not None:
            output_path = save_audio_plan(
                plan,
                args.output_file,
                overwrite=args.overwrite_output,
            )
            print(f"Validated audio plan saved to {output_path}.", file=sys.stderr)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    except (
        AudioPromptTestError,
        GemmaAPIError,
        GemmaValidationError,
        OSError,
        SchemaError,
        ValueError,
    ) as exc:
        print(f"Audio prompt test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
