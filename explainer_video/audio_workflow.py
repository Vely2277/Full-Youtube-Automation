from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Protocol

from jsonschema import Draft202012Validator, SchemaError, ValidationError

from explainer_video.audio_plan import (
    load_prompt_assets,
    save_audio_plan,
    save_audio_response,
    validate_audio_plan,
)
from explainer_video.audio_project import (
    AudioProject,
    build_audio_messages,
    build_project_audio_input,
)
from explainer_video.audio_transitions import AudioTransitionCatalog
from explainer_video.gemma import (
    ChatReply,
    GemmaValidationError,
    parse_json_response,
)


ROOT = Path(__file__).resolve().parents[1]
AUDIO_PLAN_PATH = Path("10_audio") / "audio_plan.json"
AUDIO_REVIEW_CONTEXT_PATH = Path("10_audio") / "audio_review_context.json"
AUDIO_SOUNDS_PATH = Path("10_audio") / "sounds"
ASSIGNMENTS_FILENAME = "audio_assignments.json"
DEFAULT_REVIEW_PROMPT_PATH = ROOT / "prompt rechecking voice over output.txt"
REVIEW_RESPONSE_PATTERN = re.compile(r"audio_review_validation_(\d+)\.txt$")
MAX_REVIEW_GENERATION_TOKENS = 20_000
REVIEW_TEMPERATURE = 0.2
_COLLECTION_KEYS = {
    "music_sections": "section_id",
    "ambience_beds": "ambience_id",
    "sound_effects": "effect_id",
}
_STABLE_ID_FIELDS = {
    "music_sections": "section_id",
    "ambience_beds": "ambience_id",
    "sound_effects": "effect_id",
    "scene_transition_cues": "from_scene_id",
}
_NON_MATCH_VERDICTS = {"mismatch", "unsupported", "vague"}
_VERDICTS = {"match", "mismatch", "unsupported", "vague", "uncertain"}


class AudioWorkflowClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema_name: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatReply: ...


class AudioReviewError(ValueError):
    """Raised when an audio review cannot be safely verified or applied."""


def plan_project_audio(
    project: AudioProject,
    client: AudioWorkflowClient,
    *,
    overwrite: bool = False,
) -> Path:
    plan_path = project.path / AUDIO_PLAN_PATH
    if plan_path.exists() and not overwrite:
        raise FileExistsError(f"Audio plan already exists: {plan_path}")

    project_input = build_project_audio_input(project)
    prompt_assets = load_prompt_assets()
    messages = build_audio_messages(
        prompt_assets.prompt_text,
        project_input.fixture,
        transition_catalog=prompt_assets.transition_catalog,
    )
    reply = client.complete(
        messages,
        schema_name="gemma_whole_project_audio_plan",
        schema=prompt_assets.schema,
        temperature=0.3,
    )
    save_audio_response(reply.content, plan_path.parent)
    if reply.finish_reason in {"length", "repetition"}:
        raise GemmaValidationError(
            "Audio plan response ended early "
            f"(finish_reason={reply.finish_reason}); raw response was saved."
        )

    plan = parse_json_response(reply.content)
    validate_audio_plan(
        plan,
        schema=prompt_assets.schema,
        fixture=project_input.fixture,
        transition_catalog=prompt_assets.transition_catalog,
    )
    return save_audio_plan(plan, plan_path, overwrite=overwrite)


def review_project_audio(
    project: AudioProject,
    client: AudioWorkflowClient,
) -> dict[str, Any]:
    project_input = build_project_audio_input(project)
    plan_path = project.path / AUDIO_PLAN_PATH
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"Validated project audio plan is missing: {plan_path}. Run plan-audio first."
        )
    plan_bytes = plan_path.read_bytes()
    try:
        plan = json.loads(plan_bytes)
    except json.JSONDecodeError as exc:
        raise AudioReviewError(f"Saved audio plan is invalid JSON: {plan_path}") from exc
    if not isinstance(plan, dict):
        raise AudioReviewError("Saved audio plan must be a JSON object.")

    prompt_assets = load_prompt_assets()
    validate_audio_plan(
        plan,
        schema=prompt_assets.schema,
        fixture=project_input.fixture,
        transition_catalog=prompt_assets.transition_catalog,
    )
    review_prompt, review_schema = _load_review_prompt()
    plan_ref = hashlib.sha256(plan_bytes).hexdigest()
    context_path = project.path / AUDIO_REVIEW_CONTEXT_PATH
    context = _load_review_context(context_path)
    prior_context = _format_prior_context(context)
    project_source = _build_project_source(project, project_input.fixture)
    planning_messages = build_audio_messages(
        prompt_assets.prompt_text,
        project_input.fixture,
        transition_catalog=prompt_assets.transition_catalog,
    )
    review_input = _build_review_input(
        review_prompt=review_prompt,
        plan_ref=plan_ref,
        project_source=project_source,
        plan=plan,
        plan_schema=prompt_assets.schema,
        transition_catalog=prompt_assets.transition_catalog,
        prior_context=prior_context,
    )
    messages = [
        planning_messages[0],
        planning_messages[1],
        {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False, indent=2)},
        {"role": "user", "content": review_input},
    ]
    sources = _source_catalog(
        project=project,
        fixture=project_input.fixture,
        plan=plan,
        transition_catalog=prompt_assets.transition_catalog,
        prior_context=prior_context,
    )
    review: dict[str, Any] | None = None
    response_path: Path | None = None
    reply: ChatReply | None = None
    for attempt in range(2):
        reply = client.complete(
            messages,
            schema_name="gemma_audio_plan_review",
            schema=review_schema,
            temperature=REVIEW_TEMPERATURE,
            max_tokens=MAX_REVIEW_GENERATION_TOKENS,
        )
        response_path = _save_review_response(reply.content, context_path.parent)
        try:
            if reply.finish_reason in {"length", "repetition"}:
                raise GemmaValidationError(
                    "Audio review response ended early "
                    f"(finish_reason={reply.finish_reason})."
                )
            parsed = parse_json_response(reply.content)
            _validate_review_schema(review_schema, parsed)
            _validate_review_response(
                parsed,
                plan=plan,
                scenes=project_input.fixture["scenes"],
                sources=sources,
                plan_ref=plan_ref,
            )
            review = parsed
            break
        except (AudioReviewError, GemmaValidationError) as exc:
            if attempt == 1:
                raise
            messages.extend(
                [
                    {"role": "assistant", "content": reply.content},
                    {
                        "role": "user",
                        "content": (
                            "Python rejected your previous review response: "
                            f"{exc}\nRecheck the supplied source and plan, correct "
                            "the validation failure, and return one complete JSON "
                            "object matching the review schema. Do not omit any "
                            "scene, item, or plan-field audit."
                        ),
                    },
                ]
            )
    if review is None or response_path is None or reply is None:
        raise AudioReviewError("Audio review ended without a validated response.")

    if review["review_status"] == "changes_proposed":
        reviewed_plan = _apply_review_changes(
            plan,
            review["changes"],
            scenes=project_input.fixture["scenes"],
        )
        validate_audio_plan(
            reviewed_plan,
            schema=prompt_assets.schema,
            fixture=project_input.fixture,
            transition_catalog=prompt_assets.transition_catalog,
        )
        save_audio_plan(reviewed_plan, plan_path, overwrite=True)

    result_plan_hash = _sha256_file(plan_path)
    _append_review_context(
        context_path,
        context,
        {
            "plan_ref": plan_ref,
            "result_plan_sha256": result_plan_hash,
            "review_status": review["review_status"],
            "review_input": review_input,
            "assistant_response": reply.content,
        },
        result_plan_sha256=result_plan_hash,
        review_status=review["review_status"],
    )
    return {
        "review_status": review["review_status"],
        "changes_applied": len(review["changes"]),
        "audio_plan_path": str(plan_path),
        "raw_response_path": str(response_path),
        "review_context_path": str(context_path),
    }


def get_audio_status(
    project: AudioProject,
    *,
    project_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan_path = project.path / AUDIO_PLAN_PATH
    context_path = project.path / AUDIO_REVIEW_CONTEXT_PATH
    plan_ready = plan_path.is_file()
    plan_hash = _sha256_file(plan_path) if plan_ready else None
    review_context = _load_review_context(context_path)
    review_ready = bool(
        plan_ready
        and review_context.get("review_status") in {"no_changes", "changes_proposed"}
        and review_context.get("result_plan_sha256") == plan_hash
    )
    assets_ready = (
        _audio_assignments_ready(project, plan_hash)
        if plan_ready and review_ready and plan_hash is not None
        else False
    )
    status = project.status() if project_status is None else project_status
    inputs_ready = all(
        status.get(key) is True
        for key in (
            "tts_audio_ready",
            "scene_timing_ready",
            "scene_visuals_ready",
            "image_prompts_ready",
        )
    )
    if not inputs_ready:
        next_stage = "not-ready"
    elif not plan_ready:
        next_stage = "plan-audio"
    elif not review_ready:
        next_stage = "review-audio"
    elif not assets_ready:
        next_stage = "search-download-audio"
    else:
        next_stage = "complete"
    return {
        "audio_plan_ready": plan_ready,
        "audio_review_ready": review_ready,
        "audio_assets_ready": assets_ready,
        "audio_next_stage": next_stage,
    }


def _audio_assignments_ready(project: AudioProject, plan_hash: str) -> bool:
    plan_path = project.path / AUDIO_PLAN_PATH
    assignment_path = project.path / AUDIO_SOUNDS_PATH / ASSIGNMENTS_FILENAME
    if not assignment_path.is_file():
        return False
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        assignments = json.loads(assignment_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AudioReviewError("Saved audio plan or assignments are invalid JSON.") from exc
    if not isinstance(assignments, dict):
        raise AudioReviewError("Saved audio assignments must be a JSON object.")
    if (
        assignments.get("schema_version") != 1
        or assignments.get("plan_sha256") != plan_hash
        or assignments.get("missing_cues") != []
        or not isinstance(assignments.get("assignments"), list)
    ):
        return False
    expected_keys = set()
    for collection, key_field, cue_type in (
        ("music_sections", "section_id", "music"),
        ("ambience_beds", "ambience_id", "ambience"),
        ("sound_effects", "effect_id", "effect"),
    ):
        expected_keys.update(
            f"{cue_type}:{item[key_field]}" for item in plan[collection]
        )
    expected_keys.update(
        f"transition:{item['from_scene_id']}>{item['to_scene_id']}"
        for item in plan["scene_transition_cues"]
    )
    found_keys = set()
    sounds_root = (project.path / AUDIO_SOUNDS_PATH).resolve()
    for assignment in assignments["assignments"]:
        if not isinstance(assignment, dict):
            return False
        cue_type = assignment.get("cue_type")
        cue_key = assignment.get("cue_key")
        stable_key = (
            f"transition:{cue_key}"
            if cue_type == "transition"
            else f"{cue_type}:{cue_key}"
        )
        if stable_key in found_keys or stable_key not in expected_keys:
            return False
        if assignment.get("license_basis") != "cc0":
            return False
        relative = assignment.get("asset_path")
        digest = assignment.get("sha256")
        if not isinstance(relative, str) or not isinstance(digest, str):
            return False
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            return False
        asset_path = (sounds_root / relative_path).resolve()
        try:
            asset_path.relative_to(sounds_root)
        except ValueError:
            return False
        if not asset_path.is_file() or _sha256_file(asset_path) != digest:
            return False
        found_keys.add(stable_key)
    return found_keys == expected_keys


def _load_review_prompt() -> tuple[str, dict[str, Any]]:
    text = DEFAULT_REVIEW_PROMPT_PATH.read_text(encoding="utf-8")
    heading = "FORMAL OUTPUT JSON SCHEMA (Draft 2020-12)"
    start = text.find(heading)
    if start < 0:
        raise AudioReviewError(f"Review JSON Schema heading not found in {DEFAULT_REVIEW_PROMPT_PATH}.")
    fence_start = text.find("```json", start)
    if fence_start < 0:
        raise AudioReviewError(f"Review JSON Schema code fence not found in {DEFAULT_REVIEW_PROMPT_PATH}.")
    schema_start = fence_start + len("```json")
    schema_end = text.find("```", schema_start)
    if schema_end < 0:
        raise AudioReviewError(f"Review JSON Schema code fence is unclosed in {DEFAULT_REVIEW_PROMPT_PATH}.")
    try:
        schema = json.loads(text[schema_start:schema_end].strip())
        if not isinstance(schema, dict):
            raise AudioReviewError("Embedded review JSON Schema must be an object.")
        Draft202012Validator.check_schema(schema)
    except (json.JSONDecodeError, SchemaError) as exc:
        raise AudioReviewError(f"Embedded review JSON Schema is invalid: {exc}") from exc
    return text.strip(), schema


def _build_project_source(project: AudioProject, fixture: dict[str, Any]) -> str:
    story_path = project.path / "01_story.md"
    chapters_path = project.path / "03_chapters.json"
    if not story_path.is_file() or not chapters_path.is_file():
        raise AudioReviewError("Validated story and chapter source files are required for review.")
    story = story_path.read_text(encoding="utf-8")
    chapters = chapters_path.read_text(encoding="utf-8")
    lines = [
        f"PROJECT TITLE: {fixture['title']}",
        "PROJECT SOUND BRIEF:",
        fixture["sound_brief"],
        "STORY:",
        story,
        "CHAPTERS:",
        chapters,
        "SCENES IN SOURCE ORDER:",
    ]
    for scene in fixture["scenes"]:
        lines.extend(
            [
                f"[{scene['scene_id']}]",
                f"VOICEOVER: {scene['voiceover']}",
                f"VISUAL: {scene['visual']}",
            ]
        )
    return "\n".join(lines)


def _build_review_input(
    *,
    review_prompt: str,
    plan_ref: str,
    project_source: str,
    plan: dict[str, Any],
    plan_schema: dict[str, Any],
    transition_catalog: AudioTransitionCatalog,
    prior_context: str,
) -> str:
    blocks = [
        review_prompt,
        f'PYTHON_VALIDATION_STATUS: "PASS"',
        f"PLAN_REF: {plan_ref}",
        "PROJECT_SOURCE:",
        project_source,
        "AUDIO_PLAN_JSON:",
        json.dumps(plan, ensure_ascii=False, indent=2),
        "AUDIO_PLAN_SCHEMA:",
        json.dumps(plan_schema, ensure_ascii=False, indent=2),
        "TRANSITION_CATALOG:",
        transition_catalog.text,
        "ASSET_SEARCH_RESULTS: none",
        "PRIOR_REVIEW_CONTEXT:",
        prior_context or "none",
    ]
    return "\n\n".join(blocks)


def _source_catalog(
    *,
    project: AudioProject,
    fixture: dict[str, Any],
    plan: dict[str, Any],
    transition_catalog: AudioTransitionCatalog,
    prior_context: str,
) -> dict[str, Any]:
    scenes = {scene["scene_id"]: scene for scene in fixture["scenes"]}
    return {
        "scenes": scenes,
        "story": (project.path / "01_story.md").read_text(encoding="utf-8"),
        "chapter": (project.path / "03_chapters.json").read_text(encoding="utf-8"),
        "sound_brief": fixture["sound_brief"],
        "audio_plan": json.dumps(plan, ensure_ascii=False),
        "transition_catalog": transition_catalog.text,
        "asset_search_result": "",
        "prior_review_context": prior_context,
    }


def _validate_review_schema(schema: dict[str, Any], review: Any) -> None:
    try:
        Draft202012Validator(schema).validate(review)
    except ValidationError as exc:
        path = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise GemmaValidationError(
            f"Audio review JSON Schema violation at {path}: {exc.message}"
        ) from exc


def _validate_review_response(
    review: dict[str, Any],
    *,
    plan: dict[str, Any],
    scenes: list[dict[str, Any]],
    sources: dict[str, Any],
    plan_ref: str,
) -> None:
    scene_ids = [scene["scene_id"] for scene in scenes]
    if review["plan_ref"] != plan_ref:
        raise AudioReviewError("Review plan_ref does not identify the submitted plan.")
    if review["review_status"] == "blocked":
        return
    if review["scenes_reviewed"] != scene_ids:
        raise AudioReviewError("Review scenes_reviewed must exactly match project scene order.")

    expected_items = _expected_items(plan, scene_ids)
    audits: dict[tuple[str, str | None], dict[str, Any]] = {}
    for audit in review["item_audit"]:
        key = (audit["collection"], audit["id"])
        if key in audits:
            raise AudioReviewError(f"Duplicate item_audit identity: {key!r}.")
        audits[key] = audit
    if set(audits) != set(expected_items):
        raise AudioReviewError("item_audit must cover every audio plan item exactly once.")

    for key, expected in expected_items.items():
        audit = audits[key]
        if audit["scene_ids"] != expected["scene_ids"]:
            raise AudioReviewError(f"Incorrect affected scene_ids for {key!r}.")
        expected_paths = _leaf_field_paths(expected["item"])
        checked_paths: set[tuple[str, ...]] = set()
        nonmatching_checks: list[dict[str, Any]] = []
        for check in audit["checks"]:
            path = tuple(check["plan_field_path"])
            if path not in expected_paths:
                raise AudioReviewError(f"Unexpected or invalid plan_field_path {path!r}.")
            if _get_path(expected["item"], path) is _MISSING:
                raise AudioReviewError(f"Unknown plan_field_path {path!r}.")
            if check["plan_text"] != _plan_text(_get_path(expected["item"], path)):
                raise AudioReviewError(
                    f"plan_text does not exactly match {key!r} field {path!r}."
                )
            checked_paths.add(path)
            _validate_source_quote(check, sources)
            if check["verdict"] not in _VERDICTS:
                raise AudioReviewError(f"Unknown audit verdict: {check['verdict']!r}.")
            if check["verdict"] in _NON_MATCH_VERDICTS:
                nonmatching_checks.append(check)
        if checked_paths != expected_paths:
            missing = sorted(expected_paths - checked_paths)
            raise AudioReviewError(
                f"item_audit for {key!r} does not cover all plan fields: {missing!r}."
            )
        if nonmatching_checks and audit["verdict"] not in _NON_MATCH_VERDICTS:
            raise AudioReviewError(
                f"Item {key!r} is not marked nonmatching despite a nonmatching check."
            )
        if audit["verdict"] in _NON_MATCH_VERDICTS and not nonmatching_checks:
            raise AudioReviewError(f"Item {key!r} has a nonmatching verdict without a finding.")
        if review["review_status"] == "no_changes":
            if audit["verdict"] in _NON_MATCH_VERDICTS or nonmatching_checks:
                raise AudioReviewError("no_changes cannot contain a nonmatching audit verdict.")

    _validate_change_ids(review["changes"])
    if review["review_status"] == "changes_proposed":
        if not review["changes"]:
            raise AudioReviewError("changes_proposed requires at least one patch.")
        _ensure_findings_patched(audits, review["changes"])
    elif review["review_status"] == "no_changes" and review["changes"]:
        raise AudioReviewError("no_changes must not contain patches.")

    for change in review["changes"]:
        for evidence in change["evidence"]:
            if evidence["quote"] == "none found":
                raise AudioReviewError("A patch must include concrete supporting evidence.")
            _validate_source_quote(
                {
                    "source": evidence["source"],
                    "source_scene_ids": evidence["scene_ids"],
                    "source_quote": evidence["quote"],
                },
                sources,
            )


def _expected_items(plan: dict[str, Any], scene_ids: list[str]) -> dict[tuple[str, str | None], dict[str, Any]]:
    index = {scene_id: position for position, scene_id in enumerate(scene_ids)}
    items: dict[tuple[str, str | None], dict[str, Any]] = {}

    def add(collection: str, identifier: str | None, item: dict[str, Any], affected: list[str]) -> None:
        key = (collection, identifier)
        if key in items:
            raise AudioReviewError(f"Audio plan has duplicate stable identity: {key!r}.")
        items[key] = {"item": item, "scene_ids": affected}

    add("music_direction", None, plan["music_direction"], scene_ids)
    for collection, key_field in _COLLECTION_KEYS.items():
        for item in plan[collection]:
            if collection == "sound_effects":
                affected = [item["scene_id"]]
            else:
                start = item["start_scene_id"]
                end = item["end_scene_id"]
                affected = scene_ids[index[start] : index[end] + 1]
            add(collection, item[key_field], item, affected)
    for item in plan["scene_transition_cues"]:
        start = item["from_scene_id"]
        end = item["to_scene_id"]
        add("scene_transition_cues", f"{start}>{end}", item, [start, end])
    return items


def _leaf_field_paths(value: Any, prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    if isinstance(value, dict) and value:
        return set().union(
            *(
                _leaf_field_paths(child, prefix + (key,))
                for key, child in value.items()
            )
        )
    if isinstance(value, list) and value:
        return set().union(
            *(
                _leaf_field_paths(child, prefix + (str(index),))
                for index, child in enumerate(value)
            )
        )
    return {prefix}


_MISSING = object()


def _get_path(value: Any, path: tuple[str, ...]) -> Any:
    current = value
    for part in path:
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return _MISSING
    return current


def _plan_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _validate_source_quote(check: dict[str, Any], sources: dict[str, Any]) -> None:
    source = check["source"]
    quote = check.get("source_quote", check.get("quote"))
    scene_ids = check.get("source_scene_ids", check.get("scene_ids", []))
    if source not in sources and source not in {"voiceover", "visual"}:
        raise AudioReviewError(f"Unknown evidence source: {source!r}.")
    if source in {"voiceover", "visual"}:
        if not scene_ids or any(scene_id not in sources["scenes"] for scene_id in scene_ids):
            raise AudioReviewError(f"{source} evidence must cite valid source scene IDs.")
        field = "voiceover" if source == "voiceover" else "visual"
        candidates = [sources["scenes"][scene_id][field] for scene_id in scene_ids]
    else:
        if scene_ids:
            raise AudioReviewError(f"Global evidence source {source!r} must use no scene IDs.")
        candidates = [sources[source]]
    if quote == "none found":
        return
    if not isinstance(quote, str) or not any(quote in candidate for candidate in candidates):
        raise AudioReviewError(f"Evidence quote is not verbatim in source {source!r}.")


def _validate_change_ids(changes: list[dict[str, Any]]) -> None:
    expected = [f"CHG-{index:03d}" for index in range(1, len(changes) + 1)]
    if [change["change_id"] for change in changes] != expected:
        raise AudioReviewError("Review change IDs must be sequential in application order.")


def _ensure_findings_patched(
    audits: dict[tuple[str, str | None], dict[str, Any]],
    changes: list[dict[str, Any]],
) -> None:
    for key, audit in audits.items():
        matching = [
            change for change in changes if _change_target_key(change["target"]) == key
        ]
        if audit["verdict"] in _NON_MATCH_VERDICTS and not matching:
            raise AudioReviewError(f"Finding for {key!r} has no corresponding patch.")
        for check in audit["checks"]:
            if check["verdict"] not in _NON_MATCH_VERDICTS:
                continue
            check_path = tuple(check["plan_field_path"])
            covered = any(
                change["operation"] == "remove_item"
                or (
                    change["operation"] == "replace_field"
                    and _is_prefix(tuple(change["field_path"]), check_path)
                )
                for change in matching
            )
            if not covered:
                raise AudioReviewError(
                    f"Finding for {key!r} field {check_path!r} has no matching patch."
                )
    for change in changes:
        if change["operation"] == "add_item":
            continue
        key = _change_target_key(change["target"])
        audit = audits.get(key)
        if audit is None:
            raise AudioReviewError(f"Patch target {key!r} has no matching audited item.")
        findings = [
            tuple(check["plan_field_path"])
            for check in audit["checks"]
            if check["verdict"] in _NON_MATCH_VERDICTS
        ]
        if change["operation"] == "remove_item":
            if audit["verdict"] not in _NON_MATCH_VERDICTS or not findings:
                raise AudioReviewError(
                    f"Item {key!r} cannot be removed without an audited finding."
                )
        elif not any(
            _is_prefix(tuple(change["field_path"]), finding)
            for finding in findings
        ):
            raise AudioReviewError(
                f"Patch for {key!r} is not supported by a nonmatching field check."
            )


def _is_prefix(prefix: tuple[str, ...], path: tuple[str, ...]) -> bool:
    return len(prefix) <= len(path) and path[: len(prefix)] == prefix


def _change_target_key(target: dict[str, Any]) -> tuple[str, str | None]:
    collection = target["collection"]
    identity = target["identity"]
    if collection == "music_direction":
        return collection, None
    if collection in _COLLECTION_KEYS:
        key_field = _COLLECTION_KEYS[collection]
        return collection, identity.get(key_field) if isinstance(identity, dict) else None
    if collection == "scene_transition_cues":
        if not isinstance(identity, dict):
            return collection, None
        return collection, f"{identity.get('from_scene_id')}>{identity.get('to_scene_id')}"
    return collection, None


def _apply_review_changes(
    original_plan: dict[str, Any],
    changes: list[dict[str, Any]],
    *,
    scenes: list[dict[str, Any]],
) -> dict[str, Any]:
    result = copy.deepcopy(original_plan)
    used_targets: set[tuple[str, str | None, tuple[str, ...]]] = set()
    for change in changes:
        collection = change["target"]["collection"]
        identity = change["target"]["identity"]
        key = _change_target_key(change["target"])
        operation = change["operation"]
        field_path = tuple(change["field_path"])
        item = _find_target(result, collection, identity)
        if operation == "add_item":
            if collection == "music_direction":
                raise AudioReviewError("music_direction cannot be added as an array item.")
            if item is not _MISSING:
                raise AudioReviewError(f"Cannot add duplicate target {key!r}.")
            replacement = change["replacement_item"]
            _validate_add_identity(collection, identity, replacement, result)
            result[collection].append(copy.deepcopy(replacement))
            continue
        if item is _MISSING:
            raise AudioReviewError(f"Patch target no longer exists: {key!r}.")
        patch_key = (collection, key[1], field_path)
        if patch_key in used_targets:
            raise AudioReviewError(f"Review targets the same field more than once: {patch_key!r}.")
        used_targets.add(patch_key)
        if operation == "remove_item":
            if collection == "music_direction":
                raise AudioReviewError("music_direction cannot be removed.")
            if not _json_equal(item, change["expected_old_value"]):
                raise AudioReviewError(f"Old-value guard failed for item {key!r}.")
            result[collection].remove(item)
            continue
        if operation != "replace_field":
            raise AudioReviewError(f"Unsupported audio patch operation: {operation!r}.")
        if not field_path:
            raise AudioReviewError("replace_field requires a non-empty field_path.")
        if (
            field_path[0] == _STABLE_ID_FIELDS.get(collection)
            or (
                collection == "scene_transition_cues"
                and field_path[0] == "to_scene_id"
            )
        ):
            raise AudioReviewError("Audio patch cannot change a stable item identity.")
        current = _get_path(item, field_path)
        if current is _MISSING or not _json_equal(current, change["expected_old_value"]):
            raise AudioReviewError(f"Old-value guard failed for {key!r} field {field_path!r}.")
        _set_path(item, field_path, copy.deepcopy(change["new_value"]))

    _sort_audio_collections(result, scenes)
    return result


def _find_target(plan: dict[str, Any], collection: str, identity: Any) -> Any:
    if collection == "music_direction":
        return plan["music_direction"] if identity is None else _MISSING
    if collection == "scene_transition_cues":
        if not isinstance(identity, dict):
            return _MISSING
        matches = [
            item
            for item in plan[collection]
            if item.get("from_scene_id") == identity.get("from_scene_id")
            and item.get("to_scene_id") == identity.get("to_scene_id")
        ]
    elif collection in _COLLECTION_KEYS and isinstance(identity, dict):
        key_field = _COLLECTION_KEYS[collection]
        matches = [item for item in plan[collection] if item.get(key_field) == identity.get(key_field)]
    else:
        return _MISSING
    return matches[0] if len(matches) == 1 else _MISSING


def _validate_add_identity(
    collection: str,
    identity: Any,
    replacement: dict[str, Any],
    plan: dict[str, Any],
) -> None:
    if collection == "scene_transition_cues":
        expected = {
            "from_scene_id": replacement.get("from_scene_id"),
            "to_scene_id": replacement.get("to_scene_id"),
        }
        if identity != expected:
            raise AudioReviewError("Added transition identity does not match the new cue.")
        existing = _find_target(plan, collection, identity)
        if existing is not _MISSING:
            raise AudioReviewError("Added transition duplicates an existing boundary.")
        return
    if collection not in _COLLECTION_KEYS or not isinstance(identity, dict):
        raise AudioReviewError(f"Cannot add an item to {collection!r}.")
    key_field = _COLLECTION_KEYS[collection]
    if identity != {key_field: replacement.get(key_field)}:
        raise AudioReviewError("Added item identity does not match its stable ID.")
    prefix = {"music_sections": "M", "ambience_beds": "A", "sound_effects": "E"}[collection]
    numbers = [
        int(match.group(1))
        for item in plan[collection]
        if isinstance(item.get(key_field), str)
        and (match := re.fullmatch(rf"{prefix}([1-9][0-9]*)", item[key_field])) is not None
    ]
    expected_id = f"{prefix}{max(numbers, default=0) + 1}"
    if replacement.get(key_field) != expected_id:
        raise AudioReviewError(
            f"Added item must use the next sequential ID {expected_id!r}."
        )


def _set_path(target: Any, path: tuple[str, ...], value: Any) -> None:
    parent = target
    for part in path[:-1]:
        if isinstance(parent, dict) and part in parent:
            parent = parent[part]
        elif isinstance(parent, list) and part.isdigit() and int(part) < len(parent):
            parent = parent[int(part)]
        else:
            raise AudioReviewError(f"Patch field path does not exist: {path!r}.")
    final = path[-1]
    if isinstance(parent, dict) and final in parent:
        parent[final] = value
    elif isinstance(parent, list) and final.isdigit() and int(final) < len(parent):
        parent[int(final)] = value
    else:
        raise AudioReviewError(f"Patch field path does not exist: {path!r}.")


def _json_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, ensure_ascii=False) == json.dumps(
        right,
        sort_keys=True,
        ensure_ascii=False,
    )


def _sort_audio_collections(plan: dict[str, Any], scenes: list[dict[str, Any]]) -> None:
    scene_index = {scene["scene_id"]: index for index, scene in enumerate(scenes)}
    plan["music_sections"].sort(
        key=lambda item: scene_index[item["start_scene_id"]]
    )
    plan["ambience_beds"].sort(
        key=lambda item: scene_index[item["start_scene_id"]]
    )
    voiceover_by_id = {scene["scene_id"]: scene["voiceover"] for scene in scenes}

    def effect_key(item: dict[str, Any]) -> tuple[int, int]:
        scene_id = item["scene_id"]
        anchor = item["anchor"]
        position = 0
        if anchor["type"] == "phrase":
            position = voiceover_by_id[scene_id].find(anchor["phrase"])
            position += len(anchor["phrase"])
        elif anchor["type"] == "scene_end":
            position = len(voiceover_by_id[scene_id])
        return scene_index[scene_id], position

    plan["sound_effects"].sort(key=effect_key)
    plan["scene_transition_cues"].sort(
        key=lambda item: scene_index[item["from_scene_id"]]
    )


def _load_review_context(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"history": []}
    try:
        context = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AudioReviewError(f"Saved audio review context is invalid JSON: {path}") from exc
    if (
        not isinstance(context, dict)
        or context.get("schema_version") != 1
        or not isinstance(context.get("history"), list)
    ):
        raise AudioReviewError(f"Saved audio review context is malformed: {path}")
    return context


def _format_prior_context(context: dict[str, Any]) -> str:
    history = context.get("history", [])
    if not history:
        return "none"
    entries = []
    for index, entry in enumerate(history[-3:], start=1):
        entries.append(
            "\n".join(
                [
                    f"PRIOR REVIEW {index}",
                    f"PLAN_REF: {entry['plan_ref']}",
                    "REVIEW REQUEST:",
                    entry["review_input"],
                    "REVIEW RESPONSE:",
                    entry["assistant_response"],
                ]
            )
        )
    return "\n\n".join(entries)


def _append_review_context(
    path: Path,
    previous: dict[str, Any],
    entry: dict[str, Any],
    *,
    result_plan_sha256: str,
    review_status: str,
) -> None:
    history = previous.get("history", [])
    history.append(entry)
    payload = {
        "schema_version": 1,
        "history": history[-3:],
        "result_plan_sha256": result_plan_sha256,
        "review_status": review_status,
    }
    _atomic_write_json(path, payload)


def _save_review_response(response: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    numbers = (
        int(match.group(1))
        for path in directory.iterdir()
        if (match := REVIEW_RESPONSE_PATTERN.fullmatch(path.name)) is not None
    )
    number = max(numbers, default=0) + 1
    while True:
        path = directory / f"audio_review_validation_{number}.txt"
        try:
            with path.open("x", encoding="utf-8", newline="") as output:
                output.write(response)
            return path
        except FileExistsError:
            number += 1


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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
        json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
        temporary_file.write("\n")
    try:
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
