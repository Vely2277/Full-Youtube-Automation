from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
import soundfetch
from jsonschema import Draft202012Validator, ValidationError
from soundfetch import SoundRef
from soundfetch.core.downloader import DownloadError
from soundfetch.core.net import HttpError
from soundfetch.core.pacing import Pacing

from explainer_video.audio_plan import load_prompt_assets
from explainer_video.audio_transitions import validate_audio_transition_ids


LIBRARY_FILENAME = "audio_candidates.json"
ASSIGNMENTS_FILENAME = "audio_assignments.json"
LIBRARY_SCHEMA_VERSION = 1
PROVIDERS = ("openverse", "archive")


class AudioLibraryError(ValueError):
    """Raised when an audio-library operation cannot safely continue."""


def _library_path(directory: Path) -> Path:
    return directory.expanduser().resolve()


def _read_library(directory: Path) -> dict[str, Any]:
    path = _library_path(directory) / LIBRARY_FILENAME
    if not path.exists():
        return {"schema_version": LIBRARY_SCHEMA_VERSION, "candidates": {}}
    try:
        library = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AudioLibraryError(f"Audio candidate library is invalid JSON: {path}") from exc
    if (
        not isinstance(library, dict)
        or library.get("schema_version") != LIBRARY_SCHEMA_VERSION
        or not isinstance(library.get("candidates"), dict)
    ):
        raise AudioLibraryError(f"Audio candidate library has an unsupported format: {path}")
    for candidate_id, candidate in library["candidates"].items():
        if (
            not isinstance(candidate_id, str)
            or not isinstance(candidate, dict)
            or candidate.get("candidate_id") != candidate_id
        ):
            raise AudioLibraryError(f"Audio candidate library contains an invalid entry: {path}")
    return library


def _write_library(directory: Path, library: dict[str, Any]) -> None:
    root = _library_path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / LIBRARY_FILENAME
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=root,
        prefix=".audio-candidates.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        json.dump(library, temporary_file, ensure_ascii=False, indent=2)
        temporary_file.write("\n")
    try:
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _candidate_id(ref: SoundRef) -> str:
    identity = f"{ref.provider}\0{ref.provider_id}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()[:16]


def _license_basis(ref: SoundRef) -> str | None:
    metadata = ref.metadata
    if not isinstance(metadata, dict):
        return None

    if ref.provider == "openverse":
        license_code = metadata.get("license")
        if not isinstance(license_code, str):
            return None
        normalized = license_code.strip().lower()
        if normalized == "cc0":
            return "cc0"
        if normalized == "pdm":
            return "pdm"
        return None
    if ref.provider != "archive":
        return None

    license_url = metadata.get("licenseurl")
    if not isinstance(license_url, str):
        return None
    try:
        parsed_url = urlsplit(license_url.strip())
    except ValueError:
        return None
    if parsed_url.hostname not in {"creativecommons.org", "www.creativecommons.org"}:
        return None
    license_path = parsed_url.path.strip("/").lower().split("/")
    if license_path[:2] == ["publicdomain", "zero"]:
        return "cc0"
    if license_path[:2] == ["publicdomain", "mark"]:
        return "pdm"
    return None


def _ref_from_record(record: dict[str, Any]) -> SoundRef:
    ref = record.get("sound_ref")
    required = {
        "provider",
        "provider_id",
        "name",
        "url",
        "download_url",
        "file_format",
        "checksum",
        "metadata",
    }
    if (
        not isinstance(ref, dict)
        or set(ref) != required
        or ref["provider"] not in PROVIDERS
        or not isinstance(ref["provider_id"], str)
        or not isinstance(ref["name"], str)
        or not isinstance(ref["url"], str)
        or not isinstance(ref["download_url"], str)
        or not isinstance(ref["metadata"], dict)
    ):
        raise AudioLibraryError(
            "The saved candidate does not contain a valid Soundfetch reference."
        )
    return SoundRef(
        provider=ref["provider"],
        provider_id=ref["provider_id"],
        name=ref["name"],
        url=ref["url"],
        download_url=ref["download_url"],
        file_format=ref["file_format"],
        checksum=ref["checksum"],
        metadata=ref["metadata"],
    )


def _cue_queries(plan: dict[str, Any]) -> list[dict[str, str]]:
    assets = load_prompt_assets()
    try:
        Draft202012Validator(assets.schema).validate(plan)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise AudioLibraryError(
            f"Audio plan does not match the proposed prompt schema at {location}: {exc.message}"
        ) from exc
    try:
        validate_audio_transition_ids(plan, assets.transition_catalog)
    except ValueError as exc:
        raise AudioLibraryError(str(exc)) from exc

    queries: list[dict[str, str]] = []
    for cue_type, collection, id_field in (
        ("music", plan["music_sections"], "section_id"),
        ("ambience", plan["ambience_beds"], "ambience_id"),
        ("effect", plan["sound_effects"], "effect_id"),
        ("transition", plan["scene_transition_cues"], "transition_id"),
    ):
        for cue in collection:
            for term in dict.fromkeys(cue["search_terms"]):
                cue_key = (
                    f"{cue['from_scene_id']}>{cue['to_scene_id']}"
                    if cue_type == "transition"
                    else cue[id_field]
                )
                queries.append(
                    {
                        "cue_type": cue_type,
                        "cue_id": cue[id_field],
                        "cue_key": cue_key,
                        "search_term": term,
                    }
                )
    return queries


def _add_candidate(
    library: dict[str, Any],
    ref: SoundRef,
    match: dict[str, Any],
    license_basis: str,
    *,
    provider_rank: int,
) -> None:
    record = soundfetch.ref_record(ref)
    candidate_id = _candidate_id(ref)
    candidates = library["candidates"]
    candidate = candidates.get(candidate_id)
    if candidate is None:
        candidate = {
            "candidate_id": candidate_id,
            "sound_ref": record,
            "license_basis": license_basis,
            "review_status": "pending",
            "pdm_source_confirmed": False,
            "matches": [],
            "download": None,
        }
        candidates[candidate_id] = candidate
    elif candidate["license_basis"] != license_basis:
        candidate.update(
            {
                "sound_ref": record,
                "license_basis": license_basis,
                "review_status": "pending",
                "pdm_source_confirmed": False,
                "approved_at": None,
                "download": None,
            }
        )
    else:
        candidate["sound_ref"] = record
    ranked_match = {
        **match,
        "provider": ref.provider,
        "provider_rank": provider_rank,
    }
    if ranked_match not in candidate["matches"]:
        candidate["matches"].append(ranked_match)


def search_audio_assets(
    plan: dict[str, Any],
    library_dir: Path,
    *,
    max_results_per_query: int = 5,
    prefer_cc0_for_auto: bool = False,
) -> dict[str, int]:
    if not 1 <= max_results_per_query <= 20:
        raise AudioLibraryError("max_results_per_query must be between 1 and 20.")
    queries = _cue_queries(plan)
    root = _library_path(library_dir)
    root.mkdir(parents=True, exist_ok=True)
    library = _read_library(root)
    search_manifest = root / "soundfetch-search.jsonl"
    pacing = Pacing()
    summary = {
        "queries": len(queries),
        "openverse_queries": 0,
        "archive_fallbacks": 0,
        "eligible_results": 0,
        "excluded_results": 0,
        "unique_candidates": 0,
    }

    for match in queries:
        eligible_refs: list[tuple[SoundRef, str, int]] = []
        for provider in PROVIDERS:
            has_auto_license = any(basis == "cc0" for _, basis, _ in eligible_refs)
            if provider == "archive" and eligible_refs and (
                not prefer_cc0_for_auto or has_auto_license
            ):
                break
            summary[f"{provider}_queries"] = summary.get(f"{provider}_queries", 0) + 1
            if provider == "archive":
                summary["archive_fallbacks"] += 1
            try:
                refs = soundfetch.search(
                    match["search_term"],
                    provider=provider,
                    license=("cc0", "pdm"),
                    page_size=max_results_per_query,
                    max_results=max_results_per_query,
                    pacing=pacing,
                )
            except (HttpError, requests.RequestException, ValueError) as exc:
                raise AudioLibraryError(
                    f"{provider} search failed for {match['search_term']!r}: {exc}"
                ) from exc
            soundfetch.save_search(refs, search_manifest)
            classified = [
                (ref, _license_basis(ref), result_rank)
                for result_rank, ref in enumerate(refs)
            ]
            accepted = [
                (ref, basis, result_rank)
                for ref, basis, result_rank in classified
                if basis is not None
            ]
            summary["excluded_results"] += len(refs) - len(accepted)
            if accepted:
                eligible_refs.extend(
                    (ref, basis, result_rank)
                    for ref, basis, result_rank in accepted
                    if basis is not None
                )
                if not prefer_cc0_for_auto or any(
                    basis == "cc0" for _, basis, _ in accepted
                ):
                    break

        for ref, basis, result_rank in eligible_refs:
            _add_candidate(
                library,
                ref,
                match,
                basis,
                provider_rank=result_rank,
            )
            summary["eligible_results"] += 1
        _write_library(root, library)

    summary["unique_candidates"] = len(library["candidates"])
    _write_library(root, library)
    return summary


def list_audio_candidates(library_dir: Path) -> list[dict[str, Any]]:
    candidates = _read_library(library_dir)["candidates"].values()
    return sorted(candidates, key=lambda candidate: candidate["candidate_id"])


def search_local_audio_candidates(
    query: str,
    sounds_dir: Path,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if not isinstance(query, str) or not query.strip():
        raise AudioLibraryError("Offline search query cannot be empty.")
    if not 1 <= limit <= 100:
        raise AudioLibraryError("Offline search limit must be between 1 and 100.")
    query_tokens = set(_search_tokens(query))
    if not query_tokens:
        raise AudioLibraryError("Offline search query must contain letters or numbers.")

    ranked = []
    for candidate in list_audio_candidates(sounds_dir):
        candidate_text = _candidate_text(candidate)
        candidate_tokens = set(_search_tokens(candidate_text))
        overlap = len(query_tokens.intersection(candidate_tokens))
        if not overlap:
            continue
        result = dict(candidate)
        result["offline_score"] = overlap / len(query_tokens)
        ranked.append(result)
    ranked.sort(
        key=lambda candidate: (
            -candidate["offline_score"],
            candidate["candidate_id"],
        )
    )
    return ranked[:limit]


def search_and_download_audio_assets(
    plan: dict[str, Any],
    sounds_dir: Path,
    *,
    plan_ref: str,
    max_results_per_query: int = 5,
) -> dict[str, Any]:
    search_summary = search_audio_assets(
        plan,
        sounds_dir,
        max_results_per_query=max_results_per_query,
        prefer_cc0_for_auto=True,
    )
    root = _library_path(sounds_dir)
    library = _read_library(root)
    assignments: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    downloaded_count = 0
    reused_count = 0

    for cue in _audio_cues(plan):
        ranked = _rank_cue_candidates(library, cue)
        if not ranked:
            missing.append(
                {
                    "cue_type": cue["cue_type"],
                    "cue_id": cue["cue_id"],
                    "reason": (
                        "No CC0 result is available for automatic download. "
                        "PDM candidates remain pending source confirmation."
                    ),
                }
            )
            continue

        candidate = ranked[0]
        asset_path = _verified_download_path(root, candidate)
        if asset_path is None:
            candidate = _download_candidate(
                root,
                candidate["candidate_id"],
                automatic_cc0=True,
            )
            downloaded_count += 1
            library = _read_library(root)
            candidate = library["candidates"][candidate["candidate_id"]]
            asset_path = _verified_download_path(root, candidate)
            if asset_path is None:
                raise AudioLibraryError(
                    f"Downloaded candidate {candidate['candidate_id']} failed verification."
                )
        else:
            reused_count += 1
        relative_path = asset_path.relative_to(root).as_posix()
        assignments.append(
            {
                "cue_type": cue["cue_type"],
                "cue_id": cue["cue_id"],
                "cue_key": cue["cue_key"],
                "candidate_id": candidate["candidate_id"],
                "license_basis": candidate["license_basis"],
                "asset_path": relative_path,
                "sha256": candidate["download"]["sha256"],
                "rank": 1,
                "matched_terms": _matched_cue_terms(candidate, cue),
            }
        )

    assignment_payload = {
        "schema_version": 1,
        "plan_sha256": plan_ref,
        "assignments": assignments,
        "missing_cues": missing,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(root / ASSIGNMENTS_FILENAME, assignment_payload)
    return {
        "search": search_summary,
        "downloaded": downloaded_count,
        "reused": reused_count,
        "assigned": len(assignments),
        "missing_cues": missing,
        "assignments_path": str(root / ASSIGNMENTS_FILENAME),
    }


def _audio_cues(plan: dict[str, Any]) -> list[dict[str, Any]]:
    cues = []
    for cue_type, collection, id_field in (
        ("music", plan["music_sections"], "section_id"),
        ("ambience", plan["ambience_beds"], "ambience_id"),
        ("effect", plan["sound_effects"], "effect_id"),
        ("transition", plan["scene_transition_cues"], "transition_id"),
    ):
        for cue in collection:
            cue_key = (
                f"{cue['from_scene_id']}>{cue['to_scene_id']}"
                if cue_type == "transition"
                else cue[id_field]
            )
            cues.append(
                {
                    "cue_type": cue_type,
                    "cue_id": cue[id_field],
                    "cue_key": cue_key,
                    "search_terms": list(dict.fromkeys(cue["search_terms"])),
                }
            )
    return cues


def _rank_cue_candidates(
    library: dict[str, Any],
    cue: dict[str, Any],
) -> list[dict[str, Any]]:
    ranked = []
    query_tokens = set(_search_tokens(" ".join(cue["search_terms"])))
    for candidate in library["candidates"].values():
        if candidate.get("license_basis") != "cc0":
            continue
        matches = [
            match
            for match in candidate.get("matches", [])
            if match.get("cue_type") == cue["cue_type"]
            and match.get("cue_key", match.get("cue_id")) == cue["cue_key"]
        ]
        if not matches:
            continue
        matched_terms = {match.get("search_term") for match in matches}
        candidate_tokens = set(_search_tokens(_candidate_text(candidate)))
        text_score = len(query_tokens.intersection(candidate_tokens))
        exact_term_score = sum(
            1
            for term in cue["search_terms"]
            if term.casefold() in _candidate_text(candidate).casefold()
        )
        best_provider_rank = min(
            match.get("provider_rank", 999) for match in matches
        )
        result = dict(candidate)
        result["rank_score"] = (
            len(matched_terms),
            exact_term_score,
            text_score,
            -best_provider_rank,
        )
        ranked.append(result)
    ranked.sort(
        key=lambda candidate: (
            tuple(-value for value in candidate["rank_score"]),
            candidate["candidate_id"],
        )
    )
    return ranked


def _matched_cue_terms(candidate: dict[str, Any], cue: dict[str, Any]) -> list[str]:
    return sorted(
        {
            match["search_term"]
            for match in candidate.get("matches", [])
            if match.get("cue_type") == cue["cue_type"]
            and match.get("cue_key", match.get("cue_id")) == cue["cue_key"]
            and isinstance(match.get("search_term"), str)
        }
    )


def _candidate_text(candidate: dict[str, Any]) -> str:
    ref = candidate.get("sound_ref", {})
    parts = [ref.get("name", ""), ref.get("provider", "")]
    metadata = ref.get("metadata", {})
    if isinstance(metadata, dict):
        for key, value in metadata.items():
            if key.casefold() not in {
                "license",
                "licenseurl",
                "url",
                "download_url",
            }:
                parts.extend(_metadata_strings(value))
    parts.extend(
        match.get("search_term", "")
        for match in candidate.get("matches", [])
        if isinstance(match.get("search_term"), str)
    )
    return " ".join(part for part in parts if isinstance(part, str))


def _metadata_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [
            text
            for item in value
            for text in _metadata_strings(item)
        ]
    if isinstance(value, dict):
        return [
            text
            for item in value.values()
            for text in _metadata_strings(item)
        ]
    return []


def _search_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def approve_audio_candidate(
    library_dir: Path,
    candidate_id: str,
    *,
    confirm_pdm_source: bool = False,
) -> dict[str, Any]:
    root = _library_path(library_dir)
    library = _read_library(root)
    try:
        candidate = library["candidates"][candidate_id]
    except KeyError as exc:
        raise AudioLibraryError(f"Unknown audio candidate: {candidate_id}") from exc
    ref = _ref_from_record(candidate)
    verified_basis = _license_basis(ref)
    if verified_basis is None or verified_basis != candidate["license_basis"]:
        raise AudioLibraryError(
            "The saved license metadata is missing, conditional, or has changed; "
            "search again instead of approving this candidate."
        )
    if verified_basis == "pdm" and not confirm_pdm_source:
        raise AudioLibraryError(
            "PDM requires checking the original source and confirming it is public domain; "
            "pass --confirm-pdm-source only after that review."
        )
    candidate["review_status"] = "approved"
    candidate["pdm_source_confirmed"] = (
        verified_basis == "pdm" and confirm_pdm_source
    )
    candidate["approved_at"] = datetime.now(timezone.utc).isoformat()
    _write_library(root, library)
    return candidate


def download_audio_candidate(library_dir: Path, candidate_id: str) -> dict[str, Any]:
    return _download_candidate(
        library_dir,
        candidate_id,
        automatic_cc0=False,
    )


def _download_candidate(
    library_dir: Path,
    candidate_id: str,
    *,
    automatic_cc0: bool,
) -> dict[str, Any]:
    root = _library_path(library_dir)
    library = _read_library(root)
    try:
        candidate = library["candidates"][candidate_id]
    except KeyError as exc:
        raise AudioLibraryError(f"Unknown audio candidate: {candidate_id}") from exc
    if not automatic_cc0 and candidate.get("review_status") != "approved":
        raise AudioLibraryError(
            f"Audio candidate {candidate_id} has not been approved; refusing to download."
        )
    ref = _ref_from_record(candidate)
    verified_basis = _license_basis(ref)
    if verified_basis != candidate.get("license_basis"):
        raise AudioLibraryError(
            "The saved license metadata no longer matches the approved candidate."
        )
    if (
        not automatic_cc0
        and verified_basis == "pdm"
        and candidate.get("pdm_source_confirmed") is not True
    ):
        raise AudioLibraryError(
            "The PDM candidate has no recorded confirmation of its original source."
        )
    if automatic_cc0 and verified_basis != "cc0":
        raise AudioLibraryError("Automatic downloads are restricted to CC0 candidates.")
    if not automatic_cc0 and verified_basis not in {"cc0", "pdm"}:
        raise AudioLibraryError("Only CC0 and source-confirmed PDM candidates may be downloaded.")

    download_manifest = root / "soundfetch-downloads.jsonl"
    try:
        results = soundfetch.download(
            [ref],
            dest_dir=root if automatic_cc0 else root / "downloads",
            manifest=download_manifest,
            resume=True,
            fail_fast=True,
            workers=1,
            pacing=Pacing(),
        )
    except (DownloadError, HttpError, requests.RequestException, ValueError) as exc:
        raise AudioLibraryError(f"Soundfetch download failed for {candidate_id}: {exc}") from exc
    if len(results) != 1 or results[0].status not in {"downloaded", "skipped"}:
        status = results[0].status if results else "no result"
        raise AudioLibraryError(
            f"Soundfetch did not complete candidate {candidate_id} (status: {status})."
        )
    downloaded_path = Path(results[0].local_path).resolve()
    try:
        relative_path = downloaded_path.relative_to(root)
    except ValueError as exc:
        raise AudioLibraryError("Soundfetch returned a path outside the audio library.") from exc
    if not downloaded_path.is_file() or downloaded_path.stat().st_size <= 0:
        raise AudioLibraryError(f"Soundfetch output is missing or empty: {downloaded_path}")

    digest = hashlib.sha256()
    with downloaded_path.open("rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
            digest.update(chunk)
    candidate["download"] = {
        "path": relative_path.as_posix(),
        "bytes": downloaded_path.stat().st_size,
        "sha256": digest.hexdigest(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "download_mode": "automatic_cc0" if automatic_cc0 else "approved",
    }
    _write_library(root, library)
    return candidate


def _verified_download_path(root: Path, candidate: dict[str, Any]) -> Path | None:
    download = candidate.get("download")
    if not isinstance(download, dict):
        return None
    relative = download.get("path")
    expected_hash = download.get("sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        return None
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise AudioLibraryError("Saved asset path escapes the sounds directory.")
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise AudioLibraryError("Saved asset path escapes the sounds directory.") from exc
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    if _file_sha256(path) != expected_hash:
        raise AudioLibraryError(f"Saved asset checksum changed: {path}")
    return path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-library",
        description=(
            "Search and catalog CC0/PDM assets; automatically download top-ranked CC0 "
            "assets for reviewed project plans."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", help="Search Openverse, then Archive as fallback.")
    search.add_argument("--plan-file", type=Path, required=True)
    search.add_argument("--library-dir", type=Path, required=True)
    search.add_argument("--max-results-per-query", type=int, default=5)

    search_download = commands.add_parser(
        "search-download",
        help="Search, rank, and download the top CC0 result for each audio cue.",
    )
    search_download.add_argument("--plan-file", type=Path, required=True)
    search_download.add_argument("--sounds-dir", type=Path, required=True)
    search_download.add_argument("--max-results-per-query", type=int, default=5)

    local_search = commands.add_parser(
        "local-search",
        help="Search and rank saved candidate metadata without contacting providers.",
    )
    local_search.add_argument("--sounds-dir", type=Path, required=True)
    local_search.add_argument("--query", required=True)
    local_search.add_argument("--limit", type=int, default=20)

    listing = commands.add_parser("list", help="List saved candidates and review states.")
    listing.add_argument("--library-dir", type=Path, required=True)

    approve = commands.add_parser("approve", help="Approve one candidate for download.")
    approve.add_argument("--library-dir", type=Path, required=True)
    approve.add_argument("--candidate", required=True)
    approve.add_argument(
        "--confirm-pdm-source",
        action="store_true",
        help="Confirm you checked the original source and it establishes public-domain status.",
    )

    download = commands.add_parser("download", help="Download one previously approved candidate.")
    download.add_argument("--library-dir", type=Path, required=True)
    download.add_argument("--candidate", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "local-search":
            matches = search_local_audio_candidates(
                args.query,
                args.sounds_dir,
                limit=args.limit,
            )
            print(json.dumps(matches, ensure_ascii=False, indent=2))
            return 0
        if args.command == "search-download":
            plan_bytes = args.plan_file.read_bytes()
            try:
                plan = json.loads(plan_bytes)
            except json.JSONDecodeError as exc:
                raise AudioLibraryError(
                    f"Audio plan is not valid JSON: {args.plan_file}"
                ) from exc
            if not isinstance(plan, dict):
                raise AudioLibraryError("Audio plan must be a JSON object.")
            summary = search_and_download_audio_assets(
                plan,
                args.sounds_dir,
                plan_ref=hashlib.sha256(plan_bytes).hexdigest(),
                max_results_per_query=args.max_results_per_query,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 1 if summary["missing_cues"] else 0
        if args.command == "search":
            try:
                plan = json.loads(args.plan_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise AudioLibraryError(f"Audio plan is not valid JSON: {args.plan_file}") from exc
            if not isinstance(plan, dict):
                raise AudioLibraryError("Audio plan must be a JSON object.")
            summary = search_audio_assets(
                plan,
                args.library_dir,
                max_results_per_query=args.max_results_per_query,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print(f"Candidates and Soundfetch manifests: {_library_path(args.library_dir)}")
            return 0
        if args.command == "list":
            print(json.dumps(list_audio_candidates(args.library_dir), ensure_ascii=False, indent=2))
            return 0
        if args.command == "approve":
            candidate = approve_audio_candidate(
                args.library_dir,
                args.candidate,
                confirm_pdm_source=args.confirm_pdm_source,
            )
            print(
                f"Approved {candidate['candidate_id']} "
                f"({candidate['license_basis']}); original-source provenance retained."
            )
            return 0
        if args.command == "download":
            candidate = download_audio_candidate(args.library_dir, args.candidate)
            print(json.dumps(candidate["download"], ensure_ascii=False, indent=2))
            return 0
        raise AudioLibraryError(f"Unknown audio-library command: {args.command}")
    except (OSError, ValueError) as exc:
        print(f"Audio library failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
