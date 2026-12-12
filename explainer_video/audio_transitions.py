from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRANSITION_CATALOG_PATH = ROOT / "audio_transitions.txt"
TRANSITION_CATALOG_CONTEXTS = {
    "music_in",
    "music_out",
    "ambience_in",
    "ambience_out",
    "scene_bridge",
}


class AudioTransitionCatalogError(ValueError):
    """Raised when the audio transition catalog is missing or malformed."""


@dataclass(frozen=True)
class AudioTransition:
    transition_id: str
    contexts: frozenset[str]
    name: str
    guidance: str
    rendering_intent: str
    search_hints: tuple[str, ...]


@dataclass(frozen=True)
class AudioTransitionCatalog:
    path: Path
    text: str
    entries: dict[str, AudioTransition]

    def allows(self, transition_id: str, context: str) -> bool:
        entry = self.entries.get(transition_id)
        return entry is not None and context in entry.contexts


def validate_audio_transition_ids(
    plan: dict[str, Any],
    catalog: AudioTransitionCatalog,
) -> None:
    for collection, in_field, out_field, in_context, out_context, label in (
        (
            plan["music_sections"],
            "transition_in",
            "transition_out",
            "music_in",
            "music_out",
            "Music section",
        ),
        (
            plan["ambience_beds"],
            "transition_in",
            "transition_out",
            "ambience_in",
            "ambience_out",
            "Ambience bed",
        ),
    ):
        for cue in collection:
            for field, context in ((in_field, in_context), (out_field, out_context)):
                transition_id = cue[field]
                if not catalog.allows(transition_id, context):
                    raise AudioTransitionCatalogError(
                        f"{label} {cue.get('section_id', cue.get('ambience_id'))} "
                        f"uses transition {transition_id!r}, which is not allowed "
                        f"for {context} in the supplied catalog."
                    )

    for cue in plan["scene_transition_cues"]:
        transition_id = cue["transition_id"]
        if not catalog.allows(transition_id, "scene_bridge"):
            raise AudioTransitionCatalogError(
                f"Scene transition cue uses transition {transition_id!r}, which is "
                "not a scene_bridge ID in the supplied catalog."
            )


def load_audio_transition_catalog(
    path: Path = DEFAULT_TRANSITION_CATALOG_PATH,
) -> AudioTransitionCatalog:
    path = path.expanduser().resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AudioTransitionCatalogError(
            f"Audio transition catalog could not be read: {path}"
        ) from exc

    entries: dict[str, AudioTransition] = {}
    found_table_header = False
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if line.startswith("ID | contexts |"):
            found_table_header = True
            continue
        if not found_table_header or not line or line.isupper():
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 6:
            raise AudioTransitionCatalogError(
                f"Invalid catalog entry on line {line_number}; expected six pipe-separated fields."
            )
        transition_id, raw_contexts, name, guidance, rendering_intent, raw_hints = parts
        if re.fullmatch(r"[a-z][a-z0-9_]*", transition_id) is None:
            raise AudioTransitionCatalogError(
                f"Invalid transition ID on line {line_number}: {transition_id!r}."
            )
        if transition_id in entries:
            raise AudioTransitionCatalogError(
                f"Duplicate transition ID on line {line_number}: {transition_id!r}."
            )
        contexts = frozenset(context.strip() for context in raw_contexts.split(","))
        if (
            not contexts
            or "" in contexts
            or not contexts.issubset(TRANSITION_CATALOG_CONTEXTS)
        ):
            raise AudioTransitionCatalogError(
                f"Invalid transition context on line {line_number}: {raw_contexts!r}."
            )
        if not name or not guidance or not rendering_intent:
            raise AudioTransitionCatalogError(
                f"Incomplete transition entry on line {line_number}."
            )
        search_hints = (
            ()
            if raw_hints == "none"
            else tuple(hint.strip() for hint in raw_hints.split(","))
        )
        if any(not hint for hint in search_hints):
            raise AudioTransitionCatalogError(
                f"Empty search hint on line {line_number}."
            )
        if "scene_bridge" in contexts and len(search_hints) < 3:
            raise AudioTransitionCatalogError(
                f"Scene-bridge entry on line {line_number} needs at least three search hints."
            )
        entries[transition_id] = AudioTransition(
            transition_id=transition_id,
            contexts=contexts,
            name=name,
            guidance=guidance,
            rendering_intent=rendering_intent,
            search_hints=search_hints,
        )

    if not found_table_header:
        raise AudioTransitionCatalogError("Audio transition catalog has no entry table.")
    if not entries:
        raise AudioTransitionCatalogError("Audio transition catalog contains no entries.")
    return AudioTransitionCatalog(path=path, text=text.strip(), entries=entries)
