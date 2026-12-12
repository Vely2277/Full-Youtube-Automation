import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import soundfetch

from explainer_video.audio_library import (
    AudioLibraryError,
    _cue_queries,
    _license_basis,
    approve_audio_candidate,
    download_audio_candidate,
    list_audio_candidates,
    search_and_download_audio_assets,
    search_audio_assets,
    search_local_audio_candidates,
)


def smoke_plan() -> dict:
    return {
        "schema_version": "1.0",
        "plan_scope": {"scope": "chapter", "chapter_index": 1},
        "music_direction": {
            "overall_style": "restrained ambient underscore",
            "instrumentation": ["soft piano"],
            "energy_arc": "quiet and reflective throughout",
            "avoid": ["vocals"],
        },
        "music_sections": [],
        "ambience_beds": [],
        "sound_effects": [
            {
                "effect_id": "E1",
                "scene_id": "S101",
                "source_basis": "narration",
                "treatment": "narrated_event",
                "anchor": {"type": "phrase", "phrase": "eased the greenhouse door"},
                "narration_evidence": "eased the greenhouse door open",
                "visual_detail": None,
                "reason": "The narration explicitly describes opening the door.",
                "sound_description": "a soft greenhouse door hinge creak",
                "target_playback_duration_seconds": 1.5,
                "intensity": "subtle",
                "search_terms": [
                    "greenhouse door creak",
                    "quiet hinge squeak",
                    "soft garden door",
                ],
            }
        ],
        "scene_transition_cues": [],
        "reviewer_notes": [],
    }


def openverse_ref(identifier: str, license_code: str) -> soundfetch.SoundRef:
    return soundfetch.SoundRef(
        provider="openverse",
        provider_id=identifier,
        name=f"Openverse {identifier}",
        url=f"https://example.test/{identifier}",
        download_url=f"https://example.test/{identifier}.mp3",
        file_format="mp3",
        metadata={"license": license_code},
    )


def archive_ref(identifier: str, license_path: str) -> soundfetch.SoundRef:
    return soundfetch.SoundRef(
        provider="archive",
        provider_id=identifier,
        name=f"Archive {identifier}",
        url=f"https://archive.org/details/{identifier}",
        download_url=f"https://archive.org/download/{identifier}/audio.wav",
        file_format="wav",
        metadata={
            "licenseurl": f"https://creativecommons.org/publicdomain/{license_path}/1.0/"
        },
    )


class AudioLibraryTests(unittest.TestCase):
    def test_scene_transition_terms_are_included_in_asset_searches(self):
        plan = smoke_plan()
        plan["scene_transition_cues"] = [
            {
                "transition_id": "bridge_soft_whoosh",
                "from_scene_id": "S101",
                "to_scene_id": "S102",
                "source_basis": "narration",
                "narration_evidence": "Rain tapped the roof",
                "visual_detail": None,
                "reason": "The scene moves from the door to the search inside.",
                "sound_description": "a soft airy whoosh",
                "target_playback_duration_seconds": 1.5,
                "intensity": "very_subtle",
                "search_terms": [
                    "soft airy whoosh",
                    "gentle transition sweep",
                    "quiet cinematic whoosh",
                ],
            }
        ]

        transition_queries = [
            query for query in _cue_queries(plan) if query["cue_type"] == "transition"
        ]

        self.assertEqual(
            [query["search_term"] for query in transition_queries],
            [
                "soft airy whoosh",
                "gentle transition sweep",
                "quiet cinematic whoosh",
            ],
        )
        self.assertTrue(all(query["cue_id"] == "bridge_soft_whoosh" for query in transition_queries))

    def test_unknown_scene_transition_id_is_rejected_before_search(self):
        plan = smoke_plan()
        plan["scene_transition_cues"] = [
            {
                "transition_id": "unlisted_transition",
                "from_scene_id": "S101",
                "to_scene_id": "S102",
                "source_basis": "narration",
                "narration_evidence": "Rain tapped the roof",
                "visual_detail": None,
                "reason": "The scene moves indoors.",
                "sound_description": "a soft transition texture",
                "target_playback_duration_seconds": 1,
                "intensity": "subtle",
                "search_terms": ["soft transition", "quiet sweep", "airy whoosh"],
            }
        ]
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search"
        ) as search:
            with self.assertRaisesRegex(AudioLibraryError, "not a scene_bridge ID"):
                search_audio_assets(plan, Path(temp_dir))

        search.assert_not_called()

    def test_search_falls_back_to_archive_and_excludes_conditional_openverse_results(self):
        calls = []

        def fake_search(_query, *, provider, **_kwargs):
            calls.append(provider)
            if provider == "openverse":
                return [openverse_ref("conditional", "by")]
            return [archive_ref("eligible", "zero")]

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            side_effect=fake_search,
        ):
            summary = search_audio_assets(smoke_plan(), Path(temp_dir))

            candidates = list_audio_candidates(Path(temp_dir))
            saved_manifest = Path(temp_dir) / "soundfetch-search.jsonl"
            self.assertTrue(saved_manifest.is_file())

        self.assertEqual(calls, ["openverse", "archive"] * 3)
        self.assertEqual(summary["archive_fallbacks"], 3)
        self.assertEqual(summary["excluded_results"], 3)
        self.assertEqual(summary["unique_candidates"], 1)
        self.assertEqual(candidates[0]["license_basis"], "cc0")
        self.assertEqual(candidates[0]["review_status"], "pending")

    def test_openverse_cc0_suppresses_archive_fallback(self):
        calls = []

        def fake_search(_query, *, provider, **_kwargs):
            calls.append(provider)
            return [openverse_ref("eligible", "cc0")]

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            side_effect=fake_search,
        ):
            summary = search_audio_assets(smoke_plan(), Path(temp_dir))

        self.assertEqual(calls, ["openverse"] * 3)
        self.assertEqual(summary["archive_fallbacks"], 0)
        self.assertEqual(summary["eligible_results"], 3)

    def test_pdm_requires_explicit_source_confirmation(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            return_value=[archive_ref("public-domain", "mark")],
        ):
            search_audio_assets(smoke_plan(), Path(temp_dir))
            candidate = list_audio_candidates(Path(temp_dir))[0]

            with self.assertRaisesRegex(AudioLibraryError, "original source"):
                approve_audio_candidate(Path(temp_dir), candidate["candidate_id"])

            approved = approve_audio_candidate(
                Path(temp_dir),
                candidate["candidate_id"],
                confirm_pdm_source=True,
            )

        self.assertEqual(approved["license_basis"], "pdm")
        self.assertTrue(approved["pdm_source_confirmed"])

    def test_license_policy_rejects_spoofed_and_conflicting_metadata(self):
        spoofed_archive_ref = archive_ref("spoofed", "zero")
        spoofed_archive_ref.metadata["licenseurl"] = (
            "https://notcreativecommons.org/publicdomain/zero/1.0/"
        )
        conflicting_openverse_ref = openverse_ref("conditional", "by")
        conflicting_openverse_ref.metadata["license_url"] = (
            "https://creativecommons.org/publicdomain/zero/1.0/"
        )
        malformed_openverse_ref = openverse_ref("malformed", "P-D-M")

        self.assertIsNone(_license_basis(spoofed_archive_ref))
        self.assertIsNone(_license_basis(conflicting_openverse_ref))
        self.assertIsNone(_license_basis(malformed_openverse_ref))

    def test_download_refuses_unapproved_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            return_value=[openverse_ref("eligible", "cc0")],
        ), patch("explainer_video.audio_library.soundfetch.download") as download:
            search_audio_assets(smoke_plan(), Path(temp_dir))
            candidate = list_audio_candidates(Path(temp_dir))[0]

            with self.assertRaisesRegex(AudioLibraryError, "has not been approved"):
                download_audio_candidate(Path(temp_dir), candidate["candidate_id"])

        download.assert_not_called()

    def test_approved_download_records_file_hash_and_relative_path(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            return_value=[openverse_ref("eligible", "cc0")],
        ):
            search_audio_assets(smoke_plan(), Path(temp_dir))
            candidate = list_audio_candidates(Path(temp_dir))[0]
            approve_audio_candidate(Path(temp_dir), candidate["candidate_id"])

            def fake_download(_refs, *, dest_dir, **_kwargs):
                destination = Path(dest_dir)
                destination.mkdir(parents=True, exist_ok=True)
                downloaded_file = destination / "eligible.mp3"
                downloaded_file.write_bytes(b"audio bytes")
                return [
                    SimpleNamespace(
                        status="downloaded",
                        local_path=downloaded_file,
                    )
                ]

            with patch(
                "explainer_video.audio_library.soundfetch.download",
                side_effect=fake_download,
            ):
                result = download_audio_candidate(Path(temp_dir), candidate["candidate_id"])
            persisted = json.loads(
                (Path(temp_dir) / "audio_candidates.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["download"]["path"], "downloads/eligible.mp3")
        self.assertEqual(
            result["download"]["sha256"],
            "ef71589075ccf9332917b0d8d711d1a8d205560f96842f9221de70e6c29454e0",
        )
        self.assertEqual(
            persisted["candidates"][candidate["candidate_id"]]["download"]["path"],
            "downloads/eligible.mp3",
        )

    def test_auto_search_downloads_top_cc0_asset_into_sounds_directory(self):
        cc0 = openverse_ref("cc0-choice", "cc0")
        pdm = openverse_ref("pdm-needs-confirmation", "pdm")
        calls = []

        def fake_search(_query, *, provider, **_kwargs):
            calls.append(provider)
            return [pdm, cc0] if provider == "openverse" else []

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            side_effect=fake_search,
        ):
            sounds_dir = Path(temp_dir) / "sounds"

            def fake_download(refs, *, dest_dir, **_kwargs):
                destination = Path(dest_dir)
                destination.mkdir(parents=True, exist_ok=True)
                output = destination / f"{refs[0].provider_id}.mp3"
                output.write_bytes(b"automatically selected CC0 audio")
                return [
                    SimpleNamespace(status="downloaded", local_path=output)
                ]

            with patch(
                "explainer_video.audio_library.soundfetch.download",
                side_effect=fake_download,
            ) as download:
                result = search_and_download_audio_assets(
                    smoke_plan(),
                    sounds_dir,
                    plan_ref="plan-hash",
                )

            saved_library = json.loads(
                (sounds_dir / "audio_candidates.json").read_text(encoding="utf-8")
            )
            assignments = json.loads(
                (sounds_dir / "audio_assignments.json").read_text(encoding="utf-8")
            )
            offline = search_local_audio_candidates("greenhouse door creak", sounds_dir)

        self.assertEqual(result["downloaded"], 1)
        self.assertEqual(result["assigned"], 1)
        self.assertEqual(result["missing_cues"], [])
        self.assertEqual(calls, ["openverse"] * 3)
        self.assertEqual(download.call_args.kwargs["dest_dir"], sounds_dir.resolve())
        self.assertEqual(download.call_args.args[0][0].provider_id, "cc0-choice")
        assignment = assignments["assignments"][0]
        self.assertEqual(assignment["asset_path"], "cc0-choice.mp3")
        self.assertEqual(assignment["license_basis"], "cc0")
        self.assertEqual(assignments["plan_sha256"], "plan-hash")
        self.assertGreaterEqual(len(offline), 1)
        self.assertIn("provider_rank", saved_library["candidates"][
            assignment["candidate_id"]
        ]["matches"][0])

    def test_auto_search_falls_back_to_archive_for_cc0_when_openverse_has_only_pdm(self):
        calls = []

        def fake_search(_query, *, provider, **_kwargs):
            calls.append(provider)
            if provider == "openverse":
                return [openverse_ref("pdm-only", "pdm")]
            return [archive_ref("archive-cc0", "zero")]

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search",
            side_effect=fake_search,
        ), patch(
            "explainer_video.audio_library.soundfetch.download"
        ) as download:
            download.side_effect = lambda refs, *, dest_dir, **_kwargs: [
                SimpleNamespace(
                    status="downloaded",
                    local_path=Path(dest_dir) / "archive-cc0.wav",
                )
            ]
            Path(temp_dir, "sounds").mkdir()
            Path(temp_dir, "sounds", "archive-cc0.wav").write_bytes(b"audio")
            result = search_and_download_audio_assets(
                smoke_plan(),
                Path(temp_dir, "sounds"),
                plan_ref="plan-hash",
            )

        self.assertEqual(calls, ["openverse", "archive"] * 3)
        self.assertEqual(result["assigned"], 1)
        self.assertEqual(download.call_args.args[0][0].provider_id, "archive-cc0")

    def test_rejects_malformed_plan_before_searching(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "explainer_video.audio_library.soundfetch.search"
        ) as search:
            with self.assertRaisesRegex(AudioLibraryError, "schema"):
                search_audio_assets({"sound_effects": []}, Path(temp_dir))

        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
