import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from explainer_video.audio_plan import load_prompt_assets
from explainer_video.audio_workflow import (
    AUDIO_PLAN_PATH,
    AUDIO_REVIEW_CONTEXT_PATH,
    AUDIO_SOUNDS_PATH,
    AudioReviewError,
    _apply_review_changes,
    _expected_items,
    _leaf_field_paths,
    _plan_text,
    get_audio_status,
    plan_project_audio,
    review_project_audio,
)
from explainer_video.gemma import ChatReply


class FakeProject:
    def __init__(self, path: Path):
        self.path = path
        self.title = "Greenhouse at Dusk"
        self.metadata = {"project_id": "greenhouse-at-dusk"}
        (path / "01_story.md").write_text(
            "Lila opens the greenhouse door before searching for a notebook.",
            encoding="utf-8",
        )
        (path / "03_chapters.json").write_text(
            json.dumps(
                {
                    "chapters": [
                        {
                            "title": "The Search",
                            "summary": "Lila looks for her father's notebook.",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (path / "07_image_prompts.json").write_text(
            json.dumps(
                [
                    {
                        "scene_id": "S101",
                        "start_time_ms": 0,
                        "end_time_ms": 8000,
                        "text": "At dusk, Lila eased the greenhouse door open with a brass key.",
                        "visual_description": (
                            "Lila holds a brass key at the greenhouse door as rain "
                            "beads on the glass."
                        ),
                    }
                ]
            ),
            encoding="utf-8",
        )

    def status(self):
        return {
            "tts_audio_ready": True,
            "scene_timing_ready": True,
            "scene_visuals_ready": True,
            "image_prompts_ready": True,
        }


class FakeClient:
    def __init__(self, reply):
        self.replies = list(reply) if isinstance(reply, list) else [reply]
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return ChatReply(content=content, finish_reason="stop")


def valid_plan():
    return {
        "schema_version": "1.0",
        "plan_scope": {"scope": "whole_project", "chapter_index": None},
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
                "anchor": {
                    "type": "phrase",
                    "phrase": "eased the greenhouse door",
                },
                "narration_evidence": "eased the greenhouse door open",
                "visual_detail": None,
                "reason": "The narration explicitly describes opening the door.",
                "sound_description": "a soft greenhouse door hinge creak",
                "target_playback_duration_seconds": 1.5,
                "intensity": "subtle",
                "search_terms": [
                    "greenhouse door creak",
                    "soft door hinge",
                    "quiet hinge squeak",
                ],
            }
        ],
        "scene_transition_cues": [],
        "reviewer_notes": [],
    }


def complete_review(plan, plan_ref, scene, *, mismatches=None, changes=None):
    mismatches = mismatches or {}
    items = _expected_items(plan, [scene["scene_id"]])
    audits = []
    for (collection, identifier), expected in items.items():
        checks = []
        item_has_mismatch = False
        for path in sorted(_leaf_field_paths(expected["item"])):
            plan_text = _plan_text(_get_test_path(expected["item"], path))
            verdict = "match"
            source = "audio_plan"
            source_quote = plan_text
            mismatch = mismatches.get((collection, identifier, path))
            if mismatch is not None:
                source, source_quote = mismatch
                verdict = "mismatch"
                item_has_mismatch = True
            checks.append(
                {
                    "source": source,
                    "source_scene_ids": (
                        [scene["scene_id"]] if source in {"voiceover", "visual"} else []
                    ),
                    "source_quote": source_quote,
                    "plan_field_path": list(path),
                    "plan_text": plan_text,
                    "verdict": verdict,
                    "note": "Compared against the supplied source.",
                }
            )
        audits.append(
            {
                "collection": collection,
                "id": identifier,
                "scene_ids": expected["scene_ids"],
                "verdict": "mismatch" if item_has_mismatch else "match",
                "note": "A field differs from its source." if item_has_mismatch else "All fields match.",
                "checks": checks,
            }
        )
    return {
        "review_schema_version": "1.0",
        "review_status": "changes_proposed" if changes else "no_changes",
        "plan_ref": plan_ref,
        "scenes_reviewed": [scene["scene_id"]],
        "item_audit": audits,
        "changes": changes or [],
        "blockers": [],
    }


def _get_test_path(value, path):
    current = value
    for part in path:
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current


class AudioWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.project = FakeProject(Path(self.temporary_directory.name))
        self.plan = valid_plan()
        self.assets = load_prompt_assets()
        self.scene = {
            "scene_id": "S101",
            "voiceover": "At dusk, Lila eased the greenhouse door open with a brass key.",
            "visual": "Lila holds a brass key at the greenhouse door as rain beads on the glass.",
        }

    def tearDown(self):
        self.temporary_directory.cleanup()

    def save_plan(self):
        client = FakeClient(self.plan)
        path = plan_project_audio(self.project, client)
        return path, client

    def test_planner_saves_raw_reply_and_validated_production_plan(self):
        plan_path, client = self.save_plan()
        audio_directory = plan_path.parent

        self.assertEqual(plan_path, self.project.path / AUDIO_PLAN_PATH)
        self.assertEqual(json.loads(plan_path.read_text(encoding="utf-8")), self.plan)
        self.assertTrue((audio_directory / "audio_script_validation_1.txt").is_file())
        self.assertEqual(
            client.calls[0]["schema_name"],
            "gemma_whole_project_audio_plan",
        )
        self.assertIn("WHOLE PROJECT", client.calls[0]["messages"][1]["content"])

    def test_review_uses_saved_chat_context_and_marks_plan_reviewed(self):
        plan_path, _ = self.save_plan()
        plan_ref = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        review = complete_review(self.plan, plan_ref, self.scene)
        client = FakeClient(review)

        result = review_project_audio(self.project, client)
        messages = client.calls[0]["messages"]
        context = json.loads(
            (self.project.path / AUDIO_REVIEW_CONTEXT_PATH).read_text(encoding="utf-8")
        )
        audio_status = get_audio_status(
            self.project,
            project_status={
                "tts_audio_ready": True,
                "scene_timing_ready": True,
                "scene_visuals_ready": True,
                "image_prompts_ready": True,
            },
        )

        self.assertEqual(result["review_status"], "no_changes")
        self.assertEqual([message["role"] for message in messages], [
            "system",
            "user",
            "assistant",
            "user",
        ])
        self.assertIn("independent reviewer", messages[-1]["content"].lower())
        self.assertIn('PYTHON_VALIDATION_STATUS: "PASS"', messages[-1]["content"])
        self.assertEqual(client.calls[0]["temperature"], 0.2)
        self.assertEqual(client.calls[0]["max_tokens"], 20_000)
        self.assertEqual(context["history"][0]["plan_ref"], plan_ref)
        self.assertTrue(audio_status["audio_review_ready"])
        self.assertEqual(audio_status["audio_next_stage"], "search-download-audio")

    def test_incomplete_field_audit_is_rejected_and_raw_reply_is_preserved(self):
        plan_path, _ = self.save_plan()
        plan_ref = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        review = complete_review(self.plan, plan_ref, self.scene)
        review["item_audit"][0]["checks"].pop()
        client = FakeClient(review)

        with self.assertRaisesRegex(AudioReviewError, "all plan fields"):
            review_project_audio(self.project, client)

        audio_directory = plan_path.parent
        self.assertTrue((audio_directory / "audio_review_validation_1.txt").is_file())
        self.assertFalse((audio_directory / AUDIO_REVIEW_CONTEXT_PATH.name).exists())
        self.assertEqual(json.loads(plan_path.read_text(encoding="utf-8")), self.plan)

    def test_incomplete_review_is_retried_once_before_acceptance(self):
        plan_path, _ = self.save_plan()
        plan_ref = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        invalid = complete_review(self.plan, plan_ref, self.scene)
        invalid["item_audit"][0]["checks"].pop()
        valid = complete_review(self.plan, plan_ref, self.scene)
        client = FakeClient([invalid, valid])

        result = review_project_audio(self.project, client)

        self.assertEqual(result["review_status"], "no_changes")
        self.assertEqual(len(client.calls), 2)
        self.assertIn("Python rejected", client.calls[1]["messages"][-1]["content"])
        self.assertTrue(
            (plan_path.parent / "audio_review_validation_1.txt").is_file()
        )
        self.assertTrue(
            (plan_path.parent / "audio_review_validation_2.txt").is_file()
        )

    def test_patch_without_a_matching_finding_is_rejected(self):
        plan_path, _ = self.save_plan()
        plan_ref = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        review = complete_review(self.plan, plan_ref, self.scene)
        review["review_status"] = "changes_proposed"
        review["changes"] = [
            {
                "change_id": "CHG-001",
                "operation": "replace_field",
                "target": {
                    "collection": "sound_effects",
                    "identity": {"effect_id": "E1"},
                },
                "field_path": ["reason"],
                "expected_old_value": self.plan["sound_effects"][0]["reason"],
                "new_value": "An unrelated rewrite.",
                "replacement_item": None,
                "reason": "No change is justified.",
                "evidence": [
                    {
                        "scene_ids": ["S101"],
                        "source": "voiceover",
                        "quote": "eased the greenhouse door open with a brass key",
                    }
                ],
            }
        ]

        with self.assertRaisesRegex(AudioReviewError, "not supported"):
            review_project_audio(self.project, FakeClient(review))

        self.assertEqual(json.loads(plan_path.read_text(encoding="utf-8")), self.plan)

    def test_review_patch_is_applied_and_revalidated(self):
        plan_path, _ = self.save_plan()
        plan_ref = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        effect = self.plan["sound_effects"][0]
        target = {
            "collection": "sound_effects",
            "identity": {"effect_id": "E1"},
        }
        new_description = "a quiet brass greenhouse door creak"
        new_terms = [
            "brass greenhouse door",
            "quiet hinge creak",
            "soft greenhouse hinge",
        ]
        changes = [
            {
                "change_id": "CHG-001",
                "operation": "replace_field",
                "target": target,
                "field_path": ["sound_description"],
                "expected_old_value": effect["sound_description"],
                "new_value": new_description,
                "replacement_item": None,
                "reason": "Keep the cue aligned with the narration.",
                "evidence": [
                    {
                        "scene_ids": ["S101"],
                        "source": "voiceover",
                        "quote": "eased the greenhouse door open with a brass key",
                    }
                ],
            },
            {
                "change_id": "CHG-002",
                "operation": "replace_field",
                "target": target,
                "field_path": ["search_terms"],
                "expected_old_value": effect["search_terms"],
                "new_value": new_terms,
                "replacement_item": None,
                "reason": "Keep retrieval terms consistent with the cue.",
                "evidence": [
                    {
                        "scene_ids": ["S101"],
                        "source": "voiceover",
                        "quote": "eased the greenhouse door open with a brass key",
                    }
                ],
            },
        ]
        mismatches = {
            ("sound_effects", "E1", ("sound_description",)): (
                "voiceover",
                "eased the greenhouse door open with a brass key",
            ),
            ("sound_effects", "E1", ("search_terms", "0")): (
                "voiceover",
                "eased the greenhouse door open with a brass key",
            ),
            ("sound_effects", "E1", ("search_terms", "1")): (
                "voiceover",
                "eased the greenhouse door open with a brass key",
            ),
            ("sound_effects", "E1", ("search_terms", "2")): (
                "voiceover",
                "eased the greenhouse door open with a brass key",
            ),
        }
        review = complete_review(
            self.plan,
            plan_ref,
            self.scene,
            mismatches=mismatches,
            changes=changes,
        )

        result = review_project_audio(self.project, FakeClient(review))
        saved = json.loads(plan_path.read_text(encoding="utf-8"))

        self.assertEqual(result["changes_applied"], 2)
        self.assertEqual(saved["sound_effects"][0]["sound_description"], new_description)
        self.assertEqual(saved["sound_effects"][0]["search_terms"], new_terms)
        self.assertEqual(
            get_audio_status(
                self.project,
                project_status={
                    "tts_audio_ready": True,
                    "scene_timing_ready": True,
                    "scene_visuals_ready": True,
                    "image_prompts_ready": True,
                },
            )["audio_next_stage"],
            "search-download-audio",
        )

    def test_audio_status_requires_complete_hash_verified_asset_assignments(self):
        plan_path, _ = self.save_plan()
        plan_ref = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        review = complete_review(self.plan, plan_ref, self.scene)
        review_project_audio(self.project, FakeClient(review))
        sounds_dir = self.project.path / AUDIO_SOUNDS_PATH
        sounds_dir.mkdir(parents=True, exist_ok=True)
        asset_path = sounds_dir / "E1.mp3"
        asset_path.write_bytes(b"CC0 sound")
        assignment_path = sounds_dir / "audio_assignments.json"
        assignments = {
            "schema_version": 1,
            "plan_sha256": plan_ref,
            "assignments": [
                {
                    "cue_type": "effect",
                    "cue_id": "E1",
                    "cue_key": "E1",
                    "license_basis": "cc0",
                    "asset_path": "E1.mp3",
                    "sha256": hashlib.sha256(asset_path.read_bytes()).hexdigest(),
                }
            ],
            "missing_cues": [],
        }
        assignment_path.write_text(json.dumps(assignments), encoding="utf-8")
        project_status = {
            "tts_audio_ready": True,
            "scene_timing_ready": True,
            "scene_visuals_ready": True,
            "image_prompts_ready": True,
        }

        ready = get_audio_status(self.project, project_status=project_status)
        asset_path.write_bytes(b"changed")
        stale = get_audio_status(self.project, project_status=project_status)

        self.assertTrue(ready["audio_assets_ready"])
        self.assertEqual(ready["audio_next_stage"], "complete")
        self.assertFalse(stale["audio_assets_ready"])
        self.assertEqual(stale["audio_next_stage"], "search-download-audio")

    def test_patch_old_value_guard_rejects_complete_patch_set(self):
        original = copy.deepcopy(self.plan)
        effect = original["sound_effects"][0]
        changes = [
            {
                "operation": "replace_field",
                "target": {
                    "collection": "sound_effects",
                    "identity": {"effect_id": "E1"},
                },
                "field_path": ["sound_description"],
                "expected_old_value": effect["sound_description"],
                "new_value": "a quiet greenhouse door creak",
            },
            {
                "operation": "replace_field",
                "target": {
                    "collection": "sound_effects",
                    "identity": {"effect_id": "E1"},
                },
                "field_path": ["intensity"],
                "expected_old_value": "stale-value",
                "new_value": "very_subtle",
            },
        ]

        with self.assertRaisesRegex(AudioReviewError, "Old-value guard failed"):
            _apply_review_changes(
                original,
                changes,
                scenes=[self.scene],
            )

        self.assertEqual(original, self.plan)

