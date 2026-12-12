import copy
import json
import tempfile
import unittest
from pathlib import Path

from explainer_video.audio_plan import (
    AudioPlanError,
    build_messages,
    load_prompt_assets,
    load_smoke_fixture,
    run_audio_smoke_test,
    save_audio_plan,
    save_audio_response,
    validate_audio_plan,
)
from explainer_video.gemma import ChatReply


ROOT = Path(__file__).resolve().parents[1]


def valid_plan() -> dict:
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
                    "soft door hinge",
                    "quiet hinge squeak",
                ],
            }
        ],
        "scene_transition_cues": [],
        "reviewer_notes": [],
    }


def music_section(
    section_id: str,
    start_scene_id: str,
    end_scene_id: str,
    transition_in: str,
    transition_out: str,
) -> dict:
    return {
        "section_id": section_id,
        "start_scene_id": start_scene_id,
        "end_scene_id": end_scene_id,
        "reason": "A restrained cue supports the chapter.",
        "boundary_reason": "It begins and ends at the selected scene boundaries.",
        "mood": "quiet",
        "energy_level": "gentle",
        "transition_in": transition_in,
        "transition_out": transition_out,
        "continues_section_id": None,
        "reuses_section_id": None,
        "search_terms": ["soft ambient piano", "quiet underscore", "gentle score"],
    }


class FakeAudioClient:
    def __init__(self, plan: dict):
        self.plan = plan
        self.request = None

    def complete(self, messages, *, schema_name, schema, temperature=None):
        self.request = {
            "messages": messages,
            "schema_name": schema_name,
            "schema": schema,
            "temperature": temperature,
        }
        return ChatReply(json.dumps(self.plan), "stop")


class AudioPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_prompt_assets(ROOT / "proposed audio prompt.txt")
        cls.fixture = load_smoke_fixture(
            ROOT / "tests" / "fixtures" / "audio_prompt_smoke.json"
        )

    def test_prompt_schema_and_embedded_example_validate(self):
        self.assertEqual(self.assets.schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(self.assets.example_answer["schema_version"], "1.0")
        scene_bridge_count = sum(
            "scene_bridge" in entry.contexts
            for entry in self.assets.transition_catalog.entries.values()
        )
        self.assertGreaterEqual(scene_bridge_count, 20)

    def test_smoke_message_supplies_required_visuals_and_chapter_blocks(self):
        messages = build_messages(self.assets.prompt_text, self.fixture)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        for block in (
            "PROJECT SOUND BRIEF:",
            "REQUEST SCOPE:",
            "MUSIC DIRECTION LOCK:",
            "CARRY-OVER:",
            "OTHER CHAPTERS OUTLINE:",
            "TRANSITION PROMPT:",
            "VISUAL:",
        ):
            self.assertIn(block, messages[1]["content"])
        self.assertIn(
            self.assets.transition_catalog.text,
            messages[1]["content"],
        )
        self.assertEqual(messages[1]["content"].count("VISUAL:"), len(self.fixture["scenes"]))

    def test_valid_plan_checks_against_schema_and_input_evidence(self):
        validate_audio_plan(
            valid_plan(),
            schema=self.assets.schema,
            fixture=self.fixture,
        )

    def test_rejects_phrase_anchor_not_in_voiceover(self):
        plan = valid_plan()
        plan["sound_effects"][0]["anchor"]["phrase"] = "opened the iron gate"
        with self.assertRaisesRegex(AudioPlanError, "phrase anchor"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_rejects_narration_evidence_not_in_voiceover(self):
        plan = valid_plan()
        plan["sound_effects"][0]["narration_evidence"] = "the train arrived"
        with self.assertRaisesRegex(AudioPlanError, "narration_evidence"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_rejects_unknown_scene_and_out_of_scope_ids(self):
        plan = valid_plan()
        plan["sound_effects"][0]["scene_id"] = "S999"
        with self.assertRaisesRegex(AudioPlanError, "unknown scene"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_allows_multiple_distinct_effects_in_one_scene(self):
        fixture = copy.deepcopy(self.fixture)
        fixture["scenes"][0]["voiceover"] = (
            "At dusk, Lila turned the brass key, the door creaked open, "
            "and rain rattled the greenhouse glass."
        )
        plan = valid_plan()
        effects = []
        for effect_id, phrase, description in (
            ("E1", "turned the brass key", "a soft key turn"),
            ("E2", "the door creaked open", "a quiet door hinge creak"),
            ("E3", "rain rattled the greenhouse glass", "rain rattling glass"),
        ):
            effects.append(
                {
                    "effect_id": effect_id,
                    "scene_id": "S101",
                    "source_basis": "narration",
                    "treatment": "narrated_event",
                    "anchor": {"type": "phrase", "phrase": phrase},
                    "narration_evidence": phrase,
                    "visual_detail": None,
                    "reason": f"The narration explicitly describes {phrase}.",
                    "sound_description": description,
                    "target_playback_duration_seconds": 1.0,
                    "intensity": "subtle",
                    "search_terms": [
                        "soft key turn",
                        "quiet door creak",
                        "gentle rain glass",
                    ],
                }
            )
        plan["sound_effects"] = effects

        validate_audio_plan(plan, schema=self.assets.schema, fixture=fixture)

    def test_rejects_duplicate_effect_ids(self):
        plan = valid_plan()
        plan["sound_effects"].append(copy.deepcopy(plan["sound_effects"][0]))
        with self.assertRaisesRegex(AudioPlanError, "IDs must be unique"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_rejects_music_crossfade_across_a_gap(self):
        plan = valid_plan()
        plan["sound_effects"] = []
        plan["music_sections"] = [
            music_section("M1", "S101", "S101", "fade_in", "crossfade"),
            music_section("M2", "S103", "S104", "fade_in", "natural_end"),
        ]
        with self.assertRaisesRegex(AudioPlanError, "next scene"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_requires_matching_music_crossfade_transitions(self):
        plan = valid_plan()
        plan["sound_effects"] = []
        plan["music_sections"] = [
            music_section("M1", "S101", "S101", "fade_in", "crossfade"),
            music_section("M2", "S102", "S104", "fade_in", "natural_end"),
        ]
        with self.assertRaisesRegex(AudioPlanError, "must match"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_allows_a_matched_cut_between_adjacent_ambience_beds(self):
        plan = valid_plan()
        plan["sound_effects"] = []

        def ambience(
            ambience_id,
            scene_id,
            evidence,
            transition_in,
            transition_out,
        ):
            return {
                "ambience_id": ambience_id,
                "start_scene_id": scene_id,
                "end_scene_id": scene_id,
                "source_basis": "narration",
                "narration_evidence": evidence,
                "visual_detail": None,
                "reason": "The environment changes at this boundary.",
                "sound_description": "quiet rain ambience",
                "anchor": {"type": "scene_start", "phrase": None},
                "transition_in": transition_in,
                "transition_out": transition_out,
                "continues_ambience_id": None,
                "search_terms": ["soft rain ambience", "rain on roof", "quiet rainfall"],
            }

        plan["ambience_beds"] = [
            ambience("A1", "S101", "greenhouse door open", "fade_in", "cut"),
            ambience("A2", "S102", "Rain tapped the roof", "cut", "fade_out"),
        ]
        validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_validates_scene_bridge_id_and_adjacent_evidence(self):
        plan = valid_plan()
        plan["sound_effects"] = []
        plan["scene_transition_cues"] = [
            {
                "transition_id": "bridge_soft_whoosh",
                "from_scene_id": "S101",
                "to_scene_id": "S102",
                "source_basis": "narration",
                "narration_evidence": "Rain tapped the roof",
                "visual_detail": None,
                "reason": "The narration shifts from entering to searching in the rain.",
                "sound_description": "a very soft airy whoosh",
                "target_playback_duration_seconds": 1.5,
                "intensity": "very_subtle",
                "search_terms": [
                    "soft airy whoosh",
                    "gentle transition sweep",
                    "quiet cinematic whoosh",
                ],
            }
        ]
        validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

        plan["scene_transition_cues"][0]["transition_id"] = "not_in_catalog"
        with self.assertRaisesRegex(AudioPlanError, "not a scene_bridge ID"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_rejects_nonadjacent_scene_transition_boundary(self):
        plan = valid_plan()
        plan["sound_effects"] = []
        plan["scene_transition_cues"] = [
            {
                "transition_id": "bridge_soft_whoosh",
                "from_scene_id": "S101",
                "to_scene_id": "S103",
                "source_basis": "narration",
                "narration_evidence": "Rain tapped the roof",
                "visual_detail": None,
                "reason": "The narration changes direction.",
                "sound_description": "a restrained airy whoosh",
                "target_playback_duration_seconds": 1.0,
                "intensity": "subtle",
                "search_terms": [
                    "soft airy whoosh",
                    "gentle transition sweep",
                    "quiet cinematic whoosh",
                ],
            }
        ]
        with self.assertRaisesRegex(AudioPlanError, "consecutive scenes"):
            validate_audio_plan(plan, schema=self.assets.schema, fixture=self.fixture)

    def test_smoke_runner_uses_strict_schema_and_validates_reply(self):
        plan = valid_plan()
        client = FakeAudioClient(plan)
        result = run_audio_smoke_test(client, self.assets, self.fixture)
        self.assertEqual(result, plan)
        self.assertEqual(client.request["schema_name"], "audio_plan_smoke_test")
        self.assertEqual(client.request["schema"], self.assets.schema)
        self.assertEqual(client.request["temperature"], 0.3)
        self.assertEqual(client.request["messages"][1]["role"], "user")

    def test_smoke_runner_rejects_schema_invalid_reply(self):
        plan = copy.deepcopy(valid_plan())
        plan["sound_effects"][0]["unexpected"] = True
        client = FakeAudioClient(plan)
        with self.assertRaisesRegex(AudioPlanError, "Schema violation"):
            run_audio_smoke_test(client, self.assets, self.fixture)

    def test_smoke_runner_exposes_raw_reply_before_validation_failure(self):
        plan = valid_plan()
        plan["sound_effects"][0]["anchor"]["phrase"] = "not in the narration"
        client = FakeAudioClient(plan)
        raw_responses = []

        with self.assertRaisesRegex(AudioPlanError, "phrase anchor"):
            run_audio_smoke_test(
                client,
                self.assets,
                self.fixture,
                on_response=lambda reply: raw_responses.append(reply.content),
            )

        self.assertEqual(raw_responses, [json.dumps(plan)])

    def test_saved_audio_responses_preserve_text_and_increment_validation_number(self):
        response = '{ "raw": true }\n'
        with tempfile.TemporaryDirectory() as temp_dir:
            first = save_audio_response(response, Path(temp_dir))
            second = save_audio_response(response, Path(temp_dir))

            self.assertEqual(first.name, "audio_script_validation_1.txt")
            self.assertEqual(second.name, "audio_script_validation_2.txt")
            self.assertEqual(first.read_bytes(), response.encode("utf-8"))
            self.assertEqual(second.read_bytes(), response.encode("utf-8"))

    def test_saved_plan_is_valid_json_and_existing_files_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "nested" / "plan.json"
            saved_path = save_audio_plan(valid_plan(), output_path)
            self.assertEqual(json.loads(saved_path.read_text(encoding="utf-8")), valid_plan())

            with self.assertRaises(FileExistsError):
                save_audio_plan(valid_plan(), output_path)


if __name__ == "__main__":
    unittest.main()
