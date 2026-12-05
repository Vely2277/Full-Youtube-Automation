import unittest

from explainer_video.scene_timing import (
    SceneTimingError,
    align_and_merge_scenes,
)


def _timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def _srt(words: list[str], *, step_ms: int = 1000) -> str:
    blocks = []
    for index, word in enumerate(words):
        start_ms = index * step_ms
        end_ms = start_ms + step_ms
        blocks.append(
            f"{index + 1}\n"
            f"{_timestamp(start_ms)} --> {_timestamp(end_ms)}\n"
            f"{word}"
        )
    return "\n\n".join(blocks)


def _scene(scene_id: str, chapter_index: int, text: str, **updates):
    scene = {
        "scene_id": scene_id,
        "chapter_index": chapter_index,
        "text": text,
        "setting_id": "SET_1",
        "characters": [],
        "state_override": "",
        "visual_description": (
            "Wide shot of the narration's subject in a clear, grounded setting "
            "with purposeful framing and soft light."
        ),
    }
    scene.update(updates)
    return scene


class SceneTimingTests(unittest.TestCase):
    def test_maps_every_word_and_saves_contiguous_scene_ranges(self):
        narration = "We see a large whale. It dives very deep."
        scenes = [
            _scene("S001", 1, "We see a large whale. "),
            _scene("S002", 1, "It dives very deep."),
        ]

        result = align_and_merge_scenes(
            narration,
            _srt(narration.split()),
            scenes,
        )

        self.assertEqual(len(result), 2)
        self.assertEqual("".join(scene["text"] for scene in result), narration)
        self.assertEqual(
            [(scene["start_time_ms"], scene["end_time_ms"]) for scene in result],
            [(0, 5000), (5000, 9000)],
        )
        self.assertEqual(
            [(scene["voiceover_start_ms"], scene["voiceover_end_ms"]) for scene in result],
            [(0, 5000), (5000, 9000)],
        )

    def test_merges_short_scene_into_previous_and_preserves_scene_data(self):
        narration = "One two three four five six seven eight nine ten eleven twelve."
        scenes = [
            _scene("S001", 1, "One two three four five six", characters=["CHAR_1"]),
            _scene(
                "S002",
                1,
                " seven eight",
                setting_id=None,
                characters=["CHAR_2"],
                visual_description="Medium shot of the brief adjacent beat in motion.",
            ),
            _scene("S003", 1, " nine ten eleven twelve."),
        ]

        result = align_and_merge_scenes(
            narration,
            _srt(narration.split()),
            scenes,
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["text"], "One two three four five six seven eight")
        self.assertEqual(result[0]["source_scene_ids"], ["S001", "S002"])
        self.assertEqual(result[0]["characters"], ["CHAR_1", "CHAR_2"])
        self.assertEqual(result[0]["setting_id"], "SET_1")
        self.assertEqual(result[0]["duration_ms"], 8000)
        self.assertIn("adjacent beat", result[0]["visual_description"])
        self.assertEqual(
            "".join(scene["text"] for scene in result),
            narration,
        )

    def test_merges_first_short_scene_forward(self):
        narration = "Short beat. Longer scene has many words now."
        scenes = [
            _scene("S001", 1, "Short beat. "),
            _scene("S002", 1, "Longer scene has many words now."),
        ]

        result = align_and_merge_scenes(
            narration,
            _srt(narration.split(), step_ms=500),
            scenes,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], narration)
        self.assertEqual(result[0]["source_scene_ids"], ["S001", "S002"])
        self.assertEqual(result[0]["duration_ms"], 4000)

    def test_merges_short_scene_across_chapter_boundary(self):
        narration = "The first chapter ends. The next one begins."
        scenes = [
            _scene("S001", 1, "The first chapter ends. "),
            _scene("S002", 2, "The next one begins.", setting_id="SET_2"),
        ]

        result = align_and_merge_scenes(
            narration,
            _srt(narration.split(), step_ms=500),
            scenes,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source_chapter_indices"], [1, 2])
        self.assertEqual(result[0]["source_setting_ids"], ["SET_1", "SET_2"])
        self.assertIsNone(result[0]["setting_id"])
        self.assertEqual(result[0]["text"], narration)

    def test_rejects_mismatched_srt_words(self):
        with self.assertRaisesRegex(SceneTimingError, "differs at word"):
            align_and_merge_scenes(
                "A whale swims.",
                _srt(["A", "dolphin", "swims."]),
                [_scene("S001", 1, "A whale swims.")],
            )

    def test_rejects_non_word_level_srt_cues(self):
        srt = "1\n00:00:00,000 --> 00:00:01,000\nTwo words"
        with self.assertRaisesRegex(SceneTimingError, "exactly one word"):
            align_and_merge_scenes(
                "Two words.",
                srt,
                [_scene("S001", 1, "Two words.")],
            )

    def test_supports_zero_length_word_cue_and_uses_wav_end_for_final_scene(self):
        narration = "The whale swims."
        srt = (
            "1\n00:00:00,000 --> 00:00:00,000\nThe\n\n"
            "2\n00:00:00,000 --> 00:00:01,000\nwhale\n\n"
            "3\n00:00:01,000 --> 00:00:02,500\nswims."
        )
        result = align_and_merge_scenes(
            narration,
            srt,
            [_scene("S001", 1, narration)],
            audio_duration_ms=3000,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["voiceover_end_ms"], 2500)
        self.assertEqual(result[0]["end_time_ms"], 3000)
        self.assertEqual(result[0]["duration_ms"], 3000)

    def test_rejects_single_unmergeable_scene_shorter_than_minimum(self):
        with self.assertRaisesRegex(SceneTimingError, "no adjacent scene"):
            align_and_merge_scenes(
                "One word.",
                _srt(["One", "word."]),
                [_scene("S001", 1, "One word.")],
            )


if __name__ == "__main__":
    unittest.main()
