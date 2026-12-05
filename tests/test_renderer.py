import unittest

import cv2
import numpy as np

from explainer_video.renderer import (
    _ordered_piece_ids,
    animation_frames,
    animation_phase_frame_counts,
    make_bw_frame,
    read_depth_map,
    segment_image_pieces,
    split_depth_masks,
)


class RendererTests(unittest.TestCase):
    def test_animation_phase_percentages_fill_srt_frame_budget_by_tier(self):
        examples = (
            (0, 3000, (29, 11, 12, 20)),
            (0, 4500, (38, 14, 29, 27)),
            (0, 5000, (42, 16, 32, 30)),
            (0, 8000, (67, 25, 52, 48)),
            (0, 8030, (62, 25, 52, 54)),
            (0, 10000, (77, 31, 65, 67)),
            (0, 12000, (92, 37, 78, 81)),
            (4920, 12240, (62, 23, 47, 44)),
        )

        for start_ms, end_ms, expected in examples:
            with self.subTest(start_ms=start_ms, end_ms=end_ms):
                counts = animation_phase_frame_counts(start_ms, end_ms, fps=24)
                start_frame = (start_ms * 24 + 500) // 1000
                end_frame = (end_ms * 24 + 500) // 1000

                self.assertEqual(counts, expected)
                self.assertEqual(sum(counts), end_frame - start_frame)

    def test_animation_phase_frame_budget_rejects_timing_with_too_few_frames(self):
        with self.assertRaisesRegex(ValueError, "too few frames"):
            animation_phase_frame_counts(0, 3000, fps=1)
        with self.assertRaisesRegex(ValueError, "shorter than 3 seconds"):
            animation_phase_frame_counts(0, 2999, fps=24)

    def test_depth_masks_are_complementary_and_threshold_polarity_is_explicit(self):
        depth = np.array([[0, 255], [64, 192]], dtype=np.uint8)

        foreground, background = split_depth_masks(
            depth, threshold=0.5, invert=False, morphology_kernel=1
        )

        np.testing.assert_array_equal(
            foreground > 0, np.array([[False, True], [False, True]])
        )
        np.testing.assert_array_equal(
            foreground > 0, np.logical_not(background > 0)
        )

        inverted, _ = split_depth_masks(
            depth, threshold=0.5, invert=True, morphology_kernel=1
        )
        np.testing.assert_array_equal(inverted > 0, depth < 128)

    def test_depth_map_is_resized_to_source_dimensions(self):
        original = np.arange(16, dtype=np.uint8).reshape((4, 4))
        success, encoded = cv2.imencode(".png", original)
        self.assertTrue(success)

        resized = read_depth_map(encoded.tobytes(), width=8, height=6)

        self.assertEqual(resized.shape, (6, 8))
        self.assertEqual(resized.dtype, np.uint8)

    def test_final_render_frame_is_exact_source_for_empty_and_full_foreground(self):
        height, width = 18, 32
        color = np.zeros((height, width, 3), dtype=np.uint8)
        color[:, :, 0] = np.arange(width, dtype=np.uint8)
        color[:, :, 1] = 100
        color[:, :, 2] = 220

        for depth_value in (0, 255):
            with self.subTest(depth_value=depth_value):
                depth = np.full((height, width), depth_value, dtype=np.uint8)
                frames = list(
                    animation_frames(
                        color,
                        depth,
                        depth_threshold=0.5,
                        depth_invert=False,
                        brush_radius=2,
                        brush_stride=2,
                        points_per_frame=32,
                        morphology_kernel=1,
                        drawing_frames=8,
                        drawing_region_count=4,
                        bw_hold_frames=0,
                        color_wipe_frames=3,
                        final_hold_frames=0,
                    )
                )

                self.assertGreater(len(frames), 1)
                self.assertEqual(frames[-1].shape, color.shape)
                np.testing.assert_array_equal(frames[-1], color)
                self.assertTrue(all(frame.dtype == np.uint8 for frame in frames))

    def test_sparse_foreground_pixels_are_not_skipped_by_brush_stride(self):
        height, width = 18, 32
        color = np.full((height, width, 3), 100, dtype=np.uint8)
        depth = np.zeros((height, width), dtype=np.uint8)
        depth[5, 7] = 255

        frames = list(
            animation_frames(
                color,
                depth,
                depth_threshold=0.5,
                depth_invert=False,
                brush_radius=2,
                brush_stride=4,
                points_per_frame=32,
                morphology_kernel=1,
                drawing_frames=8,
                drawing_region_count=4,
                bw_hold_frames=1,
                color_wipe_frames=1,
                final_hold_frames=0,
            )
        )

        np.testing.assert_array_equal(frames[-2][5, 7], np.array([100, 100, 100]))

    def test_slic_pieces_partition_the_frame(self):
        height, width = 36, 64
        color = np.zeros((height, width, 3), dtype=np.uint8)
        color[:, : width // 2] = (30, 60, 220)
        color[:, width // 2 :] = (220, 180, 40)
        depth = np.zeros((height, width), dtype=np.float32)
        depth[:, width // 2 :] = 1.0

        labels = segment_image_pieces(color, depth, piece_count=8, min_area=4)

        self.assertEqual(labels.shape, (height, width))
        self.assertTrue(np.all(labels > 0))
        self.assertGreater(len(np.unique(labels)), 1)
        boundary_alignment = np.mean(labels[:, width // 2 - 1] != labels[:, width // 2])
        self.assertGreater(boundary_alignment, 0.95)

    def test_slic_piece_boundaries_follow_curved_image_edges(self):
        height = width = 96
        yy, xx = np.ogrid[:height, :width]
        object_mask = (xx - 49) ** 2 + (yy - 47) ** 2 <= 23**2
        color = np.full((height, width, 3), (220, 180, 40), dtype=np.uint8)
        color[object_mask] = (30, 60, 220)
        depth = np.zeros((height, width), dtype=np.float32)
        depth[object_mask] = 1.0

        labels = segment_image_pieces(color, depth, piece_count=16, min_area=4)
        horizontal_edges = object_mask[:, 1:] != object_mask[:, :-1]
        vertical_edges = object_mask[1:, :] != object_mask[:-1, :]
        boundary_alignment = np.concatenate(
            (
                (labels[:, 1:] != labels[:, :-1])[horizontal_edges],
                (labels[1:, :] != labels[:-1, :])[vertical_edges],
            )
        ).mean()

        self.assertGreater(boundary_alignment, 0.9)

    def test_depth_order_interleaves_rows_instead_of_sweeping_a_band(self):
        labels = np.zeros((40, 80), dtype=np.int32)
        depth = np.zeros((40, 80), dtype=np.float32)
        label = 1
        for row in range(4):
            for column in range(8):
                labels[row * 10 : (row + 1) * 10, column * 10 : (column + 1) * 10] = label
                label += 1
        depth[30:, :] = 0.9

        order, _ = _ordered_piece_ids(labels, depth, threshold=0.55)
        row_centers = {
            int(round(np.mean(np.nonzero(labels == piece_id)[0]) / 10))
            for piece_id in order[:4]
        }

        self.assertGreater(len(row_centers), 1)

    def test_drawing_is_local_and_uses_a_fixed_frame_budget(self):
        height, width = 36, 64
        color = np.full((height, width, 3), 225, dtype=np.uint8)
        color[8:28, 10:25] = (25, 30, 220)
        color[12:30, 40:54] = (30, 190, 60)
        depth = np.zeros((height, width), dtype=np.uint8)
        depth[8:30, 10:25] = 220
        depth[12:30, 40:54] = 140

        frames = list(
            animation_frames(
                color,
                depth,
                depth_threshold=0.5,
                depth_invert=False,
                brush_radius=2,
                brush_stride=2,
                points_per_frame=64,
                morphology_kernel=1,
                drawing_frames=12,
                drawing_region_count=6,
                bw_hold_frames=1,
                color_wipe_frames=3,
                final_hold_frames=1,
            )
        )

        self.assertEqual(len(frames), 12 + 1 + 3 + 1)
        changed = np.any(frames[1] != frames[0], axis=2)
        ys, xs = np.nonzero(changed)
        self.assertGreater(len(xs), 0)
        self.assertLess(len(xs), height * width // 2)
        self.assertLess(int(xs.max() - xs.min()), width * 3 // 4)
        np.testing.assert_array_equal(frames[12], make_bw_frame(color))
        np.testing.assert_array_equal(frames[-1], color)


if __name__ == "__main__":
    unittest.main()

