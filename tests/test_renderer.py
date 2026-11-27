import unittest

import cv2
import numpy as np

from explainer_video.renderer import (
    animation_frames,
    read_depth_map,
    split_depth_masks,
)


class RendererTests(unittest.TestCase):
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
                bw_hold_frames=1,
                color_wipe_frames=1,
                final_hold_frames=0,
            )
        )

        np.testing.assert_array_equal(frames[-2][5, 7], np.array([100, 100, 100]))


if __name__ == "__main__":
    unittest.main()

