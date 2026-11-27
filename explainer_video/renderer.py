from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np


def read_color_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("The source image is empty.")
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("The source image could not be decoded.") from exc
    if image is None or image.size == 0:
        raise ValueError("The image API or input file did not contain a decodable image.")
    return image


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.shape[1] == width and image.shape[0] == height:
        return image.copy()
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)


def read_depth_map(depth_bytes: bytes, width: int, height: int) -> np.ndarray:
    if not depth_bytes:
        raise ValueError("The depth API returned an empty response.")
    encoded = np.frombuffer(depth_bytes, dtype=np.uint8)
    try:
        depth = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    except cv2.error as exc:
        raise ValueError("The depth map could not be decoded.") from exc
    if depth is None or depth.size == 0:
        raise ValueError("The depth API did not return a decodable grayscale image.")
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_CUBIC)
    return depth


def split_depth_masks(
    depth_u8: np.ndarray,
    threshold: float,
    invert: bool = False,
    morphology_kernel: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    if depth_u8.ndim != 2 or depth_u8.dtype != np.uint8:
        raise ValueError("Depth map must be a two-dimensional uint8 grayscale array.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Depth threshold must be between 0.0 and 1.0.")
    if morphology_kernel < 1 or morphology_kernel % 2 == 0:
        raise ValueError("Morphology kernel must be a positive odd number.")

    normalized = depth_u8.astype(np.float32) / 255.0
    if invert:
        normalized = 1.0 - normalized
    foreground = (normalized >= threshold).astype(np.uint8) * 255
    if morphology_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morphology_kernel, morphology_kernel)
        )
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    background = cv2.bitwise_not(foreground)
    return foreground, background


def make_bw_frame(color_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
    softened = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(softened, 55, 145)
    bw = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    bw[edges > 0] = (18, 18, 18)
    return bw


def _ordered_points(mask: np.ndarray, stride: int) -> list[tuple[int, int]]:
    height, width = mask.shape
    step = max(1, stride)
    points: list[tuple[int, int]] = []
    for band_index, y0 in enumerate(range(0, height, step)):
        band_points: list[tuple[int, int]] = []
        y1 = min(height, y0 + step)
        for x0 in range(0, width, step):
            x1 = min(width, x0 + step)
            tile = mask[y0:y1, x0:x1]
            ys, xs = np.nonzero(tile)
            if len(xs) == 0:
                continue
            center_x = (x1 - x0 - 1) / 2.0
            center_y = (y1 - y0 - 1) / 2.0
            nearest = np.argmin((xs - center_x) ** 2 + (ys - center_y) ** 2)
            band_points.append((x0 + int(xs[nearest]), y0 + int(ys[nearest])))
        if band_index % 2:
            band_points.reverse()
        points.extend(band_points)
    return points


def _composite_bw(
    bw_frame: np.ndarray, revealed_mask: np.ndarray, paper_value: int
) -> np.ndarray:
    canvas = np.full_like(bw_frame, paper_value)
    visible = revealed_mask > 0
    canvas[visible] = bw_frame[visible]
    return canvas


def _draw_pass(
    active_mask: np.ndarray,
    bw_frame: np.ndarray,
    revealed_mask: np.ndarray,
    radius: int,
    stride: int,
    points_per_frame: int,
    paper_value: int,
    show_brush_tip: bool,
) -> Iterator[np.ndarray]:
    points = _ordered_points(active_mask, stride)
    if not points:
        return

    height, width = active_mask.shape
    for offset in range(0, len(points), points_per_frame):
        batch = points[offset : offset + points_per_frame]
        stamped = np.zeros((height, width), dtype=np.uint8)
        for x, y in batch:
            cv2.circle(stamped, (x, y), radius, 255, thickness=-1)
        stamped = cv2.bitwise_and(stamped, active_mask)
        cv2.bitwise_or(revealed_mask, stamped, dst=revealed_mask)
        if offset + points_per_frame >= len(points):
            revealed_mask[active_mask > 0] = 255

        frame = _composite_bw(bw_frame, revealed_mask, paper_value)
        if show_brush_tip:
            x, y = batch[-1]
            cv2.circle(frame, (x, y), radius + 2, (20, 20, 20), thickness=1)
            cv2.circle(frame, (x, y), 2, (255, 255, 255), thickness=-1)
        yield frame


def _color_wipe_frames(
    color_bgr: np.ndarray,
    bw_frame: np.ndarray,
    frame_count: int,
    show_wipe_line: bool,
) -> Iterator[np.ndarray]:
    height, width = color_bgr.shape[:2]
    for frame_index in range(1, frame_count + 1):
        progress = frame_index / frame_count
        eased = progress * progress * (3.0 - 2.0 * progress)
        wipe_y = min(height, int(round(height * eased)))
        frame = bw_frame.copy()
        frame[:wipe_y] = color_bgr[:wipe_y]
        if show_wipe_line and 0 < wipe_y < height:
            frame[max(0, wipe_y - 2) : wipe_y] = (45, 45, 45)
            frame[wipe_y : min(height, wipe_y + 2)] = (245, 245, 245)
        if frame_index == frame_count:
            frame = color_bgr.copy()
        yield frame


def animation_frames(
    color_bgr: np.ndarray,
    depth_u8: np.ndarray,
    *,
    depth_threshold: float,
    depth_invert: bool,
    brush_radius: int,
    brush_stride: int,
    points_per_frame: int,
    morphology_kernel: int,
    bw_hold_frames: int,
    color_wipe_frames: int,
    final_hold_frames: int,
    show_brush_tip: bool = False,
    show_wipe_line: bool = True,
    paper_value: int = 248,
) -> Iterator[np.ndarray]:
    height, width = color_bgr.shape[:2]
    if color_bgr.shape != (height, width, 3) or color_bgr.dtype != np.uint8:
        raise ValueError("Color image must be a uint8 BGR image.")
    if depth_u8.shape != (height, width):
        raise ValueError("Color image and depth map dimensions must match.")
    if not 0 <= paper_value <= 255:
        raise ValueError("Paper value must be between 0 and 255.")

    foreground, background = split_depth_masks(
        depth_u8, depth_threshold, depth_invert, morphology_kernel
    )
    bw_frame = make_bw_frame(color_bgr)
    revealed = np.zeros((height, width), dtype=np.uint8)
    paper = np.full_like(color_bgr, paper_value)
    yield paper

    for region in (foreground, background):
        yield from _draw_pass(
            region,
            bw_frame,
            revealed,
            brush_radius,
            brush_stride,
            points_per_frame,
            paper_value,
            show_brush_tip,
        )

    completed_bw = _composite_bw(bw_frame, revealed, paper_value)
    for _ in range(bw_hold_frames):
        yield completed_bw.copy()
    yield from _color_wipe_frames(color_bgr, completed_bw, color_wipe_frames, show_wipe_line)
    for _ in range(final_hold_frames):
        yield color_bgr.copy()

