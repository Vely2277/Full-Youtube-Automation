from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.measure import regionprops
from skimage.segmentation import slic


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


def segment_image_pieces(
    color_bgr: np.ndarray,
    depth_norm: np.ndarray,
    piece_count: int,
    min_area: int | None = None,
) -> np.ndarray:
    if color_bgr.dtype != np.uint8 or color_bgr.ndim != 3 or color_bgr.shape[2] != 3:
        raise ValueError("Color image must be a uint8 BGR image.")
    if depth_norm.shape != color_bgr.shape[:2] or depth_norm.ndim != 2:
        raise ValueError("Depth array must match the color image dimensions.")
    if not np.isfinite(depth_norm).all() or np.any(depth_norm < 0.0) or np.any(depth_norm > 1.0):
        raise ValueError("Normalized depth values must be finite and between 0 and 1.")
    if piece_count < 1:
        raise ValueError("Piece count must be at least 1.")

    height, width = depth_norm.shape
    rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = rgb2lab(rgb)
    lab[:, :, 0] /= 100.0
    lab[:, :, 1:] = (lab[:, :, 1:] + 128.0) / 255.0
    features = np.dstack((lab, depth_norm.astype(np.float32) * 0.35))

    labels = slic(
        features,
        n_segments=min(piece_count, height * width),
        compactness=0.2,
        sigma=0.5,
        start_label=1,
        convert2lab=False,
        enforce_connectivity=True,
        channel_axis=-1,
    ).astype(np.int32)

    threshold_area = max(4, int(height * width * 0.00008))
    return _merge_small_regions(labels, features, min_area or threshold_area)


def _merge_small_regions(
    labels: np.ndarray, features: np.ndarray, min_area: int
) -> np.ndarray:
    merged = labels.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for _ in range(4):
        regions = regionprops(merged)
        small_regions = [region for region in regions if region.area < min_area]
        if not small_regions:
            break

        flat = merged.ravel()
        max_label = int(flat.max())
        counts = np.bincount(flat, minlength=max_label + 1).astype(np.float64)
        means = np.zeros((max_label + 1, features.shape[2]), dtype=np.float64)
        for channel in range(features.shape[2]):
            sums = np.bincount(
                flat,
                weights=features[:, :, channel].ravel(),
                minlength=max_label + 1,
            )
            means[:, channel] = sums / np.maximum(counts, 1.0)

        changed = False
        for region in sorted(small_regions, key=lambda item: item.area):
            region_mask = (merged == region.label).astype(np.uint8)
            dilated = cv2.dilate(region_mask, kernel)
            neighbor_labels, boundary_counts = np.unique(
                merged[(dilated > 0) & (region_mask == 0)], return_counts=True
            )
            valid = neighbor_labels > 0
            neighbor_labels = neighbor_labels[valid]
            boundary_counts = boundary_counts[valid]
            if neighbor_labels.size == 0:
                continue

            differences = np.linalg.norm(
                means[neighbor_labels] - means[region.label], axis=1
            )
            boundary_bonus = boundary_counts / max(int(boundary_counts.max()), 1)
            target = int(neighbor_labels[np.argmin(differences - 0.05 * boundary_bonus)])
            merged[region_mask > 0] = target
            changed = True
        if not changed:
            break

    return merged


def _composite_bw(
    bw_frame: np.ndarray, revealed_mask: np.ndarray, paper_value: int
) -> np.ndarray:
    canvas = np.full_like(bw_frame, paper_value)
    visible = revealed_mask > 0
    canvas[visible] = bw_frame[visible]
    return canvas


def _ordered_piece_ids(
    labels: np.ndarray, depth_norm: np.ndarray, threshold: float
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    regions = regionprops(labels, intensity_image=depth_norm)
    descriptions = {
        region.label: (
            (int(round(region.centroid[1])), int(round(region.centroid[0]))),
            float(region.intensity_mean),
        )
        for region in regions
    }
    areas = {region.label: int(region.area) for region in regions}
    if not descriptions:
        return [], areas

    diagonal = float(np.hypot(*labels.shape))
    depth_values = np.array(
        [descriptions[label][1] for label in descriptions], dtype=np.float32
    )
    foreground_labels = [
        label
        for label, (_, depth) in descriptions.items()
        if depth >= threshold
    ]
    seed_labels = foreground_labels or list(descriptions)
    center_x = labels.shape[1] / 2.0
    center_y = labels.shape[0] / 2.0
    selected = min(
        seed_labels,
        key=lambda label: (
            np.hypot(
                descriptions[label][0][0] - center_x,
                descriptions[label][0][1] - center_y,
            )
            - descriptions[label][1] * diagonal * 0.25
        ),
    )
    order = [selected]
    remaining = set(descriptions) - {selected}
    current_point, current_depth = descriptions[selected]
    previous_y = current_point[1]
    row_run = 1
    typical_region_size = np.sqrt(np.mean(list(areas.values())))
    row_change_distance = max(1.0, typical_region_size * 0.45)

    while remaining:
        candidates = remaining
        if row_run >= 2:
            alternate_rows = {
                label
                for label in remaining
                if abs(descriptions[label][0][1] - previous_y) >= row_change_distance
            }
            if alternate_rows:
                candidates = alternate_rows

        def cost(label: int) -> float:
            point, depth = descriptions[label]
            distance = np.hypot(
                point[0] - current_point[0], point[1] - current_point[1]
            )
            depth_cost = abs(depth - current_depth) * diagonal * 0.25
            depth_priority = depth * diagonal * 0.08
            return float(distance + depth_cost - depth_priority)

        selected = min(candidates, key=cost)
        order.append(selected)
        remaining.remove(selected)
        current_point, current_depth = descriptions[selected]
        if abs(current_point[1] - previous_y) < row_change_distance:
            row_run += 1
        else:
            row_run = 1
        previous_y = current_point[1]

    return order, areas


def _edge_strokes(edge_mask: np.ndarray, stride: int) -> list[np.ndarray]:
    contours, _ = cv2.findContours(
        edge_mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    strokes: list[np.ndarray] = []
    for contour in sorted(
        contours, key=lambda item: cv2.arcLength(item, False), reverse=True
    ):
        points = contour.reshape(-1, 2)
        if len(points) < 4:
            continue
        sampled = points[::stride]
        if len(sampled) == 1 and len(points) > 1:
            sampled = points[[0, -1]]
        if len(sampled) > 1:
            strokes.append(sampled.astype(np.int32))
    return strokes


def _split_fill_path(
    points: np.ndarray, direction: np.ndarray, max_gap: float
) -> list[np.ndarray]:
    if len(points) < 2:
        return []
    projected = points.astype(np.float32) @ direction
    gaps = np.flatnonzero(np.abs(np.diff(projected)) > max_gap) + 1
    return [
        part.astype(np.int32)
        for part in np.split(points, gaps)
        if len(part) >= 2
    ]


def _fill_strokes(
    region_mask: np.ndarray, stride: int, brush_radius: int
) -> list[np.ndarray]:
    ys, xs = np.nonzero(region_mask)
    if len(xs) < 2:
        return []
    points = np.column_stack((xs, ys)).astype(np.float32)
    center = points.mean(axis=0)
    covariance = np.cov(points - center, rowvar=False)
    _, vectors = np.linalg.eigh(covariance)
    direction = vectors[:, -1]
    if direction[0] < 0 or (abs(direction[0]) < 1e-6 and direction[1] < 0):
        direction = -direction
    normal = np.array((-direction[1], direction[0]), dtype=np.float32)
    along = points @ direction
    across = points @ normal
    spacing = max(2.0, brush_radius * 1.25)
    band_ids = np.floor((across - across.min()) / spacing).astype(np.int32)
    strokes: list[np.ndarray] = []

    for band in np.unique(band_ids):
        band_points = points[band_ids == band]
        band_along = band_points @ direction
        order = np.argsort(band_along)
        if int(band) % 2:
            order = order[::-1]
        sampled = band_points[order][::stride]
        if len(sampled) == 1 and len(band_points) > 1:
            sampled = band_points[order][[0, -1]]
        strokes.extend(
            _split_fill_path(
                sampled,
                direction,
                max(float(brush_radius * 4), float(stride * 3)),
            )
        )
    return strokes


def _piece_strokes(
    region_mask: np.ndarray,
    edge_map: np.ndarray,
    stride: int,
    brush_radius: int,
) -> list[np.ndarray]:
    edges = cv2.bitwise_and(edge_map, region_mask)
    return _edge_strokes(edges, stride) + _fill_strokes(
        region_mask, stride, brush_radius
    )


def _draw_stroke_prefix(
    revealed_mask: np.ndarray,
    region_mask: np.ndarray,
    strokes: list[np.ndarray],
    point_count: int,
    brush_radius: int,
) -> tuple[int, int] | None:
    stamp = np.zeros_like(revealed_mask)
    remaining = point_count
    last_point: tuple[int, int] | None = None
    thickness = max(1, brush_radius * 2)

    for stroke in strokes:
        if remaining <= 0:
            break
        count = min(len(stroke), remaining)
        points = stroke[:count].reshape(-1, 1, 2)
        if count == 1:
            x, y = map(int, points[0, 0])
            cv2.circle(stamp, (x, y), brush_radius, 255, thickness=-1)
        else:
            cv2.polylines(
                stamp,
                [points],
                isClosed=False,
                color=255,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
        last_point = tuple(map(int, points[-1, 0]))
        remaining -= count

    stamp = cv2.bitwise_and(stamp, region_mask)
    cv2.bitwise_or(revealed_mask, stamp, dst=revealed_mask)
    return last_point


def _allocate_piece_frames(
    areas: dict[int, int], piece_ids: list[int], frame_count: int
) -> dict[int, int]:
    if not piece_ids:
        return {}
    pause_frames = len(piece_ids) - 1
    available = frame_count - pause_frames
    base = min(2, available // len(piece_ids))
    base = max(1, base)
    allocation = {label: base for label in piece_ids}
    remaining = available - base * len(piece_ids)
    if remaining <= 0:
        return allocation

    weights = np.array([np.sqrt(areas[label]) for label in piece_ids], dtype=np.float64)
    exact = remaining * weights / weights.sum()
    extras = np.floor(exact).astype(int)
    for label, extra in zip(piece_ids, extras):
        allocation[label] += int(extra)
    remainder = remaining - int(extras.sum())
    priority = np.argsort(-(exact - extras))
    for index in priority[:remainder]:
        allocation[piece_ids[int(index)]] += 1
    return allocation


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


def animation_phase_frame_counts(
    start_time_ms: int, end_time_ms: int, fps: int
) -> tuple[int, int, int, int]:
    if start_time_ms < 0 or end_time_ms <= start_time_ms:
        raise ValueError(
            "Scene render timing must have a nonnegative start and positive duration."
        )
    if fps <= 0:
        raise ValueError("FPS must be greater than zero.")

    duration_ms = end_time_ms - start_time_ms
    if duration_ms < 3000:
        raise ValueError(
            "Scene durations shorter than 3 seconds must be merged before rendering."
        )
    if duration_ms < 4500:
        percentages = (40, 15, 17, 28)
    elif duration_ms <= 8000:
        percentages = (35, 13, 27, 25)
    else:
        percentages = (32, 13, 27, 28)

    start_frame = (start_time_ms * fps + 500) // 1000
    end_frame = (end_time_ms * fps + 500) // 1000
    total_frames = end_frame - start_frame
    if total_frames <= 0:
        raise ValueError("Scene timing is shorter than one render frame.")

    weighted_frames = [total_frames * percentage for percentage in percentages]
    phase_frames = [weighted // 100 for weighted in weighted_frames]
    remaining_frames = total_frames - sum(phase_frames)
    remainder_order = sorted(
        range(len(percentages)),
        key=lambda index: weighted_frames[index] % 100,
        reverse=True,
    )
    for index in remainder_order[:remaining_frames]:
        phase_frames[index] += 1

    if phase_frames[0] < 2 or phase_frames[2] < 1:
        raise ValueError(
            f"Scene duration {duration_ms} ms at {fps} FPS leaves too few "
            "frames for drawing and the color wipe."
        )
    return (
        phase_frames[0],
        phase_frames[1],
        phase_frames[2],
        phase_frames[3],
    )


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
    drawing_frames: int = 120,
    drawing_region_count: int = 40,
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
    if depth_u8.dtype != np.uint8:
        raise ValueError("Depth map must be a uint8 grayscale image.")
    if not 0 <= paper_value <= 255:
        raise ValueError("Paper value must be between 0 and 255.")
    if points_per_frame < 1:
        raise ValueError("Points per frame must be at least 1.")
    if morphology_kernel < 1 or morphology_kernel % 2 == 0:
        raise ValueError("Morphology kernel must be a positive odd number.")
    if drawing_frames < 2:
        raise ValueError("Drawing frame count must be at least 2.")
    if drawing_region_count < 1:
        raise ValueError("Drawing region count must be at least 1.")

    depth_norm = depth_u8.astype(np.float32) / 255.0
    if depth_invert:
        depth_norm = 1.0 - depth_norm
    depth_for_segmentation = cv2.medianBlur(
        depth_u8 if not depth_invert else 255 - depth_u8,
        morphology_kernel,
    ).astype(np.float32) / 255.0
    max_pieces_for_duration = max(1, drawing_frames // 3)
    piece_count = min(drawing_region_count, max_pieces_for_duration)
    labels = segment_image_pieces(
        color_bgr, depth_for_segmentation, piece_count
    )
    piece_ids, areas = _ordered_piece_ids(labels, depth_norm, depth_threshold)
    if not piece_ids:
        labels = np.ones((height, width), dtype=np.int32)
        piece_ids, areas = _ordered_piece_ids(labels, depth_norm, depth_threshold)

    bw_frame = make_bw_frame(color_bgr)
    softened_gray = cv2.GaussianBlur(
        cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0
    )
    edge_map = cv2.Canny(softened_gray, 55, 145)
    path_stride = max(
        1,
        min(
            brush_stride,
            int(
                np.ceil(
                    np.sqrt(
                        (width * height)
                        / max(points_per_frame * drawing_frames, 1)
                    )
                )
            ),
        ),
    )
    piece_frame_count = drawing_frames - 1
    frame_allocations = _allocate_piece_frames(
        areas, piece_ids, piece_frame_count
    )
    revealed = np.zeros((height, width), dtype=np.uint8)
    paper = np.full_like(color_bgr, paper_value)
    yield paper

    for piece_index, piece_id in enumerate(piece_ids):
        region_mask = (labels == piece_id).astype(np.uint8) * 255
        strokes = _piece_strokes(
            region_mask, edge_map, path_stride, brush_radius
        )
        total_points = sum(len(stroke) for stroke in strokes)
        local_frames = frame_allocations[piece_id]
        for local_index in range(local_frames):
            progress = (local_index + 1) / local_frames
            progress = progress * progress * (3.0 - 2.0 * progress)
            point_count = max(1, int(np.ceil(total_points * progress)))
            last_point = _draw_stroke_prefix(
                revealed, region_mask, strokes, point_count, brush_radius
            )
            if local_index == local_frames - 1:
                revealed[region_mask > 0] = 255

            frame = _composite_bw(bw_frame, revealed, paper_value)
            if show_brush_tip and last_point is not None:
                cv2.circle(
                    frame,
                    last_point,
                    brush_radius + 2,
                    (20, 20, 20),
                    thickness=1,
                )
                cv2.circle(frame, last_point, 2, (255, 255, 255), thickness=-1)
            yield frame

        if piece_index < len(piece_ids) - 1:
            yield _composite_bw(bw_frame, revealed, paper_value)

    completed_bw = bw_frame.copy()
    for _ in range(bw_hold_frames):
        yield completed_bw.copy()
    yield from _color_wipe_frames(color_bgr, completed_bw, color_wipe_frames, show_wipe_line)
    for _ in range(final_hold_frames):
        yield color_bgr.copy()

