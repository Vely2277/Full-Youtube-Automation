from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from explainer_video.api import ServiceClient
from explainer_video.config import Settings
from explainer_video.renderer import (
    animation_frames,
    fit_image,
    read_color_image,
    read_depth_map,
)
from explainer_video.video import encode_mp4


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="explainer-video",
        description="Generate an image via API (or use a local image), then render its brush-reveal video.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Prompt sent to the configured image-generation API.")
    source.add_argument("--input-image", type=Path, help="Use an existing local image instead.")
    parser.add_argument("--output", type=Path, help="MP4 output path (default: OUTPUT_PATH in .env).")
    parser.add_argument("--source-output", type=Path, help="Path for the normalized source PNG.")
    parser.add_argument("--depth-output", type=Path, help="Path for the normalized depth PNG.")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--depth-threshold", type=float)
    parser.add_argument(
        "--depth-invert",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override depth polarity (use --no-depth-invert to disable inversion).",
    )
    parser.add_argument("--brush-radius", type=int)
    parser.add_argument("--brush-stride", type=int)
    parser.add_argument("--points-per-frame", type=int)
    parser.add_argument(
        "--drawing-duration",
        type=float,
        help="Target duration for the local B&W brush-drawing phase, in seconds.",
    )
    parser.add_argument(
        "--drawing-regions",
        type=int,
        help="Target number of local image regions to draw sequentially.",
    )
    parser.add_argument("--bw-hold-frames", type=int)
    parser.add_argument("--color-wipe-frames", type=int)
    parser.add_argument("--final-hold-frames", type=int)
    parser.add_argument("--show-brush-tip", action="store_true")
    parser.add_argument("--no-wipe-line", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image file: {path}")


def run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    overrides = {
        "output_path": args.output,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "depth_threshold": args.depth_threshold,
        "depth_invert": args.depth_invert,
        "brush_radius": args.brush_radius,
        "brush_stride": args.brush_stride,
        "points_per_frame": args.points_per_frame,
        "drawing_duration_seconds": args.drawing_duration,
        "drawing_region_count": args.drawing_regions,
        "bw_hold_frames": args.bw_hold_frames,
        "color_wipe_frames": args.color_wipe_frames,
        "final_hold_frames": args.final_hold_frames,
    }
    settings = replace(
        settings, **{key: value for key, value in overrides.items() if value is not None}
    )
    settings.validate()
    output_path = settings.output_path.expanduser()
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("Video output path must use the .mp4 extension.")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Choose another --output or pass --overwrite."
        )

    source_output = args.source_output or output_path.with_name(
        f"{output_path.stem}_source.png"
    )
    depth_output = args.depth_output or output_path.with_name(
        f"{output_path.stem}_depth.png"
    )
    if source_output.suffix.lower() != ".png" or depth_output.suffix.lower() != ".png":
        raise ValueError("Source and depth output paths must use the .png extension.")
    resolved_output = output_path.resolve()
    resolved_source = source_output.resolve()
    resolved_depth = depth_output.resolve()
    if resolved_source == resolved_output:
        raise ValueError("Source PNG path must be different from the MP4 output path.")
    if resolved_depth in {resolved_output, resolved_source}:
        raise ValueError("Depth PNG path must be different from the other output paths.")
    if not args.overwrite and (source_output.exists() or depth_output.exists()):
        raise FileExistsError(
            "A source or depth PNG already exists. Choose new paths or pass --overwrite."
        )
    source_path = args.input_image.expanduser() if args.input_image is not None else None
    if source_path is not None:
        if not source_path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {source_path}")
        if source_path.resolve() in {resolved_output, resolved_source, resolved_depth}:
            raise ValueError("Output paths must not overwrite the input image.")

    client = ServiceClient(settings)
    if args.prompt is not None:
        print("Requesting source image...")
        source_bytes = client.generate_image(args.prompt)
        source_name = "generated-source.png"
    else:
        if source_path is None:
            raise ValueError("Provide either --prompt or --input-image.")
        source_bytes = source_path.read_bytes()
        source_name = source_path.name

    color_bgr = fit_image(
        read_color_image(source_bytes), settings.width, settings.height
    )
    _write_png(source_output, color_bgr)
    encoded_ok, encoded_source = cv2.imencode(".png", color_bgr)
    if not encoded_ok:
        raise RuntimeError("Could not encode the normalized source image as PNG.")
    source_png = encoded_source.tobytes()

    print("Requesting depth map...")
    depth_filename = f"{Path(source_name).stem}.png"
    depth_bytes = client.estimate_depth(source_png, depth_filename)
    depth_u8 = read_depth_map(depth_bytes, settings.width, settings.height)
    _write_png(depth_output, depth_u8)

    print("Rendering brush reveal, B&W hold, and color wipe...")
    frames = animation_frames(
        color_bgr,
        depth_u8,
        depth_threshold=settings.depth_threshold,
        depth_invert=settings.depth_invert,
        brush_radius=settings.brush_radius,
        brush_stride=settings.brush_stride,
        points_per_frame=settings.points_per_frame,
        morphology_kernel=settings.morphology_kernel,
        drawing_frames=max(2, round(settings.drawing_duration_seconds * settings.fps)),
        drawing_region_count=settings.drawing_region_count,
        bw_hold_frames=settings.bw_hold_frames,
        color_wipe_frames=settings.color_wipe_frames,
        final_hold_frames=settings.final_hold_frames,
        show_brush_tip=args.show_brush_tip,
        show_wipe_line=not args.no_wipe_line,
    )
    frame_count = encode_mp4(
        frames,
        output_path,
        settings.width,
        settings.height,
        settings.fps,
        overwrite=args.overwrite,
    )
    print(f"Done: {output_path} ({frame_count} frames at {settings.fps} FPS)")
    print(f"Source image: {source_output}")
    print(f"Depth map: {depth_output}")
    return 0


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

