from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _integer(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _number(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc


def _boolean(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false.")


def _optional_string(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


@dataclass(frozen=True)
class Settings:
    image_api_path: str
    image_model: str
    depth_api_base_url: str | None
    depth_api_path: str
    depth_api_token: str | None
    tts_api_base_url: str | None
    gemma_api_base_url: str | None
    gemma_api_token: str | None
    gemma_model: str
    gemma_projects_dir: Path
    gemma_api_timeout_seconds: float
    gemma_words_per_minute: float
    api_timeout_seconds: float
    output_path: Path
    width: int
    height: int
    fps: int
    depth_threshold: float
    depth_invert: bool
    brush_radius: int
    brush_stride: int
    points_per_frame: int
    morphology_kernel: int
    drawing_duration_seconds: float
    drawing_region_count: int
    bw_hold_frames: int
    color_wipe_frames: int
    final_hold_frames: int

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        settings = cls(
            image_api_path=os.getenv("IMAGE_API_PATH", "/image-generation").strip(),
            image_model=os.getenv(
                "IMAGE_MODEL", "unsloth/Z-Image-Turbo"
            ).strip(),
            depth_api_base_url=_optional_string("DEPTH_API_BASE_URL"),
            depth_api_path=os.getenv("DEPTH_API_PATH", "/depth-checker").strip(),
            depth_api_token=_optional_string("DEPTH_API_TOKEN"),
            tts_api_base_url=_optional_string("TTS_API_BASE_URL"),
            gemma_api_base_url=_optional_string("GEMMA_API_BASE_URL"),
            gemma_api_token=_optional_string("GEMMA_API_TOKEN"),
            gemma_model=os.getenv("GEMMA_MODEL", "gemma-4").strip(),
            gemma_projects_dir=Path(
                os.getenv("GEMMA_PROJECTS_DIR", "workspace/gemma_projects")
            ).expanduser(),
            gemma_api_timeout_seconds=_number("GEMMA_API_TIMEOUT_SECONDS", 600.0),
            gemma_words_per_minute=_number("GEMMA_WORDS_PER_MINUTE", 145.0),
            api_timeout_seconds=_number("API_TIMEOUT_SECONDS", 120.0),
            output_path=Path(os.getenv("OUTPUT_PATH", "output.mp4")).expanduser(),
            width=_integer("WIDTH", 1024),
            height=_integer("HEIGHT", 576),
            fps=_integer("FPS", 24),
            depth_threshold=_number("DEPTH_THRESHOLD", 0.55),
            depth_invert=_boolean("DEPTH_INVERT", False),
            brush_radius=_integer("BRUSH_RADIUS", 5),
            brush_stride=_integer("BRUSH_STRIDE", 4),
            points_per_frame=_integer("POINTS_PER_FRAME", 1200),
            morphology_kernel=_integer("MORPHOLOGY_KERNEL", 3),
            drawing_duration_seconds=_number("DRAWING_DURATION_SECONDS", 5.0),
            drawing_region_count=_integer("DRAWING_REGION_COUNT", 40),
            bw_hold_frames=_integer("BW_HOLD_FRAMES", 24),
            color_wipe_frames=_integer("COLOR_WIPE_FRAMES", 48),
            final_hold_frames=_integer("FINAL_HOLD_FRAMES", 12),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.image_api_path:
            raise ValueError("IMAGE_API_PATH cannot be empty.")
        if not self.depth_api_path:
            raise ValueError("DEPTH_API_PATH cannot be empty.")
        if not self.image_model:
            raise ValueError("IMAGE_MODEL cannot be empty.")
        if not self.gemma_model:
            raise ValueError("GEMMA_MODEL cannot be empty.")
        if self.width < 2 or self.height < 2 or self.width % 2 or self.height % 2:
            raise ValueError("WIDTH and HEIGHT must be positive even numbers for yuv420p.")
        if self.width * 9 != self.height * 16:
            raise ValueError("WIDTH and HEIGHT must have a 16:9 aspect ratio.")
        if self.fps <= 0:
            raise ValueError("FPS must be greater than zero.")
        if not 0.0 <= self.depth_threshold <= 1.0:
            raise ValueError("DEPTH_THRESHOLD must be between 0.0 and 1.0.")
        if self.brush_radius < 1:
            raise ValueError("BRUSH_RADIUS must be at least 1.")
        if self.brush_stride < 1 or self.points_per_frame < 1:
            raise ValueError("BRUSH_STRIDE and POINTS_PER_FRAME must be at least 1.")
        if self.morphology_kernel < 1:
            raise ValueError("MORPHOLOGY_KERNEL must be at least 1.")
        if self.morphology_kernel % 2 == 0:
            raise ValueError("MORPHOLOGY_KERNEL must be odd.")
        if self.drawing_duration_seconds <= 0:
            raise ValueError("DRAWING_DURATION_SECONDS must be greater than zero.")
        if self.drawing_region_count < 1:
            raise ValueError("DRAWING_REGION_COUNT must be at least 1.")
        if min(self.bw_hold_frames, self.color_wipe_frames, self.final_hold_frames) < 0:
            raise ValueError("Animation hold and wipe frame counts cannot be negative.")
        if self.color_wipe_frames < 1:
            raise ValueError("COLOR_WIPE_FRAMES must be at least 1.")
        if self.api_timeout_seconds <= 0:
            raise ValueError("API_TIMEOUT_SECONDS must be greater than zero.")
        if self.gemma_api_timeout_seconds <= 0:
            raise ValueError("GEMMA_API_TIMEOUT_SECONDS must be greater than zero.")
        if self.gemma_words_per_minute <= 0:
            raise ValueError("GEMMA_WORDS_PER_MINUTE must be greater than zero.")

