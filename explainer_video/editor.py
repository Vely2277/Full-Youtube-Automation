from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import imageio_ffmpeg

from explainer_video.config import Settings
from explainer_video.scene_timing import wav_duration_ms


FINAL_VIDEO_FILENAME = "09_final_video.mp4"
_SCENE_ID_PATTERN = re.compile(r"S\d{3}\Z")
_SCENE_FIELDS = (
    "scene_id",
    "chapter_index",
    "start_time_ms",
    "end_time_ms",
    "duration_ms",
)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {path}") from exc


def _project_file(project_dir: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"Completed TTS job is missing its {label} path.")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Saved TTS {label} path must stay inside the project.")
    project_root = project_dir.resolve()
    resolved = (project_root / relative_path).resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError(f"Saved TTS {label} path must stay inside the project.")
    if not resolved.is_file():
        raise FileNotFoundError(f"Saved TTS {label} file is missing: {resolved}")
    return resolved


def _scene_asset_path(project_dir: Path, scene: dict[str, Any]) -> Path:
    scene_id = scene.get("scene_id")
    chapter_index = scene.get("chapter_index")
    if not isinstance(scene_id, str) or not _SCENE_ID_PATTERN.fullmatch(scene_id):
        raise ValueError("Timed scene manifest contains an invalid scene ID.")
    if (
        isinstance(chapter_index, bool)
        or not isinstance(chapter_index, int)
        or chapter_index < 1
    ):
        raise ValueError(f"Scene {scene_id} has an invalid chapter index.")
    return (
        project_dir
        / "08_scene_assets"
        / f"C{chapter_index:02d}_{scene_id}"
    )


def _scene_frame_count(scene: dict[str, Any], fps: int) -> int:
    start_ms = scene.get("start_time_ms")
    end_ms = scene.get("end_time_ms")
    duration_ms = scene.get("duration_ms")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in (start_ms, end_ms, duration_ms)
    ):
        raise ValueError(
            f"Scene {scene.get('scene_id')} has invalid timing values."
        )
    if start_ms < 0 or end_ms <= start_ms or duration_ms != end_ms - start_ms:
        raise ValueError(
            f"Scene {scene.get('scene_id')} has an invalid timed duration."
        )
    return round(end_ms * fps / 1000) - round(start_ms * fps / 1000)


def _verify_scene_clip(
    video_path: Path,
    scene: dict[str, Any],
    settings: Settings,
) -> int:
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise FileNotFoundError(f"Rendered scene clip is missing: {video_path}")
    expected_frames = _scene_frame_count(scene, settings.fps)
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open rendered scene clip: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if (width, height) != (settings.width, settings.height):
        raise ValueError(
            f"Scene clip {video_path} is {width}x{height}; expected "
            f"{settings.width}x{settings.height}."
        )
    if abs(fps - settings.fps) > 0.01:
        raise ValueError(
            f"Scene clip {video_path} is {fps:g} FPS; expected {settings.fps}."
        )
    if frame_count != expected_frames:
        raise ValueError(
            f"Scene clip {video_path} has {frame_count} frames; its timestamps "
            f"require {expected_frames}."
        )
    return expected_frames


def _concat_entry(path: Path) -> str:
    escaped_path = path.resolve().as_posix().replace("'", "'\\''")
    return f"file '{escaped_path}'"


def _verify_final_video(
    path: Path,
    expected_frames: int,
    settings: Settings,
    ffmpeg: str,
) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError("FFmpeg output could not be opened as a video.")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if (
        (width, height) != (settings.width, settings.height)
        or abs(fps - settings.fps) > 0.01
        or frame_count != expected_frames
    ):
        raise RuntimeError(
            "Final video metadata does not match the scene timeline: "
            f"{width}x{height} at {fps:g} FPS, {frame_count} frames; expected "
            f"{settings.width}x{settings.height} at {settings.fps} FPS, "
            f"{expected_frames} frames."
        )

    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip()
        raise RuntimeError(
            "Final video audio track could not be decoded: "
            f"{detail or f'FFmpeg exit code {result.returncode}'}"
        )


def assemble_project_video(
    project_dir: Path,
    settings: Settings,
    *,
    overwrite: bool = False,
) -> Path:
    project_dir = project_dir.expanduser().resolve()
    job_path = project_dir / "05_tts_job.json"
    if not job_path.is_file():
        raise FileNotFoundError(f"Completed TTS job is missing: {job_path}")
    job = _read_json(job_path)
    if not isinstance(job, dict) or job.get("status") != "completed":
        raise ValueError("Collect the completed narration WAV and SRT first.")
    narration_path = _project_file(project_dir, job.get("wav_path"), "WAV")
    subtitles_path = _project_file(project_dir, job.get("srt_path"), "SRT")
    if not subtitles_path.read_text(encoding="utf-8-sig").strip():
        raise ValueError(f"Saved narration SRT is empty: {subtitles_path}")
    narration_duration_ms = wav_duration_ms(str(narration_path))

    prompts_path = project_dir / "07_image_prompts.json"
    if not prompts_path.is_file():
        raise FileNotFoundError(f"Timed scene prompts are missing: {prompts_path}")
    scenes = _read_json(prompts_path)
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Timed scene prompts must be a non-empty JSON list.")

    output_path = project_dir / FINAL_VIDEO_FILENAME
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Pass --overwrite to replace it."
        )

    clips: list[Path] = []
    expected_total_frames = 0
    next_start_ms = 0
    seen_scene_ids: set[str] = set()
    for scene in scenes:
        if not isinstance(scene, dict):
            raise ValueError("Timed scene prompts must contain JSON objects.")
        scene_id = scene.get("scene_id")
        if not isinstance(scene_id, str) or scene_id in seen_scene_ids:
            raise ValueError("Timed scene prompts contain a duplicate or invalid ID.")
        seen_scene_ids.add(scene_id)
        if scene.get("start_time_ms") != next_start_ms:
            raise ValueError(
                f"Scene {scene_id} starts at {scene.get('start_time_ms')} ms; "
                f"the narration timeline requires {next_start_ms} ms."
            )
        frame_count = _scene_frame_count(scene, settings.fps)
        if frame_count < 1:
            raise ValueError(f"Scene {scene_id} is shorter than one video frame.")
        next_start_ms = scene["end_time_ms"]

        scene_dir = _scene_asset_path(project_dir, scene)
        manifest_path = scene_dir / "scene_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Scene asset manifest is missing: {manifest_path}")
        manifest = _read_json(manifest_path)
        if not isinstance(manifest, dict) or any(
            manifest.get(field) != scene.get(field) for field in _SCENE_FIELDS
        ):
            raise ValueError(
                f"Scene assets do not match the timed prompt for {scene_id}."
            )
        video_path = scene_dir / "reveal.mp4"
        actual_frames = _verify_scene_clip(video_path, scene, settings)
        expected_total_frames += actual_frames
        clips.append(video_path)

    if next_start_ms != narration_duration_ms:
        raise ValueError(
            "The timed scene sequence ends at "
            f"{next_start_ms} ms, but the narration WAV is "
            f"{narration_duration_ms} ms. Refusing to alter narration timing."
        )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory(prefix=".assemble-", dir=project_dir) as temp_dir:
        temp_root = Path(temp_dir)
        concat_path = temp_root / "scene_clips.txt"
        temp_output = temp_root / "assembled.tmp.mp4"
        concat_path.write_text(
            "ffconcat version 1.0\n"
            + "\n".join(_concat_entry(path) for path in clips)
            + "\n",
            encoding="utf-8",
        )
        command = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-i",
            str(narration_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-y",
            str(temp_output),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip()
            raise RuntimeError(
                "FFmpeg final assembly failed: "
                f"{detail or f'FFmpeg exit code {result.returncode}'}"
            )
        if not temp_output.is_file() or temp_output.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a final video file.")
        _verify_final_video(
            temp_output,
            expected_total_frames,
            settings,
            ffmpeg,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite:
            os.replace(temp_output, output_path)
        else:
            try:
                os.link(temp_output, output_path)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"{output_path} was created during assembly; it was not overwritten."
                ) from exc

    return output_path
