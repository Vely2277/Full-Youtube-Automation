from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from tempfile import mkstemp

import imageio_ffmpeg
import numpy as np


def encode_mp4(
    frames: Iterable[np.ndarray],
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    overwrite: bool = False,
) -> int:
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("Video output path must use the .mp4 extension.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Choose another --output or pass --overwrite."
        )
    iterator = iter(frames)
    try:
        first_frame = next(iterator)
    except StopIteration as exc:
        raise ValueError("No frames were provided to FFmpeg.") from exc

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    temp_fd, temp_name = mkstemp(
        prefix=f".{output_path.stem}.", suffix=".tmp.mp4", dir=output_path.parent
    )
    os.close(temp_fd)
    temp_path = Path(temp_name)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    command.extend(["-y", str(temp_path)])

    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except OSError:
        temp_path.unlink(missing_ok=True)
        raise
    frame_count = 0
    try:
        if process.stdin is None:
            raise RuntimeError("Could not open FFmpeg input pipe.")
        for frame in chain((first_frame,), iterator):
            if frame.dtype != np.uint8 or frame.shape != (height, width, 3):
                raise ValueError(
                    f"Frame {frame_count} must have uint8 shape {(height, width, 3)}."
                )
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
            frame_count += 1
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        if process.stderr is not None:
            process.stderr.close()
        return_code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
        process.wait()
        if process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        if process.stderr is not None:
            process.stderr.read()
            process.stderr.close()
        temp_path.unlink(missing_ok=True)
        raise

    if return_code != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg failed with exit code {return_code}: {detail}")
    try:
        if overwrite:
            os.replace(temp_path, output_path)
        else:
            os.link(temp_path, output_path)
            temp_path.unlink()
    except FileExistsError as exc:
        temp_path.unlink(missing_ok=True)
        raise FileExistsError(
            f"{output_path} was created while rendering. It was not overwritten."
        ) from exc
    except OSError:
        temp_path.unlink(missing_ok=True)
        raise
    return frame_count

