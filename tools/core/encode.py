from __future__ import annotations

import logging
import shutil
from pathlib import Path

from tools.common import (
    FFMPEG_BIN,
    prepare_output_path,
    run_ffmpeg,
    to_float,
    validate_input_file,
)
from .probe import get_media_info

LOGGER = logging.getLogger(__name__)


def vfr_to_cfr(video_path: str, output_path: str, target_fps: float = 30.0) -> str:
    """可变帧率转恒定帧率"""
    if target_fps <= 0:
        raise ValueError("target_fps must be > 0")

    input_path = validate_input_file(video_path)
    out_path = prepare_output_path(output_path)

    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(input_path),
        "-vf",
        f"fps={target_fps}",
        "-vsync",
        "cfr",
        "-r",
        f"{target_fps}",
        "-c:a",
        "copy",
        str(out_path),
    ]
    _ = run_ffmpeg(args, description=f"VFR 转 CFR {target_fps}fps")
    return str(out_path)


def align_av_duration(
    input_path: str, output_path: str, target_duration_s: float
) -> str:
    """Pad or trim video & audio streams to exactly target_duration_s."""
    src = validate_input_file(input_path)
    out = prepare_output_path(output_path)
    info = get_media_info(str(src))
    v_dur = to_float(info.get("video_duration_s"), 0.0)
    a_dur = to_float(info.get("audio_duration_s"), 0.0)

    if abs(v_dur - target_duration_s) < 0.05 and abs(a_dur - target_duration_s) < 0.05:
        LOGGER.info(
            "align_av: already aligned v=%.3fs a=%.3fs target=%.3fs",
            v_dur,
            a_dur,
            target_duration_s,
        )
        if str(src) != str(out):
            _ = shutil.copyfile(str(src), str(out))
        return str(out)

    LOGGER.info(
        "align_av: %s v=%.3fs a=%.3fs -> target=%.3fs",
        Path(str(src)).name,
        v_dur,
        a_dur,
        target_duration_s,
    )
    vf = (
        f"tpad=stop_duration={max(0, target_duration_s - v_dur):.6f}:stop_mode=clone"
        if v_dur < target_duration_s
        else "null"
    )
    af = (
        f"apad=whole_dur={target_duration_s:.6f}"
        if a_dur < target_duration_s
        else "anull"
    )
    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(src),
        "-t",
        f"{target_duration_s:.6f}",
        "-vf",
        vf,
        "-af",
        af,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        str(out),
    ]
    _ = run_ffmpeg(args, description="对齐音视频时长")
    result_info = get_media_info(str(out))
    LOGGER.info(
        "align_av result: v=%.3fs a=%.3fs",
        to_float(result_info.get("video_duration_s"), 0.0),
        to_float(result_info.get("audio_duration_s"), 0.0),
    )
    return str(out)


def replace_audio(video_path: str, audio_path: str, output_path: str) -> str:
    """替换视频音轨"""
    video_input = validate_input_file(video_path)
    audio_input = validate_input_file(audio_path)
    out_path = prepare_output_path(output_path)

    v_info = get_media_info(str(video_input))
    a_info = get_media_info(str(audio_input))
    LOGGER.info(
        "replace_audio: video=%s (v_dur=%.3fs fmt=%.3fs) audio=%s (a_dur=%.3fs)",
        Path(str(video_input)).name,
        to_float(v_info.get("video_duration_s"), 0.0),
        to_float(v_info.get("duration_s"), 0.0),
        Path(str(audio_input)).name,
        to_float(a_info.get("duration_s"), 0.0),
    )

    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_input),
        "-i",
        str(audio_input),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        str(out_path),
    ]
    _ = run_ffmpeg(args, description="替换视频音轨")
    return str(out_path)


__all__ = [
    "align_av_duration",
    "replace_audio",
    "vfr_to_cfr",
]
