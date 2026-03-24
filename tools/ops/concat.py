"""ops.concat — 多段视频交叉淡入淡出拼接.

Author: Jimi
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from tools.common import (
    FFMPEG_BIN,
    prepare_output_path,
    run_ffmpeg,
    to_float,
    to_int,
    validate_input_file,
)
from tools.core.probe import get_media_info

LOGGER = logging.getLogger(__name__)


def crossfade_concat(
    video_paths: list[str],
    output_path: str,
    fade_duration_s: float = 0.5,
) -> str:
    """将多段视频通过 xfade + acrossfade 拼接, 支持交叉淡入淡出."""
    if not video_paths:
        raise ValueError("video_paths cannot be empty")
    if fade_duration_s <= 0:
        raise ValueError("fade_duration_s must be > 0")

    inputs = [validate_input_file(path) for path in video_paths]
    out_path = prepare_output_path(output_path)

    if len(inputs) == 1:
        single_input = inputs[0]
        if single_input != out_path:
            _ = shutil.copyfile(single_input, out_path)
        LOGGER.info("仅有单个视频，直接复制输出: %s", out_path)
        return str(out_path)

    infos = [get_media_info(str(path)) for path in inputs]
    first_w = to_int(infos[0].get("width"), 0)
    first_h = to_int(infos[0].get("height"), 0)
    if first_w <= 0 or first_h <= 0:
        raise ValueError("invalid video resolution")

    durations: list[float] = []
    for idx, info in enumerate(infos):
        width = to_int(info.get("width"), 0)
        height = to_int(info.get("height"), 0)
        if width != first_w or height != first_h:
            raise ValueError("all videos must have the same resolution")

        v_dur = to_float(info.get("video_duration_s"), 0.0)
        a_dur = to_float(info.get("audio_duration_s"), 0.0)
        fmt_dur = to_float(info.get("duration_s"), 0.0)
        LOGGER.info(
            "crossfade input[%d] %s: video=%.3fs audio=%.3fs format=%.3fs",
            idx,
            Path(str(inputs[idx])).name,
            v_dur,
            a_dur,
            fmt_dur,
        )
        if v_dur <= 0:
            raise ValueError(f"invalid video stream duration for input index {idx}")
        if v_dur <= fade_duration_s:
            raise ValueError(f"video duration too short for fade at index {idx}")
        durations.append(v_dur)

        if not bool(info.get("has_audio", False)):
            raise ValueError("all videos must contain audio for crossfade_concat")

    video_filters: list[str] = []
    audio_filters: list[str] = []

    running_output_dur = durations[0]
    prev_video = "0:v"
    prev_audio = "0:a"
    for i in range(1, len(inputs)):
        offset = running_output_dur - fade_duration_s
        if offset < 0:
            raise ValueError("invalid fade offsets, reduce fade_duration_s")
        LOGGER.info(
            "xfade[%d]: offset=%.3f (output_so_far=%.3f - fade=%.3f)",
            i,
            offset,
            running_output_dur,
            fade_duration_s,
        )

        video_out = "vout" if i == len(inputs) - 1 else f"v{i:02d}"
        audio_out = "aout" if i == len(inputs) - 1 else f"a{i:02d}"
        video_filters.append(
            f"[{prev_video}][{i}:v]xfade=transition=fade:duration={fade_duration_s:.6f}:offset={offset:.6f}[{video_out}]"
        )
        audio_filters.append(
            f"[{prev_audio}][{i}:a]acrossfade=d={fade_duration_s:.6f}[{audio_out}]"
        )

        prev_video = video_out
        prev_audio = audio_out
        running_output_dur = running_output_dur + durations[i] - fade_duration_s

    expected_dur = running_output_dur
    LOGGER.info(
        "crossfade expected output duration: %.3fs (from %d inputs)",
        expected_dur,
        len(inputs),
    )
    filter_expr = ";".join(video_filters + audio_filters)
    args: list[str] = [FFMPEG_BIN, "-y"]
    for path in inputs:
        args.extend(["-i", str(path)])

    args.extend(
        [
            "-filter_complex",
            filter_expr,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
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
            str(out_path),
        ]
    )
    _ = run_ffmpeg(args, description="多段视频交叉淡入淡出拼接")
    return str(out_path)
