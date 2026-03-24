from __future__ import annotations

import json
import logging
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import cast

from tools.common import (
    FFMPEG_BIN,
    as_dict,
    prepare_output_path,
    run_ffmpeg,
    to_str,
    validate_input_file,
)
from .probe import _extract_max_volume_db

LOGGER = logging.getLogger(__name__)


def extract_audio(video_path: str, output_path: str, format: str = "wav") -> str:
    """提取视频音轨"""
    input_path = validate_input_file(video_path)
    out_path = prepare_output_path(output_path)

    fmt = format.lower().strip()
    codec_args = {
        "wav": ["-acodec", "pcm_s16le"],
        "mp3": ["-acodec", "libmp3lame"],
        "aac": ["-acodec", "aac"],
        "flac": ["-acodec", "flac"],
        "m4a": ["-acodec", "aac"],
    }.get(fmt, ["-acodec", "copy"])

    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        *codec_args,
        "-f",
        fmt,
        str(out_path),
    ]
    _ = run_ffmpeg(args, description="提取音轨")
    return str(out_path)


def concat_audio_files(file_list: list[str], output_path: str) -> str:
    """拼接多段音频 (ffmpeg concat demuxer)"""
    if not file_list:
        raise ValueError("file_list cannot be empty")

    validated = [validate_input_file(path) for path in file_list]
    out_path = prepare_output_path(output_path)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".txt", delete=False
    ) as f:
        concat_file = Path(f.name)
        for path in validated:
            escaped = str(path).replace("'", "'\\''")
            _ = f.write(f"file '{escaped}'\n")

    try:
        args = [
            FFMPEG_BIN,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(out_path),
        ]
        _ = run_ffmpeg(args, description="拼接多段音频")
    finally:
        concat_file.unlink(missing_ok=True)

    return str(out_path)


def _build_atempo_chain(factor: float) -> str:
    """构建 atempo 滤镜链, ffmpeg 单个 atempo 限制 0.5-2.0"""
    if factor <= 0:
        raise ValueError("factor must be > 0")

    if math.isclose(factor, 1.0, rel_tol=1e-9):
        return "atempo=1.0"

    filters: list[str] = []
    remaining = factor

    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5

    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0

    filters.append(f"atempo={remaining:.8f}".rstrip("0").rstrip("."))
    return ",".join(filters)


def adjust_atempo(audio_path: str, output_path: str, factor: float) -> str:
    """调整音频速度, factor=1.1 表示加速 10%"""
    input_path = validate_input_file(audio_path)
    out_path = prepare_output_path(output_path)
    atempo_chain = _build_atempo_chain(factor)

    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(input_path),
        "-filter:a",
        atempo_chain,
        str(out_path),
    ]
    _ = run_ffmpeg(args, description=f"调整语速 factor={factor}")
    return str(out_path)


def amix_ducking(
    voice_path: str,
    bgm_path: str,
    output_path: str,
    bgm_volume: float = 0.3,
    duck_volume: float = 0.1,
    voice_duration_s: float | None = None,
) -> str:
    """人声 + BGM 自动压混 (sidechain compress ducking)"""
    if bgm_volume < 0:
        raise ValueError("bgm_volume must be >= 0")
    if duck_volume < 0:
        raise ValueError("duck_volume must be >= 0")
    if voice_duration_s is not None and voice_duration_s <= 0:
        raise ValueError("voice_duration_s must be > 0 when provided")

    voice_input = validate_input_file(voice_path)
    bgm_input = validate_input_file(bgm_path)
    out_path = prepare_output_path(output_path)

    ratio = max(1.0, bgm_volume / max(duck_volume, 1e-6))
    bgm_chain: list[str] = []
    if voice_duration_s is not None:
        fade_duration = min(2.0, voice_duration_s)
        fade_start = max(0.0, voice_duration_s - fade_duration)
        bgm_chain.extend(
            [
                f"atrim=0:{voice_duration_s:.6f}",
                "asetpts=PTS-STARTPTS",
                f"afade=t=out:st={fade_start:.6f}:d={fade_duration:.6f}",
            ]
        )
    bgm_chain.append(f"volume={bgm_volume:.6f}")

    filter_expr = (
        f"[1:a]{','.join(bgm_chain)}[bgm];"
        f"[bgm][0:a]sidechaincompress=threshold=0.03:ratio={ratio:.6f}:attack=20:release=250[ducked];"
        f"[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2[out]"
    )
    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(voice_input),
        "-i",
        str(bgm_input),
        "-filter_complex",
        filter_expr,
        "-map",
        "[out]",
        str(out_path),
    ]
    _ = run_ffmpeg(args, description="人声+BGM 自动压混")
    return str(out_path)


def _extract_loudnorm_json(stderr: str) -> dict[str, str]:
    """从 loudnorm 第一遍输出中解析测量值"""
    json_match = re.search(r"\{\s*\"input_i\".*?\}", stderr, re.DOTALL)
    if not json_match:
        raise ValueError("failed to parse loudnorm first-pass output")

    payload_raw = cast(object, json.loads(json_match.group(0)))
    payload = as_dict(payload_raw)
    if not payload:
        raise ValueError("invalid loudnorm first-pass JSON")

    def _required_metric(name: str) -> str:
        value = to_str(payload.get(name), "")
        if not value:
            raise ValueError(f"missing loudnorm metric: {name}")
        return value

    return {
        "measured_I": _required_metric("input_i"),
        "measured_TP": _required_metric("input_tp"),
        "measured_LRA": _required_metric("input_lra"),
        "measured_thresh": _required_metric("input_thresh"),
    }


def normalize_loudness(
    input_path: str,
    output_path: str,
    target_lufs: float = -16.0,
) -> str:
    """EBU R128 两遍响度归一化"""
    src_path = validate_input_file(input_path)
    out_path = prepare_output_path(output_path)

    pass1_args = [
        FFMPEG_BIN,
        "-i",
        str(src_path),
        "-af",
        f"loudnorm=I={target_lufs:.2f}:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        "/dev/null",
    ]
    pass1 = run_ffmpeg(pass1_args, description="响度归一化第一遍测量")
    metrics = _extract_loudnorm_json(pass1.stderr)

    loudnorm_filter = (
        f"loudnorm=I={target_lufs:.2f}:TP=-1.5:LRA=11:"
        f"measured_I={metrics['measured_I']}:"
        f"measured_TP={metrics['measured_TP']}:"
        f"measured_LRA={metrics['measured_LRA']}:"
        f"measured_thresh={metrics['measured_thresh']}:"
        "linear=true"
    )

    pass2_args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(src_path),
        "-af",
        loudnorm_filter,
        str(out_path),
    ]
    _ = run_ffmpeg(pass2_args, description="响度归一化第二遍应用")
    return str(out_path)


def fix_clipping(audio_path: str, output_path: str, target_db: float = -1.0) -> str:
    """削波修复: 检测峰值并衰减到目标电平"""
    input_path = validate_input_file(audio_path)
    out_path = prepare_output_path(output_path)

    probe_args = [
        FFMPEG_BIN,
        "-i",
        str(input_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    probe = run_ffmpeg(probe_args, description="分析当前峰值")
    max_volume = _extract_max_volume_db(probe.stderr)

    if max_volume is None:
        LOGGER.warning("无法解析 max_volume，按目标值重编码: %s", audio_path)
        gain_db = 0.0
    else:
        gain_db = min(0.0, target_db - max_volume)

    if math.isclose(gain_db, 0.0, abs_tol=1e-6):
        if input_path != out_path:
            _ = shutil.copyfile(input_path, out_path)
        LOGGER.info("无需衰减，直接输出: %s", out_path)
        return str(out_path)

    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(input_path),
        "-af",
        f"volume={gain_db:.6f}dB",
        str(out_path),
    ]
    _ = run_ffmpeg(args, description=f"削波修复 gain={gain_db:.3f}dB")
    return str(out_path)


__all__ = [
    "adjust_atempo",
    "amix_ducking",
    "concat_audio_files",
    "extract_audio",
    "fix_clipping",
    "normalize_loudness",
]
