from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import cast

from tools.common import (
    FFMPEG_BIN,
    FFPROBE_BIN,
    as_dict,
    as_list,
    float_fraction,
    run_ffmpeg,
    run_ffprobe,
    to_float,
    to_int,
    to_str,
    validate_input_file,
)

LOGGER = logging.getLogger(__name__)

_MEDIA_INFO_CACHE_MAX = 2048
_MEDIA_INFO_CACHE: dict[tuple[str, int, int], dict[str, float | int | str | bool]] = {}


def _media_cache_key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path), int(stat.st_mtime_ns), int(stat.st_size))


def _media_cache_get(
    key: tuple[str, int, int],
) -> dict[str, float | int | str | bool] | None:
    cached = _MEDIA_INFO_CACHE.get(key)
    if cached is None:
        return None
    return dict(cached)


def _media_cache_set(
    key: tuple[str, int, int],
    value: dict[str, float | int | str | bool],
) -> None:
    if len(_MEDIA_INFO_CACHE) >= _MEDIA_INFO_CACHE_MAX:
        _MEDIA_INFO_CACHE.clear()
    _MEDIA_INFO_CACHE[key] = dict(value)


def get_media_info(filepath: str) -> dict[str, float | int | str | bool]:
    """ffprobe 读取媒体信息, 返回时长/分辨率/帧率/编码/音频等字段"""
    input_path = validate_input_file(filepath)
    cache_key = _media_cache_key(input_path)
    cached = _media_cache_get(cache_key)
    if cached is not None:
        return cached

    args = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(input_path),
    ]
    completed = run_ffprobe(args, description="读取媒体信息")

    payload_raw = cast(object, json.loads(completed.stdout or "{}"))
    payload = as_dict(payload_raw)

    streams_raw = as_list(payload.get("streams", []))
    streams: list[dict[str, object]] = []
    for stream in streams_raw:
        stream_dict = as_dict(stream)
        if stream_dict:
            streams.append(stream_dict)

    format_info = as_dict(payload.get("format", {}))

    video_stream: dict[str, object] = {}
    for stream in streams:
        if to_str(stream.get("codec_type")) == "video":
            video_stream = stream
            break

    has_audio = any(to_str(stream.get("codec_type")) == "audio" for stream in streams)

    fps_raw = to_str(video_stream.get("avg_frame_rate")) or to_str(
        video_stream.get("r_frame_rate"), "0/1"
    )
    codec_name = to_str(video_stream.get("codec_name"))
    format_duration = to_float(format_info.get("duration"), 0.0)
    video_stream_duration = to_float(video_stream.get("duration"), 0.0)

    audio_stream: dict[str, object] = {}
    for stream in streams:
        if to_str(stream.get("codec_type")) == "audio":
            audio_stream = stream
            break
    audio_stream_duration = to_float(audio_stream.get("duration"), 0.0)

    result = {
        "duration_s": format_duration,
        "video_duration_s": video_stream_duration
        if video_stream_duration > 0
        else format_duration,
        "audio_duration_s": audio_stream_duration,
        "width": to_int(video_stream.get("width"), 0),
        "height": to_int(video_stream.get("height"), 0),
        "fps": float_fraction(fps_raw),
        "codec": codec_name,
        "has_audio": has_audio,
    }
    _media_cache_set(cache_key, result)
    return result


def _extract_max_volume_db(stderr: str) -> float | None:
    match = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    if not match:
        return None
    return float(match.group(1))


def detect_clipping(audio_path: str, threshold_db: float = -0.5) -> bool:
    """检测音频削波 (峰值超过阈值). 使用 ffmpeg volumedetect."""
    input_path = validate_input_file(audio_path)
    args = [
        FFMPEG_BIN,
        "-i",
        str(input_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    completed = run_ffmpeg(args, description="检测音频削波")
    max_volume = _extract_max_volume_db(completed.stderr)
    if max_volume is None:
        LOGGER.warning("未检测到 max_volume，默认判定无削波: %s", audio_path)
        return False
    return max_volume > (threshold_db + 1e-6)


def extract_keyframes(
    video_path: str, output_dir: str, max_frames: int = 10
) -> list[str]:
    """提取关键帧为图片, 返回图片路径列表"""
    if max_frames <= 0:
        raise ValueError("max_frames must be > 0")

    input_path = validate_input_file(video_path)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for old_file in out_dir.glob("keyframe_*.jpg"):
        _ = old_file.unlink(missing_ok=True)

    output_pattern = out_dir / "keyframe_%03d.jpg"
    args = [
        FFMPEG_BIN,
        "-y",
        "-skip_frame",
        "nokey",
        "-i",
        str(input_path),
        "-vsync",
        "vfr",
        "-frames:v",
        str(max_frames),
        str(output_pattern),
    ]
    _ = run_ffmpeg(args, description=f"提取关键帧，最多 {max_frames} 帧")

    frames = sorted(out_dir.glob("keyframe_*.jpg"))
    return [str(frame) for frame in frames]


def detect_silence(audio_path: str, threshold_s: float = 3.0) -> list[dict[str, float]]:
    """检测静音区间, 返回 [{"start": float, "end": float, "duration": float}]"""
    if threshold_s <= 0:
        raise ValueError("threshold_s must be > 0")

    input_path = validate_input_file(audio_path)
    args = [
        FFMPEG_BIN,
        "-i",
        str(input_path),
        "-af",
        f"silencedetect=noise=-30dB:d={threshold_s}",
        "-f",
        "null",
        "-",
    ]
    completed = run_ffmpeg(args, description="检测静音区间")
    stderr = completed.stderr

    start_re = re.compile(r"silence_start:\s*(\d+(?:\.\d+)?)")
    end_re = re.compile(
        r"silence_end:\s*(\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*(\d+(?:\.\d+)?)"
    )

    results: list[dict[str, float]] = []
    starts: list[float] = []

    for line in stderr.splitlines():
        start_match = start_re.search(line)
        if start_match:
            starts.append(float(start_match.group(1)))
            continue

        end_match = end_re.search(line)
        if not end_match:
            continue

        end = float(end_match.group(1))
        duration = float(end_match.group(2))
        start = starts.pop(0) if starts else max(0.0, end - duration)
        results.append({"start": start, "end": end, "duration": duration})

    return results


__all__ = [
    "get_media_info",
    "detect_clipping",
    "detect_silence",
    "extract_keyframes",
]
