"""ops.cut — 视频切分.

Author: Jimi
"""

from __future__ import annotations

import logging
from pathlib import Path

from tools.common import FFMPEG_BIN, run_ffmpeg, to_float
from tools.core.probe import get_media_info

LOGGER = logging.getLogger(__name__)


def split_video(
    video_path: str,
    split_points_s: list[float],
    output_dir: Path,
) -> list[str]:
    """按时间点切分视频为多个片段.

    Args:
        video_path: 输入视频路径.
        split_points_s: 切分时间点列表 (秒).
        output_dir: 输出片段的目录.

    Returns:
        切分后的片段路径列表. 若无有效切分点则返回 [video_path].
    """
    info = get_media_info(video_path)
    total_duration_s = to_float(info.get("duration_s"), 0.0)
    if total_duration_s <= 0:
        raise ValueError("视频时长无效, 无法切分")

    unique_points = sorted({round(max(0.0, p), 6) for p in split_points_s})
    valid_points = [p for p in unique_points if 0.0 < p < total_duration_s]
    if not valid_points:
        return [video_path]

    boundaries = [0.0, *valid_points, total_duration_s]
    segments: list[str] = []
    for idx in range(len(boundaries) - 1):
        start_s = boundaries[idx]
        end_s = boundaries[idx + 1]
        duration_s = end_s - start_s
        if duration_s <= 0:
            continue

        segment_path = str((output_dir / f"segment_{idx}.mp4").resolve())
        args = [
            FFMPEG_BIN,
            "-y",
            "-ss",
            f"{start_s:.6f}",
            "-i",
            video_path,
            "-t",
            f"{duration_s:.6f}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            segment_path,
        ]
        _ = run_ffmpeg(
            args,
            f"切分视频 segment={idx} start={start_s:.3f}s dur={duration_s:.3f}s",
        )
        segments.append(segment_path)

    if not segments:
        return [video_path]
    return segments
