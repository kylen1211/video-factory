"""wm_cover — Cover strategy: ffmpeg delogo watermark region
Author: Jimi
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from tools.common import FFMPEG_BIN, FFmpegError

LOGGER = logging.getLogger(__name__)


def cover_watermark(
    input_video: str,
    output_video: str,
    region: dict[str, int],
) -> str:
    """Remove watermark using ffmpeg delogo filter (interpolation-based, 8/10 quality)"""
    x = region["x"]
    y = region["y"]
    w = region["width"]
    h = region["height"]

    Path(output_video).parent.mkdir(parents=True, exist_ok=True)

    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        input_video,
        "-vf",
        f"delogo=x={x}:y={y}:w={w}:h={h}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        output_video,
    ]

    LOGGER.info(
        "[watermark_removal] cover(delogo): region=(%d,%d,%d,%d)",
        x,
        y,
        w,
        h,
    )

    cp = subprocess.run(args, capture_output=True, text=True)
    if cp.returncode != 0:
        raise FFmpegError(" ".join(args), cp.returncode, cp.stderr)

    return output_video
