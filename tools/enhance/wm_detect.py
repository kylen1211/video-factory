"""wm_detect — 固定水印自动检测与定位

通过时域统计分析检测视频中的固定水印区域:
1. 均匀采样帧, 计算逐像素时域标准差
2. 低标准差区域 = 静态区域 (水印候选)
3. 连通区域分析 + 面积/位置/矩形度过滤
4. 输出检测结果与置信度

Author: Jimi
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
from typing import Any

import cv2
import numpy as np

from tools.common import FFMPEG_BIN, FFPROBE_BIN, FFmpegError

LOGGER = logging.getLogger(__name__)

# ── 检测阈值 (业务文档 Section 3, Step 1) ────────────────────
_STATIC_STD_RATIO = 0.15
_AREA_RATIO_MIN = 0.0003
_AREA_ABSOLUTE_MIN = 500
_AREA_RATIO_MAX = 0.20
_POSITION_DIAG_RATIO = 0.30
_RECTANGULARITY_MIN = 0.3
_CONFIDENCE_THRESHOLD = 0.4
_MORPH_KERNEL_SIZE = 5
_BBOX_PADDING = 10
_MIN_FRAMES_REQUIRED = 10
_SKIP_HEAD_TAIL_PCT = 0.05


def _get_video_meta(video_path: str) -> dict[str, Any]:
    """通过 ffprobe 获取视频元信息: 宽高, 帧率, 总帧数, 时长"""
    args = [
        FFPROBE_BIN,
        "-v",
        "0",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        video_path,
    ]
    cp = subprocess.run(args, capture_output=True, text=True)
    if cp.returncode != 0:
        raise FFmpegError(" ".join(args), cp.returncode, cp.stderr)

    data = json.loads(cp.stdout)
    stream = data.get("streams", [{}])[0]
    fmt = data.get("format", {})

    width = int(stream.get("width", 0))
    height = int(stream.get("height", 0))
    duration_s = float(fmt.get("duration", 0))

    fps_str = stream.get("r_frame_rate", "30/1")
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / max(float(den), 1)
    else:
        fps = float(fps_str)

    nb_str = stream.get("nb_frames", "0")
    nb_frames = int(nb_str) if nb_str not in ("N/A", "0", "") else int(duration_s * fps)

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "nb_frames": max(nb_frames, 1),
        "duration_s": duration_s,
    }


def _sample_frames_gray(
    video_path: str,
    total_frames: int,
    fps: float,
    width: int,
    height: int,
    sample_count: int = 60,
) -> np.ndarray:
    """均匀采样帧, 跳过首尾 5%, 返回 (N, H, W) float32 灰度数组"""
    skip = max(1, int(total_frames * _SKIP_HEAD_TAIL_PCT))
    start_frame = skip
    end_frame = max(start_frame + 1, total_frames - skip)
    usable = end_frame - start_frame
    actual_count = min(sample_count, usable)

    if actual_count < 2:
        indices = list(range(start_frame, end_frame))
    else:
        indices = np.linspace(
            start_frame, end_frame - 1, actual_count, dtype=int
        ).tolist()

    frame_bytes = width * height
    frames: list[np.ndarray] = []

    for frame_idx in indices:
        timestamp = frame_idx / max(fps, 1.0)
        args = [
            FFMPEG_BIN,
            "-ss",
            f"{timestamp:.4f}",
            "-i",
            video_path,
            "-vframes",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-v",
            "quiet",
            "pipe:1",
        ]
        cp = subprocess.run(args, capture_output=True)
        if cp.returncode != 0 or len(cp.stdout) != frame_bytes:
            LOGGER.debug(
                "[watermark_removal] failed to extract frame %d, skipping", frame_idx
            )
            continue
        frame = np.frombuffer(cp.stdout, dtype=np.uint8).reshape(height, width)
        frames.append(frame.astype(np.float32))

    if not frames:
        raise RuntimeError("Failed to extract any frames from video")

    return np.stack(frames, axis=0)


def _compute_position_score(cx: float, cy: float, w: int, h: int) -> float:
    """计算基于位置的置信度乘数: 角落 1.0, 边缘 0.5~1.0, 中心 0.3"""
    diag = math.sqrt(w * w + h * h)
    corners = [(0, 0), (w, 0), (0, h), (w, h)]
    min_dist = min(math.sqrt((cx - x) ** 2 + (cy - y) ** 2) for x, y in corners)

    if min_dist < diag * 0.15:
        return 1.0
    if min_dist < diag * _POSITION_DIAG_RATIO:
        return 0.5 + 0.5 * (1.0 - min_dist / (diag * _POSITION_DIAG_RATIO))
    return 0.3


def detect_watermark(
    video_path: str,
    sample_count: int = 60,
) -> dict[str, Any]:
    """检测视频中的固定水印

    Args:
        video_path: 输入视频路径
        sample_count: 用于时域分析的采样帧数

    Returns:
        {
            "has_watermark": bool,
            "detection_confidence": float,
            "detected_region": {"x", "y", "width", "height"} | None,
            "detection_result": str,
            "frame_count": int,
        }
    """
    meta = _get_video_meta(video_path)
    width = meta["width"]
    height = meta["height"]
    fps = meta["fps"]
    nb_frames = meta["nb_frames"]
    frame_area = width * height

    result: dict[str, Any] = {
        "has_watermark": False,
        "detection_confidence": 0.0,
        "detected_region": None,
        "detection_result": "none",
        "frame_count": nb_frames,
    }

    # 极短视频: 跳过检测
    if nb_frames < _MIN_FRAMES_REQUIRED:
        LOGGER.info(
            "[watermark_removal] video too short (%d frames), skipping detection",
            nb_frames,
        )
        result["detection_result"] = "skipped_too_short"
        return result

    # 采样灰度帧
    LOGGER.info(
        "[watermark_removal] sampling %d frames for detection (total=%d)",
        sample_count,
        nb_frames,
    )
    gray_frames = _sample_frames_gray(
        video_path,
        nb_frames,
        fps,
        width,
        height,
        sample_count,
    )
    LOGGER.info(
        "[watermark_removal] extracted %d grayscale frames", gray_frames.shape[0]
    )

    # 时域标准差
    std_map = gray_frames.std(axis=0)
    global_median_std = float(np.median(std_map))

    if global_median_std < 1e-6:
        LOGGER.info("[watermark_removal] video is nearly static, skipping detection")
        return result

    # 构建静态遮罩
    threshold = _STATIC_STD_RATIO * global_median_std
    static_mask = (std_map < threshold).astype(np.uint8)

    # 形态学闭运算
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (_MORPH_KERNEL_SIZE, _MORPH_KERNEL_SIZE),
    )
    static_mask = cv2.morphologyEx(static_mask, cv2.MORPH_CLOSE, kernel)

    # 连通区域分析
    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        static_mask,
        connectivity=8,
    )

    area_min = max(_AREA_ABSOLUTE_MIN, frame_area * _AREA_RATIO_MIN)
    area_max = frame_area * _AREA_RATIO_MAX
    diag = math.sqrt(width * width + height * height)

    best_candidate: dict[str, Any] | None = None
    best_score = 0.0

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        bx = int(stats[label_idx, cv2.CC_STAT_LEFT])
        by = int(stats[label_idx, cv2.CC_STAT_TOP])
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[label_idx][0])
        cy = float(centroids[label_idx][1])

        if area < area_min:
            continue
        if area > area_max:
            LOGGER.debug(
                "[watermark_removal] label=%d rejected: area %d > max %d",
                label_idx,
                area,
                int(area_max),
            )
            result["detection_result"] = "rejected_too_large"
            continue

        # 位置过滤
        min_corner_dist = min(
            math.sqrt((cx - x) ** 2 + (cy - y) ** 2)
            for x, y in [(0, 0), (width, 0), (0, height), (width, height)]
        )
        if min_corner_dist > diag * _POSITION_DIAG_RATIO:
            continue

        # 矩形度过滤
        bbox_area = bw * bh
        rectangularity = area / max(bbox_area, 1)
        if rectangularity < _RECTANGULARITY_MIN:
            continue

        # 置信度
        static_ratio = area / max(bbox_area, 1)
        position_score = _compute_position_score(cx, cy, width, height)
        confidence = min(1.0, static_ratio * 3.0) * position_score

        if confidence > best_score:
            best_score = confidence
            best_candidate = {"bx": bx, "by": by, "bw": bw, "bh": bh}

    if best_candidate is None or best_score < _CONFIDENCE_THRESHOLD:
        LOGGER.info(
            "[watermark_removal] no watermark detected (best_confidence=%.3f)",
            best_score,
        )
        return result

    # bbox 扩展 padding
    bx = max(0, best_candidate["bx"] - _BBOX_PADDING)
    by = max(0, best_candidate["by"] - _BBOX_PADDING)
    bw = min(width - bx, best_candidate["bw"] + 2 * _BBOX_PADDING)
    bh = min(height - by, best_candidate["bh"] + 2 * _BBOX_PADDING)

    result["has_watermark"] = True
    result["detection_confidence"] = round(best_score, 4)
    result["detected_region"] = {"x": bx, "y": by, "width": bw, "height": bh}
    result["detection_result"] = "found"

    LOGGER.info(
        "[watermark_removal] watermark detected: region=(%d,%d,%d,%d) confidence=%.3f",
        bx,
        by,
        bw,
        bh,
        best_score,
    )
    return result
