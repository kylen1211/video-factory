"""wm_subtract — Subtract strategy: alpha-blend recovery

Mathematical model:
  observed[x,y,t] = content[x,y,t] * (1 - alpha[x,y]) + watermark[x,y] * alpha[x,y]
Recovery:
  content[x,y,t] = (observed[x,y,t] - watermark[x,y] * alpha[x,y]) / (1 - alpha[x,y])

Author: Jimi
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tools.common import FFMPEG_BIN, FFPROBE_BIN, FFmpegError

LOGGER = logging.getLogger(__name__)

DEFAULT_PARAMS: dict[str, Any] = {
    "sample_frames": 100,
    "alpha_smooth_sigma": 3.0,
    "strength": 1.0,
    "n_dark_frames": 20,
    "guided_filter_radius": 8,
    "guided_filter_eps": 0.01,
}


def _guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int,
    eps: float,
) -> np.ndarray:
    """Edge-preserving guided filter; falls back to box-filter approximation
    when cv2.ximgproc is unavailable.
    """
    ximgproc = getattr(cv2, "ximgproc", None)
    if ximgproc is not None:
        return ximgproc.guidedFilter(
            guide.astype(np.float32),
            src.astype(np.float32),
            radius,
            eps,
        )
    else:
        LOGGER.debug(
            "[watermark_removal] cv2.ximgproc unavailable, using box-filter fallback"
        )
        ksize = 2 * radius + 1
        g = guide.astype(np.float64)
        s = src.astype(np.float64)
        mean_g = cv2.boxFilter(g, -1, (ksize, ksize))
        mean_s = cv2.boxFilter(s, -1, (ksize, ksize))
        mean_gs = cv2.boxFilter(g * s, -1, (ksize, ksize))
        mean_gg = cv2.boxFilter(g * g, -1, (ksize, ksize))
        a = (mean_gs - mean_g * mean_s) / (mean_gg - mean_g * mean_g + eps)
        b = mean_s - a * mean_g
        mean_a = cv2.boxFilter(a, -1, (ksize, ksize))
        mean_b = cv2.boxFilter(b, -1, (ksize, ksize))
        return (mean_a * g + mean_b).astype(np.float32)


def _get_video_meta(video_path: str) -> dict[str, Any]:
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


def _sample_frames_bgr(
    video_path: str,
    nb_frames: int,
    fps: float,
    width: int,
    height: int,
    sample_count: int,
) -> np.ndarray:
    """返回 (N, H, W, 3) float32 BGR, 跳过首尾 5%"""
    skip = max(1, int(nb_frames * 0.05))
    start = skip
    end = max(start + 1, nb_frames - skip)
    actual = min(sample_count, end - start)
    if actual < 2:
        indices = list(range(start, end))
    else:
        indices = np.linspace(start, end - 1, actual, dtype=int).tolist()

    frame_bytes = width * height * 3
    frames: list[np.ndarray] = []
    for idx in indices:
        ts = idx / max(fps, 1.0)
        args = [
            FFMPEG_BIN,
            "-ss",
            f"{ts:.4f}",
            "-i",
            video_path,
            "-vframes",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-v",
            "quiet",
            "pipe:1",
        ]
        cp = subprocess.run(args, capture_output=True)
        if cp.returncode != 0 or len(cp.stdout) != frame_bytes:
            continue
        frame = np.frombuffer(cp.stdout, dtype=np.uint8).reshape(height, width, 3)
        frames.append(frame.astype(np.float32))

    if not frames:
        raise RuntimeError("Failed to sample any frames for subtract estimation")
    return np.stack(frames, axis=0)


def _auto_select_reference_region(
    region: dict[str, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """选取水印对角方向的干净参考区域, 返回 (y1, y2, x1, x2)"""
    x, y, w, h = region["x"], region["y"], region["width"], region["height"]
    cx, cy = x + w // 2, y + h // 2

    ref_x = (
        max(width // 2, width - w - 10) if cx < width // 2 else min(width // 2 - w, 10)
    )
    ref_y = (
        max(height // 2, height - h - 10)
        if cy < height // 2
        else min(height // 2 - h, 10)
    )
    ref_x = max(0, min(ref_x, width - w))
    ref_y = max(0, min(ref_y, height - h))
    return (ref_y, ref_y + h, ref_x, ref_x + w)


def estimate_alpha_map(
    frames: np.ndarray,
    region: dict[str, int],
    frame_width: int,
    frame_height: int,
    params: dict[str, Any],
) -> np.ndarray:
    """从时域方差比估算 alpha: alpha = 1 - sqrt(var_wm / var_ref)
    使用 guided filter 保边平滑, 返回 float32 (h, w) in [0, 1]
    """
    x, y, w, h = region["x"], region["y"], region["width"], region["height"]
    wm_stack = frames[:, y : y + h, x : x + w, :]
    wm_var = wm_stack.var(axis=0)

    ry1, ry2, rx1, rx2 = _auto_select_reference_region(
        region, frame_width, frame_height
    )
    ref_stack = frames[:, ry1:ry2, rx1:rx2, :]
    ref_var_mean = ref_stack.var(axis=0).mean(axis=(0, 1))

    alpha = np.zeros((h, w), dtype=np.float32)
    for c in range(3):
        ratio = np.clip(wm_var[:, :, c] / max(float(ref_var_mean[c]), 1.0), 0, 1)
        alpha += 1.0 - np.sqrt(ratio)
    alpha /= 3.0
    alpha = np.clip(alpha, 0, 1)

    guide = np.median(wm_stack, axis=0).mean(axis=2).astype(np.float32) / 255.0
    gf_radius = int(params.get("guided_filter_radius", 8))
    gf_eps = float(params.get("guided_filter_eps", 0.01))
    alpha = _guided_filter(guide, alpha, gf_radius, gf_eps)
    return np.clip(alpha, 0, 1)


def estimate_watermark_template(
    frames: np.ndarray,
    region: dict[str, int],
    alpha_map: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    """时域中值投影 + 暗帧加权估算水印模板, 返回 float64 (h, w, 3)"""
    x, y, w, h = region["x"], region["y"], region["width"], region["height"]
    wm_stack = frames[:, y : y + h, x : x + w, :].astype(np.float64)
    temporal_median = np.median(wm_stack, axis=0)

    alpha_3ch = alpha_map[:, :, np.newaxis].astype(np.float64)
    safe_alpha = np.maximum(alpha_3ch, 0.05)

    n_dark = min(int(params.get("n_dark_frames", 20)), len(frames))
    brightness = wm_stack.mean(axis=(1, 2, 3))
    dark_idx = np.argsort(brightness)[:n_dark]
    dark_mean = wm_stack[dark_idx].mean(axis=0)

    wm_from_dark = dark_mean / safe_alpha
    wm_from_median = temporal_median / safe_alpha

    # high alpha -> trust dark-frame; low alpha -> trust median
    dark_weight = np.clip((alpha_3ch - 0.1) / 0.2, 0, 1)
    wm_template = wm_from_dark * dark_weight + wm_from_median * (1 - dark_weight)
    wm_template = np.clip(wm_template, 0, 255)

    guide = temporal_median.mean(axis=2).astype(np.float32) / 255.0
    gf_radius = int(params.get("guided_filter_radius", 8))
    gf_eps = float(params.get("guided_filter_eps", 0.01))
    for c in range(3):
        channel = wm_template[:, :, c].astype(np.float32)
        wm_template[:, :, c] = _guided_filter(guide, channel, gf_radius, gf_eps).astype(
            np.float64
        )

    wm_template = np.clip(wm_template, 0, 255)
    wm_template[alpha_map < 0.02] = 0
    return wm_template


def _stream_subtract(
    input_video: str,
    output_video: str,
    region: dict[str, int],
    alpha_map: np.ndarray,
    wm_template: np.ndarray,
    strength: float,
    width: int,
    height: int,
    fps: float,
) -> None:
    """流式逐帧减法: ffmpeg pipe 读帧 -> float64 减法 -> pipe 写帧"""
    x, y, w, h = region["x"], region["y"], region["width"], region["height"]

    alpha = (alpha_map * strength).astype(np.float64)
    alpha_3ch = alpha[:, :, np.newaxis]
    safe_denom = np.maximum(1.0 - alpha_3ch, 0.01)
    wm_alpha = wm_template * alpha_3ch
    apply_mask = np.clip(alpha_3ch / 0.02, 0, 1).astype(np.float64)

    frame_bytes = width * height * 3
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)

    reader_args = [
        FFMPEG_BIN,
        "-i",
        input_video,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-v",
        "quiet",
        "pipe:1",
    ]
    writer_args = [
        FFMPEG_BIN,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        input_video,
        "-map",
        "0:v",
        "-map",
        "1:a?",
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
        "-v",
        "quiet",
        output_video,
    ]

    reader = subprocess.Popen(
        reader_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    writer = subprocess.Popen(
        writer_args,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    assert reader.stdout is not None
    assert writer.stdin is not None

    reader_out = reader.stdout
    writer_in = writer.stdin

    frame_count = 0
    try:
        while True:
            raw = reader_out.read(frame_bytes)
            if len(raw) < frame_bytes:
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            observed = frame[y : y + h, x : x + w, :].astype(np.float64)
            recovered = (observed - wm_alpha) / safe_denom
            recovered = np.clip(recovered, 0, 255)
            blended = recovered * apply_mask + observed * (1 - apply_mask)

            result = frame.copy()
            result[y : y + h, x : x + w, :] = blended.astype(np.uint8)
            writer_in.write(result.tobytes())
            frame_count += 1

            if frame_count % 500 == 0:
                LOGGER.debug(
                    "[watermark_removal] subtract: processed %d frames", frame_count
                )
    finally:
        writer_in.close()
        writer.wait()
        reader.wait()

    if writer.returncode != 0:
        stderr_text = (
            writer.stderr.read().decode("utf-8", errors="replace")
            if writer.stderr
            else ""
        )
        raise FFmpegError("ffmpeg writer pipe", writer.returncode, stderr_text)

    LOGGER.info("[watermark_removal] subtract: processed %d frames", frame_count)


def save_debug_artifacts(
    alpha_map: np.ndarray,
    wm_template: np.ndarray,
    output_dir: str,
) -> dict[str, str]:
    """保存 alpha 热力图和水印模板 PNG 用于调试"""
    base = Path(output_dir)
    alpha_path = str(base / "wm_removal_alpha.png")
    cv2.imwrite(alpha_path, (np.clip(alpha_map, 0, 1) * 255).astype(np.uint8))
    template_path = str(base / "wm_removal_template.png")
    cv2.imwrite(template_path, np.clip(wm_template, 0, 255).astype(np.uint8))
    return {"alpha_map_path": alpha_path, "template_image_path": template_path}


def subtract_watermark(
    input_video: str,
    output_video: str,
    region: dict[str, int],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """alpha-blend 反解去水印 (流式处理)

    返回 dict 包含 output_path, alpha 统计, fallback_reason (非 None 表示需降级)
    """
    merged = dict(DEFAULT_PARAMS)
    if params:
        merged.update(params)
    params = merged

    meta = _get_video_meta(input_video)
    width, height, fps = meta["width"], meta["height"], meta["fps"]
    nb_frames = meta["nb_frames"]
    sample_count = int(params.get("sample_frames", 100))
    strength = float(params.get("strength", 1.0))

    result: dict[str, Any] = {
        "output_path": output_video,
        "alpha_max": 0.0,
        "alpha_p95": 0.0,
        "alpha_mean": 0.0,
        "sample_frame_count": 0,
        "fallback_reason": None,
        "alpha_map_path": "",
        "template_image_path": "",
    }

    if nb_frames < 30:
        result["fallback_reason"] = "E_WMR_INSUFFICIENT_FRAMES"
        return result

    LOGGER.info("[watermark_removal] subtract: sampling %d frames", sample_count)
    sample_frames = _sample_frames_bgr(
        input_video, nb_frames, fps, width, height, sample_count
    )
    result["sample_frame_count"] = sample_frames.shape[0]

    LOGGER.info("[watermark_removal] subtract: estimating alpha map")
    alpha_map = estimate_alpha_map(sample_frames, region, width, height, params)

    alpha_max = float(alpha_map.max())
    alpha_p95 = float(np.percentile(alpha_map, 95))
    alpha_mean = float(alpha_map.mean())
    result.update(
        {
            "alpha_max": round(alpha_max, 4),
            "alpha_p95": round(alpha_p95, 4),
            "alpha_mean": round(alpha_mean, 4),
        }
    )
    LOGGER.info(
        "[watermark_removal] subtract: alpha max=%.3f p95=%.3f mean=%.3f",
        alpha_max,
        alpha_p95,
        alpha_mean,
    )

    if alpha_max < 0.05:
        result["fallback_reason"] = "E_WMR_ALPHA_TOO_LOW"
        return result
    if alpha_p95 > 0.95:
        result["fallback_reason"] = "E_WMR_ALPHA_TOO_HIGH"
        return result

    LOGGER.info("[watermark_removal] subtract: estimating watermark template")
    wm_template = estimate_watermark_template(sample_frames, region, alpha_map, params)

    output_dir = str(Path(output_video).parent)
    debug = save_debug_artifacts(alpha_map, wm_template, output_dir)
    result["alpha_map_path"] = debug["alpha_map_path"]
    result["template_image_path"] = debug["template_image_path"]

    del sample_frames

    LOGGER.info("[watermark_removal] subtract: streaming frame subtraction")
    _stream_subtract(
        input_video,
        output_video,
        region,
        alpha_map,
        wm_template,
        strength,
        width,
        height,
        fps,
    )

    return result
