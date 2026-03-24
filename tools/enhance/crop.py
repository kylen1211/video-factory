from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    FFMPEG_BIN,
    FFPROBE_BIN,
    Gate,
    JobManifest,
    as_dict,
    get_peak_memory_mb,
    prepare_output_path,
    run_ffmpeg,
    run_ffprobe,
    to_float,
    to_str,
    validate_input_file,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class CropError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _parse_ratio(text: str) -> tuple[int, int]:
    value = text.strip()
    parts = value.split(":", 1)
    if len(parts) != 2:
        raise CropError("E_CROP_RATIO_INVALID", "target ratio 必须是 W:H")
    try:
        w = int(parts[0])
        h = int(parts[1])
    except ValueError as exc:
        raise CropError("E_CROP_RATIO_INVALID", "target ratio 必须是整数 W:H") from exc
    if w <= 0 or h <= 0:
        raise CropError("E_CROP_RATIO_INVALID", "target ratio 必须是正整数")
    return w, h


def _pick_input_video(artifacts: dict[str, object]) -> str:
    enhance = as_dict(artifacts.get("enhance"))
    normalized_video = to_str(enhance.get("normalized_video"), "").strip()
    output_path = to_str(artifacts.get("output_path"), "").strip()
    video_path = to_str(artifacts.get("video_path"), "").strip()
    candidate = normalized_video or output_path or video_path
    if not candidate:
        raise CropError(
            "E_CROP_INPUT_MISSING",
            "缺少 artifacts.enhance.normalized_video / artifacts.output_path / artifacts.video_path",
        )
    try:
        return str(validate_input_file(candidate))
    except FileNotFoundError as exc:
        raise CropError("E_CROP_INPUT_NOT_FOUND", str(exc)) from exc


def _resolve_target_ratio(data: dict[str, object], cli_target_ratio: str | None) -> str:
    cli_value = to_str(cli_target_ratio, "").strip()
    if cli_value:
        return cli_value
    enhancement = as_dict(data.get("enhancement"))
    smart_crop = as_dict(enhancement.get("smart_crop"))
    config_value = to_str(smart_crop.get("target_ratio"), "").strip()
    if config_value:
        return config_value
    return "9:16"


def _probe_video_size(input_path: str) -> tuple[int, int]:
    args = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        input_path,
    ]
    completed = run_ffprobe(args, description="probe crop input size")
    try:
        payload = as_dict(cast(object, json.loads(completed.stdout or "{}")))
    except json.JSONDecodeError as exc:
        raise CropError("E_CROP_PROBE_PARSE", "ffprobe 输出解析失败") from exc
    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams:
        raise CropError("E_CROP_PROBE_STREAM", "未找到视频流")
    first = as_dict(streams[0])
    src_w = int(to_float(first.get("width"), 0.0))
    src_h = int(to_float(first.get("height"), 0.0))
    if src_w <= 0 or src_h <= 0:
        raise CropError("E_CROP_PROBE_SIZE", "视频宽高无效")
    return src_w, src_h


def _compute_center_crop(
    src_w: int, src_h: int, ratio_w: int, ratio_h: int
) -> tuple[int, int, int, int]:
    target_ratio = ratio_w / ratio_h
    source_ratio = src_w / src_h

    if source_ratio > target_ratio:
        crop_h = src_h
        crop_w = int(math.floor(crop_h * target_ratio))
    else:
        crop_w = src_w
        crop_h = int(math.floor(crop_w / target_ratio))

    crop_w = max(2, crop_w - (crop_w % 2))
    crop_h = max(2, crop_h - (crop_h % 2))
    if crop_w > src_w:
        crop_w = src_w - (src_w % 2)
    if crop_h > src_h:
        crop_h = src_h - (src_h % 2)
    if crop_w <= 0 or crop_h <= 0:
        raise CropError("E_CROP_SIZE_INVALID", "计算出的裁剪尺寸无效")

    x = max(0, (src_w - crop_w) // 2)
    y = max(0, (src_h - crop_h) // 2)
    return crop_w, crop_h, x, y


def crop_video(job_dir: str, cli_target_ratio: str | None = None) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g5a_enhance_crop", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))

        target_ratio_text = _resolve_target_ratio(data, cli_target_ratio)
        ratio_w, ratio_h = _parse_ratio(target_ratio_text)
        input_path = _pick_input_video(artifacts)
        src_w, src_h = _probe_video_size(input_path)
        crop_w, crop_h, x, y = _compute_center_crop(src_w, src_h, ratio_w, ratio_h)

        output_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "enhanced_cropped.mp4"))
        )
        artifact_path = output_path

        LOGGER.info(
            "开始裁剪 source=%sx%s target_ratio=%s crop=%sx%s offset=(%s,%s)",
            src_w,
            src_h,
            target_ratio_text,
            crop_w,
            crop_h,
            x,
            y,
        )

        filter_expr = "crop={}:{}:{}:{}".format(crop_w, crop_h, x, y)
        args = [
            FFMPEG_BIN,
            "-hide_banner",
            "-y",
            "-i",
            input_path,
            "-vf",
            filter_expr,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            output_path,
        ]
        _ = run_ffmpeg(args, description="enhance center crop")
        _ = validate_input_file(output_path)

        _ = job.update_field("artifacts.enhance.cropped_video", output_path)
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.crop.target_ratio", target_ratio_text
        )
        _ = job.update_field("gates.metrics.g5a_enhance_hard.crop.source_width", src_w)
        _ = job.update_field("gates.metrics.g5a_enhance_hard.crop.source_height", src_h)
        _ = job.update_field("gates.metrics.g5a_enhance_hard.crop.crop_width", crop_w)
        _ = job.update_field("gates.metrics.g5a_enhance_hard.crop.crop_height", crop_h)
        _ = job.update_field("gates.metrics.g5a_enhance_hard.crop.offset_x", x)
        _ = job.update_field("gates.metrics.g5a_enhance_hard.crop.offset_y", y)

        return output_path

    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("crop 失败: %s", error_detail)
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory smart/center crop tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument(
        "--target-ratio",
        default=None,
        help="目标比例 W:H (默认 9:16, 配置 enhancement.smart_crop.target_ratio 可覆盖)",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = crop_video(
        job_dir=cast(str, args.job_dir),
        cli_target_ratio=cast(str | None, args.target_ratio),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
