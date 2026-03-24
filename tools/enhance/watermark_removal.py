"""watermark_removal — 固定水印自动检测与去除工具

独立使用:
  uv run python3 tools/enhance/watermark_removal.py --input video.mp4 --output clean.mp4
流水线集成:
  uv run python3 tools/enhance/watermark_removal.py --job-dir <JOB_DIR>

Author: Jimi
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import numpy as np

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    FFMPEG_BIN,
    Gate,
    JobManifest,
    as_dict,
    get_peak_memory_mb,
    prepare_output_path,
    to_float,
    to_str,
    validate_input_file,
)
from tools.core.log_setup import setup_logging
from tools.core.probe import get_media_info
from tools.enhance.wm_cover import cover_watermark
from tools.enhance.wm_detect import detect_watermark
from tools.enhance.wm_inpaint import inpaint_watermark, is_lama_available
from tools.enhance.wm_subtract import (
    DEFAULT_PARAMS as SUBTRACT_DEFAULTS,
    subtract_watermark,
)

LOGGER = logging.getLogger(__name__)

_DEFAULT_WM_CONFIG: dict[str, Any] = {
    "strategy": "auto",
    "detected_region": None,
    "detection_confidence": 0.0,
    "has_watermark": False,
    "executed_strategy": None,
    "fallback_reason": None,
    "subtract_params": dict(SUBTRACT_DEFAULTS),
}

_DEFAULT_WM_ARTIFACTS: dict[str, Any] = {
    "output_video": "",
    "detection_mask_path": "",
    "alpha_map_path": "",
    "template_image_path": "",
}


class WatermarkRemovalError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _resolve_strategy(strategy: str) -> str:
    normalized = strategy.strip().lower()
    if normalized not in ("auto", "cover", "subtract", "inpaint"):
        LOGGER.warning(
            "[watermark_removal] unknown strategy '%s', defaulting to 'auto'", strategy
        )
        return "auto"
    return normalized


def _pick_input_video_pipeline(artifacts: dict[str, Any]) -> str:
    enhance = as_dict(artifacts.get("enhance"))
    candidates = [
        to_str(enhance.get("cropped_video"), "").strip(),
        to_str(enhance.get("normalized_video"), "").strip(),
        to_str(artifacts.get("scene_assembled_path"), "").strip(),
        to_str(artifacts.get("video_path"), "").strip(),
    ]
    for c in candidates:
        if c:
            try:
                return str(validate_input_file(c))
            except FileNotFoundError:
                continue

    raise WatermarkRemovalError(
        "E_WMR_INPUT_MISSING",
        "No valid input video found in artifacts",
    )


def _gate_g7_verify(
    gate: Gate,
    input_video: str,
    output_video: str,
    region: dict[str, int] | None,
) -> dict[str, Any]:
    """Gate G7: 验证输出文件完整性, 时长, 分辨率, 水印区域差异, 非水印区域 PSNR"""
    metrics: dict[str, Any] = {}

    out_path = Path(output_video)
    exists_ok = out_path.exists() and out_path.is_file() and out_path.stat().st_size > 0
    gate.check(exists_ok, "g7.1_output_exists", f"exists={exists_ok}")
    metrics["g7_1_output_exists"] = exists_ok
    if not exists_ok:
        return metrics

    input_info = get_media_info(input_video)
    output_info = get_media_info(output_video)

    in_dur = to_float(input_info.get("duration_s"), 0.0)
    out_dur = to_float(output_info.get("duration_s"), 0.0)
    dur_diff = abs(out_dur - in_dur) / in_dur if in_dur > 0 else 0.0
    dur_ok = dur_diff <= 0.005
    gate.check(dur_ok, "g7.2_duration", f"diff_pct={dur_diff:.6f}")
    metrics["g7_2_duration_diff_pct"] = round(dur_diff, 6)

    in_w, in_h = int(input_info.get("width", 0)), int(input_info.get("height", 0))
    out_w, out_h = int(output_info.get("width", 0)), int(output_info.get("height", 0))
    res_ok = in_w == out_w and in_h == out_h
    gate.check(res_ok, "g7.3_resolution", f"in={in_w}x{in_h} out={out_w}x{out_h}")
    metrics["g7_3_resolution_match"] = res_ok

    if region is not None:
        try:
            _verify_region_diff(
                gate, input_video, output_video, region, in_w, in_h, metrics
            )
        except Exception as exc:
            LOGGER.warning("[watermark_removal] G7.4/G7.5 verification failed: %s", exc)
            gate.warn("g7.4_region_diff", f"verification error: {exc}")

    return metrics


def _verify_region_diff(
    gate: Gate,
    input_video: str,
    output_video: str,
    region: dict[str, int],
    width: int,
    height: int,
    metrics: dict[str, Any],
) -> None:
    x, y, w, h = region["x"], region["y"], region["width"], region["height"]
    frame_bytes = width * height * 3

    def _extract_mid_frame(video: str) -> np.ndarray | None:
        args = [
            FFMPEG_BIN,
            "-ss",
            "5",
            "-i",
            video,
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
        if len(cp.stdout) < frame_bytes:
            return None
        return (
            np.frombuffer(cp.stdout[:frame_bytes], dtype=np.uint8)
            .reshape(height, width, 3)
            .astype(np.float64)
        )

    frame_in = _extract_mid_frame(input_video)
    frame_out = _extract_mid_frame(output_video)
    if frame_in is None or frame_out is None:
        gate.warn("g7.4_region_diff", "failed to extract comparison frames")
        return

    region_mse = float(
        np.mean((frame_in[y : y + h, x : x + w] - frame_out[y : y + h, x : x + w]) ** 2)
    )
    if region_mse <= 10.0:
        gate.warn("g7.4_region_diff", f"region_mse={region_mse:.2f} (low)")
    else:
        gate.check(True, "g7.4_region_diff", f"region_mse={region_mse:.2f}")
    metrics["g7_4_region_diff_mse"] = round(region_mse, 2)

    mask = np.ones((height, width), dtype=bool)
    mask[y : y + h, x : x + w] = False
    mse_non = float(np.mean((frame_in[mask] - frame_out[mask]) ** 2))
    psnr = 100.0 if mse_non < 1e-10 else float(10 * np.log10(255.0**2 / mse_non))
    psnr_ok = psnr > 40.0
    gate.check(psnr_ok, "g7.5_no_regression", f"non_region_psnr={psnr:.1f}dB")
    metrics["g7_5_nonregion_psnr_db"] = round(psnr, 1)


def _run_core(
    input_video: str,
    output_dir: str,
    strategy: str,
    subtract_params: dict[str, Any],
    output_filename: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "has_watermark": False,
        "detection_confidence": 0.0,
        "detected_region": None,
        "detection_result": "none",
        "executed_strategy": None,
        "fallback_reason": None,
        "output_video": "",
        "detection_mask_path": "",
        "alpha_map_path": "",
        "template_image_path": "",
    }

    LOGGER.info("[watermark_removal] Step 1: detecting watermark")
    detect_result = detect_watermark(input_video)

    result["has_watermark"] = detect_result["has_watermark"]
    result["detection_confidence"] = detect_result["detection_confidence"]
    result["detected_region"] = detect_result["detected_region"]
    result["detection_result"] = detect_result["detection_result"]

    if not detect_result["has_watermark"]:
        LOGGER.info(
            "[watermark_removal] no watermark detected, copying input to output"
        )
        fname = output_filename or "wm_removal_output.mp4"
        out_path = str(Path(output_dir) / fname)
        shutil.copy2(input_video, out_path)
        result["output_video"] = out_path
        return result

    region = detect_result["detected_region"]

    if strategy == "auto":
        if is_lama_available():
            effective_strategy = "inpaint"
        else:
            effective_strategy = "cover"
    else:
        effective_strategy = strategy

    LOGGER.info(
        "[watermark_removal] strategy: requested=%s effective=%s lama=%s",
        strategy,
        effective_strategy,
        is_lama_available(),
    )

    if effective_strategy == "subtract":
        return _execute_subtract_with_fallback(
            input_video,
            output_dir,
            region,
            subtract_params,
            result,
            output_filename,
        )
    if effective_strategy == "inpaint":
        return _execute_inpaint_with_fallback(
            input_video, output_dir, region, result, output_filename
        )
    return _execute_cover(input_video, output_dir, region, result, output_filename)


def _execute_cover(
    input_video: str,
    output_dir: str,
    region: dict[str, int],
    result: dict[str, Any],
    output_filename: str | None = None,
) -> dict[str, Any]:
    out_path = str(Path(output_dir) / (output_filename or "wm_removal_covered.mp4"))
    LOGGER.info("[watermark_removal] executing cover strategy")
    cover_watermark(input_video, out_path, region)
    result["executed_strategy"] = "cover"
    result["output_video"] = out_path
    return result


def _execute_inpaint_with_fallback(
    input_video: str,
    output_dir: str,
    region: dict[str, int],
    result: dict[str, Any],
    output_filename: str | None = None,
) -> dict[str, Any]:
    out_path = str(Path(output_dir) / (output_filename or "wm_removal_inpainted.mp4"))
    try:
        LOGGER.info("[watermark_removal] executing inpaint strategy (LaMa)")
        inpaint_watermark(input_video, out_path, region)
        result["executed_strategy"] = "inpaint"
        result["output_video"] = out_path
        return result
    except Exception as exc:
        LOGGER.warning("[watermark_removal] inpaint failed: %s, fallback to cover", exc)
        result["fallback_reason"] = "E_WMR_INPAINT_EXCEPTION"
        return _execute_cover(input_video, output_dir, region, result, output_filename)


def _execute_subtract_with_fallback(
    input_video: str,
    output_dir: str,
    region: dict[str, int],
    subtract_params: dict[str, Any],
    result: dict[str, Any],
    output_filename: str | None = None,
) -> dict[str, Any]:
    sub_path = str(Path(output_dir) / (output_filename or "wm_removal_subtracted.mp4"))
    try:
        LOGGER.info("[watermark_removal] executing subtract strategy")
        sub_result = subtract_watermark(input_video, sub_path, region, subtract_params)

        if sub_result.get("fallback_reason"):
            reason = sub_result["fallback_reason"]
            LOGGER.warning(
                "[watermark_removal] subtract pre-check failed: %s, fallback",
                reason,
            )
            result["fallback_reason"] = reason
            return _execute_inpaint_with_fallback(
                input_video, output_dir, region, result, output_filename
            )

        result["executed_strategy"] = "subtract"
        result["output_video"] = sub_path
        result["alpha_map_path"] = sub_result.get("alpha_map_path", "")
        result["template_image_path"] = sub_result.get("template_image_path", "")
        return result

    except Exception as exc:
        LOGGER.warning("[watermark_removal] subtract failed: %s, fallback", exc)
        result["fallback_reason"] = "E_WMR_SUBTRACT_EXCEPTION"
        return _execute_inpaint_with_fallback(
            input_video, output_dir, region, result, output_filename
        )


def run_watermark_removal_pipeline(job_dir: str) -> dict[str, Any]:
    """流水线模式入口: 读 job.json -> 检测 -> 执行策略 -> Gate G7 验证"""
    resolved_dir = Path(job_dir).expanduser().resolve()
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise WatermarkRemovalError(
            "E_WMR_JOB_DIR", f"job_dir not found: {resolved_dir}"
        )

    job = JobManifest(str(resolved_dir))
    gate = Gate("g7_watermark_removal", job)
    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        job.update_stage("watermark_removal", "running")
        data = job.load()

        wm_config = as_dict(data.get("watermark_removal"))
        if not wm_config:
            wm_config = dict(_DEFAULT_WM_CONFIG)

        strategy = _resolve_strategy(to_str(wm_config.get("strategy"), "auto"))
        subtract_params = as_dict(wm_config.get("subtract_params"))
        if not subtract_params:
            subtract_params = dict(SUBTRACT_DEFAULTS)

        artifacts = as_dict(data.get("artifacts"))
        input_video = _pick_input_video_pipeline(artifacts)
        LOGGER.info(
            "[watermark_removal] pipeline: input=%s strategy=%s", input_video, strategy
        )

        result = _run_core(
            input_video=input_video,
            output_dir=str(resolved_dir),
            strategy=strategy,
            subtract_params=subtract_params,
        )

        job.update_field(
            "watermark_removal",
            {
                "strategy": strategy,
                "has_watermark": result["has_watermark"],
                "detection_confidence": result["detection_confidence"],
                "detected_region": result["detected_region"],
                "executed_strategy": result["executed_strategy"],
                "fallback_reason": result["fallback_reason"],
                "subtract_params": subtract_params,
            },
        )

        job.update_field(
            "artifacts.watermark_removal",
            {
                "output_video": result["output_video"],
                "detection_mask_path": result.get("detection_mask_path", ""),
                "alpha_map_path": result.get("alpha_map_path", ""),
                "template_image_path": result.get("template_image_path", ""),
            },
        )
        artifact_path = result["output_video"]

        gate_metrics = _gate_g7_verify(
            gate,
            input_video,
            result["output_video"],
            result["detected_region"],
        )
        gate_metrics.update(
            {
                "duration_s": round(time.monotonic() - start_ts, 3),
                "peak_memory_mb": get_peak_memory_mb(),
                "detection_result": result["detection_result"],
                "detection_confidence": result["detection_confidence"],
                "detected_region": result["detected_region"],
                "requested_strategy": strategy,
                "executed_strategy": result["executed_strategy"],
                "fallback_reason": result["fallback_reason"],
            }
        )
        job.update_field("gates.metrics.g7_watermark_removal", gate_metrics)
        job.update_stage("watermark_removal", "done")

        return {
            "status": "done",
            "job_dir": str(resolved_dir),
            "output_path": result["output_video"],
            "has_watermark": result["has_watermark"],
            "strategy": result["executed_strategy"],
        }

    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("[watermark_removal] pipeline failed: %s", error_detail)
        try:
            job.update_stage(
                "watermark_removal",
                "failed",
                error_code=getattr(exc, "code", "E_WMR_UNKNOWN"),
            )
        except Exception:
            pass
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def run_watermark_removal_standalone(
    input_path: str,
    output_path: str,
    strategy: str = "auto",
) -> dict[str, Any]:
    """独立 CLI 模式: 检测 + 执行, 不依赖 job.json"""
    input_file = str(validate_input_file(input_path))
    output_file = str(prepare_output_path(output_path))
    strategy = _resolve_strategy(strategy)

    result = _run_core(
        input_video=input_file,
        output_dir=str(Path(output_file).parent),
        strategy=strategy,
        subtract_params=dict(SUBTRACT_DEFAULTS),
        output_filename=Path(output_file).name,
    )

    if result["output_video"] != output_file:
        shutil.move(result["output_video"], output_file)
        result["output_video"] = output_file

    LOGGER.info(
        "[watermark_removal] standalone done: has_watermark=%s strategy=%s output=%s",
        result["has_watermark"],
        result["executed_strategy"],
        result["output_video"],
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory watermark removal tool")
    group = parser.add_mutually_exclusive_group(required=True)
    _ = group.add_argument("--job-dir", help="Pipeline mode: job directory path")
    _ = group.add_argument("--input", help="Standalone mode: input video path")
    _ = parser.add_argument("--output", help="Standalone mode: output video path")
    _ = parser.add_argument(
        "--strategy",
        default="auto",
        choices=["auto", "cover", "subtract", "inpaint"],
        help="Watermark removal strategy (default: auto)",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="Log level")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    if args.job_dir:
        run_watermark_removal_pipeline(job_dir=cast(str, args.job_dir))
    else:
        if not args.output:
            parser.error("--output is required in standalone mode (when using --input)")
        run_watermark_removal_standalone(
            input_path=cast(str, args.input),
            output_path=cast(str, args.output),
            strategy=cast(str, args.strategy),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
