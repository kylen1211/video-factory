from __future__ import annotations

import argparse
import json
import logging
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
    load_config,
    prepare_output_path,
    run_ffmpeg,
    run_ffprobe,
    to_float,
    to_str,
    validate_input_file,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

_PRESET_FALLBACKS: dict[str, tuple[float, float]] = {
    "youtube": (-14.0, -1.0),
    "broadcast": (-23.0, -1.0),
    "podcast": (-16.0, -1.0),
}


class NormalizeError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _extract_last_json_object(text: str) -> dict[str, object]:
    start = text.rfind("{")
    if start < 0:
        raise NormalizeError("E_LOUDNORM_STATS_MISSING", "未找到 loudnorm JSON 输出")
    chunk = text[start:]
    try:
        parsed_obj = cast(object, json.loads(chunk))
    except json.JSONDecodeError as exc:
        raise NormalizeError(
            "E_LOUDNORM_STATS_PARSE", "解析 loudnorm JSON 失败"
        ) from exc
    if not isinstance(parsed_obj, dict):
        raise NormalizeError("E_LOUDNORM_STATS_TYPE", "loudnorm JSON 结构不合法")
    parsed = cast(dict[object, object], parsed_obj)
    result: dict[str, object] = {}
    for key, value in parsed.items():
        if isinstance(key, str):
            result[key] = value
    return result


def _resolve_profile(config_data: dict[str, object]) -> tuple[str, float, float]:
    profile_name = to_str(config_data.get("loudness_profile"), "youtube") or "youtube"

    profiles = as_dict(config_data.get("loudness_profiles"))
    if not profiles:
        project_config_path = str(Path(__file__).resolve().parents[2] / "config.json")
        try:
            fallback = load_config(project_config_path)
        except Exception:
            fallback = load_config()
        profiles = as_dict(fallback.get("loudness_profiles"))

    selected = as_dict(profiles.get(profile_name)) if profiles else {}
    if selected:
        target_lufs = to_float(selected.get("target_lufs"), -14.0)
        peak_limit = to_float(selected.get("peak_limit"), -1.0)
        return profile_name, target_lufs, peak_limit

    target_lufs, peak_limit = _PRESET_FALLBACKS.get(
        profile_name, _PRESET_FALLBACKS["youtube"]
    )
    return profile_name, target_lufs, peak_limit


def _pick_input_video(artifacts: dict[str, object]) -> str:
    output_path = to_str(artifacts.get("output_path"), "").strip()
    video_path = to_str(artifacts.get("video_path"), "").strip()
    candidate = output_path or video_path
    if not candidate:
        raise NormalizeError(
            "E_NORMALIZE_INPUT_MISSING",
            "缺少 artifacts.output_path 或 artifacts.video_path",
        )
    return str(validate_input_file(candidate))


def _run_loudnorm_pass1(
    input_path: str, target_lufs: float, peak_limit: float
) -> dict[str, object]:
    args = [
        FFMPEG_BIN,
        "-hide_banner",
        "-y",
        "-i",
        input_path,
        "-af",
        "loudnorm=I={}:TP={}:LRA=11:print_format=json".format(target_lufs, peak_limit),
        "-f",
        "null",
        "/dev/null",
    ]
    completed = run_ffmpeg(args, description="loudnorm pass-1")
    return _extract_last_json_object(completed.stderr)


def _run_loudnorm_pass2(
    input_path: str,
    output_path: str,
    target_lufs: float,
    peak_limit: float,
    measured: dict[str, object],
) -> None:
    measured_i = to_float(measured.get("input_i"), 0.0)
    measured_tp = to_float(measured.get("input_tp"), 0.0)
    measured_lra = to_float(measured.get("input_lra"), 0.0)
    measured_thresh = to_float(measured.get("input_thresh"), 0.0)

    filter_expr = (
        "loudnorm=I={}:TP={}:LRA=11:measured_I={}:measured_TP={}:"
        "measured_LRA={}:measured_thresh={}:linear=true"
    ).format(
        target_lufs,
        peak_limit,
        measured_i,
        measured_tp,
        measured_lra,
        measured_thresh,
    )
    args = [
        FFMPEG_BIN,
        "-hide_banner",
        "-y",
        "-i",
        input_path,
        "-af",
        filter_expr,
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        output_path,
    ]
    _ = run_ffmpeg(args, description="loudnorm pass-2")


def _probe_duration_seconds(path: str) -> float:
    args = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        path,
    ]
    completed = run_ffprobe(args, description="probe normalized output duration")
    payload_obj = cast(object, json.loads(completed.stdout or "{}"))
    payload = as_dict(payload_obj)
    format_data = as_dict(payload.get("format"))
    return to_float(format_data.get("duration"), 0.0)


def _verify_output_loudness(
    output_path: str,
    target_lufs: float,
    peak_limit: float,
) -> tuple[float, float]:
    stats = _run_loudnorm_pass1(output_path, target_lufs, peak_limit)
    measured_lufs = to_float(stats.get("input_i"), 0.0)
    measured_peak = to_float(stats.get("input_tp"), 0.0)
    return measured_lufs, measured_peak


def normalize(job_dir: str) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g5a_enhance", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        _ = job.update_stage("enhance", "running")

        data = job.load()
        config_data = as_dict(data.get("config"))
        artifacts = as_dict(data.get("artifacts"))

        profile_name, target_lufs, peak_limit = _resolve_profile(config_data)
        input_path = _pick_input_video(artifacts)
        output_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "enhanced_normalized.mp4"))
        )
        artifact_path = output_path

        LOGGER.info(
            "开始响度归一化 profile=%s target_lufs=%s peak_limit=%s",
            profile_name,
            target_lufs,
            peak_limit,
        )

        pass1_stats = _run_loudnorm_pass1(input_path, target_lufs, peak_limit)
        _run_loudnorm_pass2(
            input_path=input_path,
            output_path=output_path,
            target_lufs=target_lufs,
            peak_limit=peak_limit,
            measured=pass1_stats,
        )

        _ = validate_input_file(output_path)
        duration_s = _probe_duration_seconds(output_path)
        measured_lufs, measured_peak = _verify_output_loudness(
            output_path=output_path,
            target_lufs=target_lufs,
            peak_limit=peak_limit,
        )

        tolerance = 2.0
        _ = gate.check(
            abs(measured_lufs - target_lufs) <= tolerance,
            "lufs_check",
            "target={:.2f} measured={:.2f} tolerance={:.2f}".format(
                target_lufs,
                measured_lufs,
                tolerance,
            ),
        )
        _ = gate.check(
            measured_peak <= peak_limit,
            "peak_check",
            "limit={:.2f} measured={:.2f}".format(peak_limit, measured_peak),
        )

        _ = job.update_field("artifacts.enhance.normalized_video", output_path)
        _ = job.update_field("gates.metrics.g5a_enhance_hard.target_lufs", target_lufs)
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.measured_lufs", measured_lufs
        )
        _ = job.update_field("gates.metrics.g5a_enhance_hard.peak_limit", peak_limit)
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.measured_peak", measured_peak
        )
        _ = job.update_field("gates.metrics.g5a_enhance_hard.profile", profile_name)

        _ = job.update_stage("enhance", "done")
        return output_path

    except Exception as exc:
        error_detail = str(exc)
        error_code = (
            exc.code if isinstance(exc, NormalizeError) else "E_NORMALIZE_UNKNOWN"
        )
        LOGGER.exception("normalize 失败: %s", error_detail)
        try:
            _ = job.update_stage("enhance", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 enhance failed 状态失败")
        raise
    finally:
        elapsed = time.monotonic() - start_ts
        duration_s = elapsed
        if artifact_path:
            try:
                duration_s = _probe_duration_seconds(artifact_path)
            except Exception:
                LOGGER.warning("读取输出时长失败, 使用执行耗时记录 metrics")
        gate.record_metrics(
            duration_s=duration_s,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Video Factory loudness normalization tool"
    )
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = normalize(cast(str, args.job_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
