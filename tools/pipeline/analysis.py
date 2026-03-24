#!/usr/bin/env python3
"""vf_analysis - analysis stage executor. Author: Jimi"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Callable, Protocol, cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.core.log_setup import setup_logging


class _JobManifestProtocol(Protocol):
    def __init__(self, job_dir: str) -> None: ...

    def load(self) -> dict[str, object]: ...

    def update_stage(
        self, stage: str, status: str, error_code: str | None = None
    ) -> dict[str, object]: ...

    def update_field(self, path: str, value: object) -> dict[str, object]: ...


class _GateProtocol(Protocol):
    def __init__(self, gate_name: str, job: _JobManifestProtocol) -> None: ...

    def check(self, condition: bool, gate_id: str, message: str) -> bool: ...

    def warn(self, gate_id: str, message: str) -> None: ...

    def record_metrics(
        self,
        duration_s: float,
        peak_memory_mb: float,
        error_detail: str | None = None,
        artifact_path: str | None = None,
    ) -> None: ...


class _TimelineManifestProtocol(Protocol):
    def __init__(self, job_dir: str) -> None: ...

    def create(self, segments: list[dict[str, object]]) -> dict[str, object]: ...


_COMMON = importlib.import_module("tools.common")
Gate = cast(type[_GateProtocol], getattr(_COMMON, "Gate"))
JobManifest = cast(type[_JobManifestProtocol], getattr(_COMMON, "JobManifest"))
TimelineManifest = cast(
    type[_TimelineManifestProtocol], getattr(_COMMON, "TimelineManifest")
)
SEGMENT_TYPES = cast(tuple[str, ...], getattr(_COMMON, "SEGMENT_TYPES"))
get_peak_memory_mb = cast(Callable[[], float], getattr(_COMMON, "get_peak_memory_mb"))
load_config = cast(Callable[[], dict[str, object]], getattr(_COMMON, "load_config"))

_ERR = importlib.import_module("tools.core.error_codes")
ErrorCategory = cast(type, getattr(_ERR, "ErrorCategory"))
classify_error = cast(Callable[[str], object], getattr(_ERR, "classify_error"))

_FP = importlib.import_module("tools.core.fingerprint")
compute_stage_input_fingerprint = cast(
    Callable[[str, str], str], getattr(_FP, "compute_stage_input_fingerprint")
)
store_fingerprint = cast(
    Callable[[str, str, str], None], getattr(_FP, "store_fingerprint")
)

LOGGER = logging.getLogger(__name__)


class AnalysisError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _safe_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _safe_str(value: object, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        out: dict[str, object] = {}
        for key, item in raw.items():
            if isinstance(key, str):
                out[key] = item
        return out
    return {}


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return cast(list[object], value)
    return []


def _normalized_segments(raw_segments: list[object]) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for item in raw_segments:
        seg = _as_dict(item)
        if not seg:
            continue

        start = _safe_float(seg.get("start"), -1.0)
        end = _safe_float(seg.get("end"), -1.0)
        if start < 0 or end < 0:
            continue

        if end < start:
            start, end = end, start

        normalized.append(
            {
                "text": _safe_str(seg.get("text")).strip(),
                "start": round(start, 3),
                "end": round(end, 3),
            }
        )
    return normalized


_CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_PATTERN = re.compile(r"[A-Za-z]")


def _detect_language_hint(segments: list[dict[str, object]]) -> str:
    text = " ".join(_safe_str(seg.get("text")) for seg in segments)
    if not text:
        return "mixed"

    cjk_count = len(_CJK_PATTERN.findall(text))
    latin_count = len(_LATIN_PATTERN.findall(text))
    measured = cjk_count + latin_count
    if measured <= 0:
        return "mixed"

    cjk_ratio = cjk_count / measured
    latin_ratio = latin_count / measured

    if cjk_ratio > 0.5:
        return "zh"
    if latin_ratio > 0.5:
        return "en"
    return "mixed"


def _extract_analysis_result(
    segments: list[dict[str, object]],
    video_duration_s: float,
) -> dict[str, object]:
    durations = [
        max(0.0, _safe_float(seg.get("end")) - _safe_float(seg.get("start")))
        for seg in segments
    ]
    total_coverage_s = sum(durations)
    total_segments = len(segments)

    coverage_ratio = 0.0
    if video_duration_s > 0:
        coverage_ratio = total_coverage_s / video_duration_s

    avg_duration = total_coverage_s / total_segments if total_segments > 0 else 0.0
    min_duration = min(durations) if durations else 0.0
    max_duration = max(durations) if durations else 0.0

    return {
        "total_segments": total_segments,
        "total_duration_coverage_s": round(total_coverage_s, 3),
        "video_duration_s": round(video_duration_s, 3),
        "coverage_ratio": round(coverage_ratio, 6),
        "avg_segment_duration_s": round(avg_duration, 3),
        "min_segment_duration_s": round(min_duration, 3),
        "max_segment_duration_s": round(max_duration, 3),
        "language_hint": _detect_language_hint(segments),
    }


def _gate_2_check_subtitle_count(
    gate: _GateProtocol, segments: list[dict[str, object]]
) -> None:
    """gate_2.1: subtitle segments count > 0"""
    count = len(segments)
    if count > 0:
        _ = gate.check(True, "gate_2.1_subtitle_count", f"count={count}")
    else:
        gate.warn("gate_2.1_subtitle_count", "字幕段数量为 0")


def _gate_2_check_coverage(
    gate: _GateProtocol, coverage_ratio: float, config: dict[str, object]
) -> None:
    """gate_2.2: coverage >= config threshold (0.82)"""
    threshold = _safe_float(config.get("script_coverage_min"), 0.82)
    if coverage_ratio >= threshold:
        _ = gate.check(
            True,
            "gate_2.2_coverage",
            f"coverage_ratio={coverage_ratio:.6f} threshold={threshold:.6f}",
        )
    else:
        gate.warn(
            "gate_2.2_coverage",
            f"coverage_ratio={coverage_ratio:.6f} threshold={threshold:.6f}",
        )


def _gate_2_check_script_length(
    gate: _GateProtocol,
    cn_script: str,
    video_duration_s: float,
    config: dict[str, object],
) -> None:
    """gate_2.3: script length / 3 ≈ video duration (deviation <= 20%)"""
    max_deviation_pct = _safe_float(config.get("max_script_deviation_pct"), 20.0)
    max_deviation_ratio = max_deviation_pct / 100.0

    char_count = len(cn_script.strip())
    estimated_tts_s = char_count / 3.0 if char_count > 0 else 0.0

    if video_duration_s <= 0:
        gate.warn(
            "gate_2.3_script_length",
            f"video_duration_s={video_duration_s:.3f} 无法校验脚本偏差",
        )
        return

    deviation = abs(estimated_tts_s - video_duration_s) / video_duration_s
    message = (
        f"chars={char_count} est_tts_s={estimated_tts_s:.3f} "
        f"video_s={video_duration_s:.3f} deviation={deviation:.6f} "
        f"limit={max_deviation_ratio:.6f}"
    )
    if deviation <= max_deviation_ratio:
        _ = gate.check(True, "gate_2.3_script_length", message)
    else:
        gate.warn("gate_2.3_script_length", message)


def _gate_2_check_data_points(
    gate: _GateProtocol,
    data_points: list[object],
    video_duration_s: float,
) -> None:
    """gate_2.4: data_point timestamps within video duration"""
    if not data_points:
        _ = gate.check(True, "gate_2.4_data_points", "无 data_points，跳过时间戳校验")
        return

    invalid_count = 0
    for point in data_points:
        item = _as_dict(point)
        ts = _safe_float(item.get("timestamp_s"), -1.0)
        if ts < 0:
            invalid_count += 1
            continue
        if video_duration_s > 0 and ts > video_duration_s:
            invalid_count += 1

    message = (
        f"total={len(data_points)} invalid={invalid_count} "
        f"video_duration_s={video_duration_s:.3f}"
    )
    if invalid_count == 0:
        _ = gate.check(True, "gate_2.4_data_points", message)
    else:
        gate.warn("gate_2.4_data_points", message)


def run_analysis(job_dir: str) -> dict[str, object]:
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    if not resolved_job_dir.exists() or not resolved_job_dir.is_dir():
        raise AnalysisError("E_ANALYSIS_JOB_DIR", f"job_dir 不存在: {resolved_job_dir}")

    job = JobManifest(str(resolved_job_dir))
    gate = Gate("gate_2", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        manifest = job.load()
        stages = _as_dict(manifest.get("stages"))
        ingest_stage = _as_dict(stages.get("ingest"))
        if _safe_str(ingest_stage.get("status")) != "done":
            raise AnalysisError("E_ANALYSIS_PREREQUISITE", "ingest 阶段未完成")

        _ = job.update_stage("analysis", "running")

        fingerprint = compute_stage_input_fingerprint(str(resolved_job_dir), "analysis")
        store_fingerprint(str(resolved_job_dir), "analysis", fingerprint)

        manifest = job.load()
        config = load_config()
        gate_cfg = _as_dict(_as_dict(config.get("gates")).get("gate_2"))

        artifacts = _as_dict(manifest.get("artifacts"))
        segments = _normalized_segments(_as_list(artifacts.get("subtitle_segments")))
        if not segments:
            raise AnalysisError("E_ANALYSIS_NO_SUBTITLES", "缺少有效 subtitle_segments")

        metadata = _as_dict(artifacts.get("metadata"))
        video_duration_s = _safe_float(metadata.get("duration_s"), 0.0)
        if video_duration_s <= 0:
            raise AnalysisError(
                "E_GATE2_SCHEMA", "缺少或无效 artifacts.metadata.duration_s"
            )

        analysis_result = _extract_analysis_result(segments, video_duration_s)
        _ = job.update_field("artifacts.analysis_result", analysis_result)
        artifact_path = str((resolved_job_dir / "job.json").resolve())

        _gate_2_check_subtitle_count(gate, segments)
        _gate_2_check_coverage(
            gate,
            _safe_float(analysis_result.get("coverage_ratio"), 0.0),
            gate_cfg,
        )
        _gate_2_check_script_length(
            gate,
            _safe_str(artifacts.get("cn_script"), ""),
            video_duration_s,
            gate_cfg,
        )
        _gate_2_check_data_points(
            gate,
            _as_list(artifacts.get("data_points")),
            video_duration_s,
        )

        _ = job.update_stage("analysis", "done")
        return analysis_result

    except Exception as exc:
        error_detail = str(exc)
        error_code = (
            exc.code if isinstance(exc, AnalysisError) else "E_ANALYSIS_UNKNOWN"
        )
        category = classify_error(error_code)
        degradable = getattr(ErrorCategory, "DEGRADABLE", None)
        if category == degradable:
            LOGGER.warning(
                "analysis 失败(可降级): code=%s detail=%s", error_code, error_detail
            )
        else:
            LOGGER.exception(
                "analysis 失败: code=%s detail=%s", error_code, error_detail
            )
        try:
            _ = job.update_stage("analysis", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 analysis failed 状态失败")
        raise
    finally:
        duration_s = time.monotonic() - start_ts
        gate.record_metrics(
            duration_s=duration_s,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def build_segment_bindings(job_dir: str) -> str:
    """Build script-clip segment bindings and write timeline manifest. Author: Jimi"""
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    if not resolved_job_dir.exists() or not resolved_job_dir.is_dir():
        raise AnalysisError("E_ANALYSIS_JOB_DIR", f"job_dir 不存在: {resolved_job_dir}")

    job = JobManifest(str(resolved_job_dir))
    manifest = job.load()

    stages = _as_dict(manifest.get("stages"))
    analysis_stage = _as_dict(stages.get("analysis"))
    if _safe_str(analysis_stage.get("status")) != "done":
        raise AnalysisError("E_ANALYSIS_PREREQUISITE", "analysis 阶段未完成")

    artifacts = _as_dict(manifest.get("artifacts"))
    _ = _as_dict(artifacts.get("analysis_result"))
    _ = _safe_str(artifacts.get("cn_script"), "")
    subtitle_segments = _normalized_segments(
        _as_list(artifacts.get("subtitle_segments"))
    )
    metadata = _as_dict(artifacts.get("metadata"))
    video_duration_s = _safe_float(metadata.get("duration_s"), 0.0)

    if video_duration_s <= 0:
        raise AnalysisError(
            "E_GATE2_SCHEMA", "缺少或无效 artifacts.metadata.duration_s"
        )

    first_threshold = video_duration_s * 0.05
    last_threshold = video_duration_s * 0.95
    valid_segment_types = set(SEGMENT_TYPES)

    segments: list[dict[str, object]] = []
    for index, subtitle_segment in enumerate(subtitle_segments):
        clip_start = _safe_float(subtitle_segment.get("start"), 0.0)
        clip_end = _safe_float(subtitle_segment.get("end"), 0.0)
        text = _safe_str(subtitle_segment.get("text")).strip()

        if text:
            segment_type = "narration"
        elif clip_start <= first_threshold or clip_end >= last_threshold:
            segment_type = "montage"
        else:
            segment_type = "playback"

        if segment_type not in valid_segment_types:
            segment_type = "narration"

        segments.append(
            {
                "segment_id": f"SEG_{index + 1:03d}",
                "type": segment_type,
                "script_text": text,
                "video_clip": {
                    "start_s": round(clip_start, 3),
                    "end_s": round(clip_end, 3),
                },
                "status": "pending",
            }
        )

    timeline_manifest = TimelineManifest(str(resolved_job_dir))
    _ = timeline_manifest.create(segments)

    manifest_path = str((resolved_job_dir / "timeline_manifest.json").resolve())
    LOGGER.info(
        "segment bindings 构建完成: %s segments=%d", manifest_path, len(segments)
    )
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Analysis stage executor")
    _ = parser.add_argument("--job-dir", required=True)
    _ = parser.add_argument("--build-bindings", action="store_true")
    _ = parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    if bool(cast(bool, args.build_bindings)):
        manifest_path = build_segment_bindings(str(cast(str, args.job_dir)))
        LOGGER.info("build-bindings 完成: %s", manifest_path)
        print(manifest_path)
    else:
        result = run_analysis(str(cast(str, args.job_dir)))
        LOGGER.info("analysis 完成: %s", json.dumps(result, ensure_ascii=False))
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
