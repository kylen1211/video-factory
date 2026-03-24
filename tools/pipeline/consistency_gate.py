from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import argparse
import json
import logging
import math
import re
import time
from pathlib import Path
from typing import cast

from tools.common import (
    Gate,
    JobManifest,
    TimelineManifest,
    get_peak_memory_mb,
    load_config,
)
from tools.core.error_codes import ErrorCategory, classify_error
from tools.core.probe import get_media_info

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)
_PUNCT_RE = re.compile(r"[\s\W_]+", flags=re.UNICODE)
_SRT_TS_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}$")


class ConsistencyError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _as_dict(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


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


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    rank = (len(xs) - 1) * q
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(xs[lo])
    w = rank - lo
    return float(xs[lo] * (1.0 - w) + xs[hi] * w)


def _extract_srt_text(srt_path: str) -> str:
    path = Path(srt_path)
    if not path.is_file():
        return ""
    text_lines: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.isdigit() or _SRT_TS_RE.match(line):
            continue
        text_lines.append(line)
    return "".join(text_lines)


def _score_script_subtitle_match(script_text: str, subtitle_text: str) -> float:
    script_chars = {char for char in _PUNCT_RE.sub("", script_text) if char}
    subtitle_chars = {char for char in _PUNCT_RE.sub("", subtitle_text) if char}
    if not script_chars or not subtitle_chars:
        return 0.0
    union = script_chars | subtitle_chars
    if not union:
        return 0.0
    return max(0.0, min(1.0, len(script_chars & subtitle_chars) / len(union)))


def _score_subtitle_audio_align(alignment_p95: float, p95_max_s: float) -> float:
    if p95_max_s <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - alignment_p95 / p95_max_s))


def _score_audio_video_sync(tts_duration_s: float, video_duration_s: float) -> float:
    if video_duration_s <= 0:
        return 0.0
    deviation = abs(tts_duration_s - video_duration_s) / video_duration_s
    return max(0.0, min(1.0, 1.0 - deviation))


def _collect_scores(
    segments: list[dict[str, object]],
    job_dir: Path,
    p95_max_s: float,
    fallback_align_p95: float,
    weights: dict[str, float],
) -> tuple[list[float], list[dict[str, object]]]:
    scores: list[float] = []
    per_segment: list[dict[str, object]] = []
    for segment in segments:
        sid = str(segment.get("segment_id") or "").strip()
        script_text = str(segment.get("script_text") or "").strip()
        subtitle_path = str(segment.get("subtitle_path") or "").strip()
        if not subtitle_path and sid:
            subtitle_path = str((job_dir / "subtitles" / f"{sid}.srt").resolve())
        subtitle_text = _extract_srt_text(subtitle_path)
        clip = _as_dict(segment.get("video_clip"))
        clip_duration_s = max(
            0.0,
            _safe_float(clip.get("end_s"), 0.0) - _safe_float(clip.get("start_s"), 0.0),
        )
        tts_audio_path = str(segment.get("tts_audio_path") or "").strip()
        tts_duration_s = clip_duration_s
        if tts_audio_path and Path(tts_audio_path).is_file():
            media_info = _as_dict(get_media_info(tts_audio_path))
            duration_s = _safe_float(media_info.get("duration_s"), 0.0)
            if duration_s > 0:
                tts_duration_s = duration_s
        alignment_p95 = _safe_float(segment.get("alignment_score"), fallback_align_p95)

        score_match = _score_script_subtitle_match(script_text, subtitle_text)
        score_align = _score_subtitle_audio_align(alignment_p95, p95_max_s)
        score_sync = _score_audio_video_sync(tts_duration_s, clip_duration_s)
        score = (
            weights["script_subtitle_match"] * score_match
            + weights["subtitle_audio_align"] * score_align
            + weights["audio_video_sync"] * score_sync
        )
        score = max(0.0, min(1.0, score))
        scores.append(score)
        per_segment.append(
            {
                "segment_id": sid,
                "score": round(score, 4),
                "breakdown": {
                    "script_subtitle_match": round(score_match, 4),
                    "subtitle_audio_align": round(score_align, 4),
                    "audio_video_sync": round(score_sync, 4),
                    "alignment_p95_s": round(alignment_p95, 4),
                    "tts_duration_s": round(tts_duration_s, 4),
                    "video_clip_duration_s": round(clip_duration_s, 4),
                },
            }
        )
    return scores, per_segment


def run_consistency_gate(job_dir: str) -> dict[str, object]:
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    if not resolved_job_dir.is_dir():
        raise ConsistencyError(
            "E_CONSISTENCY_JOB_DIR", f"job_dir 不存在: {resolved_job_dir}"
        )

    config = cast(dict[str, object], load_config())
    job = JobManifest(str(resolved_job_dir))
    timeline = TimelineManifest(str(resolved_job_dir))
    gate = Gate("gate_consistency", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = str((resolved_job_dir / "job.json").resolve())
    consistency_metrics: dict[str, object] | None = None

    try:
        _ = job.load()
        timeline_data = timeline.load()

        gates_cfg = _as_dict(config.get("gates"))
        gate_cfg = _as_dict(gates_cfg.get("gate_consistency"))
        alignment_cfg = _as_dict(gates_cfg.get("gate_alignment"))
        min_score = _safe_float(gate_cfg.get("min_score"), 0.0)
        target_score = _safe_float(gate_cfg.get("target_score"), 0.0)
        p95_max_s = _safe_float(alignment_cfg.get("p95_max_s"), 0.0)
        if p95_max_s <= 0:
            raise ConsistencyError(
                "E_CONSISTENCY_CONFIG", "gate_alignment.p95_max_s 必须大于 0"
            )
        raw_weights = _as_dict(gate_cfg.get("scoring_weights"))
        script_w = _safe_float(raw_weights.get("script_subtitle_match"), 0.0)
        align_w = _safe_float(raw_weights.get("subtitle_audio_align"), 0.0)
        sync_w = _safe_float(raw_weights.get("audio_video_sync"), 0.0)
        weight_sum = script_w + align_w + sync_w
        if weight_sum <= 0:
            raise ConsistencyError(
                "E_CONSISTENCY_CONFIG", "scoring_weights 总和必须大于 0"
            )
        weights = {
            "script_subtitle_match": script_w / weight_sum,
            "subtitle_audio_align": align_w / weight_sum,
            "audio_video_sync": sync_w / weight_sum,
        }

        raw_segments = timeline_data.get("segments")
        segment_items: list[object] = (
            cast(list[object], raw_segments) if isinstance(raw_segments, list) else []
        )
        segments: list[dict[str, object]] = []
        for item in segment_items:
            if not isinstance(item, dict):
                continue
            segment = cast(dict[str, object], item)
            if str(segment.get("type") or "").strip() == "narration":
                segments.append(segment)

        if not segments:
            gate.warn(
                "gate_consistency.0_sample", "未发现 narration segment, 一致性检查跳过"
            )
            consistency_metrics = {
                "mean": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "sample_count": 0,
                "min_score": round(min_score, 4),
                "target_score": round(target_score, 4),
                "weights": {k: round(v, 4) for k, v in weights.items()},
                "per_segment": [],
            }
            _ = job.update_field("gates.metrics.gate_consistency", consistency_metrics)
            return {
                "job_dir": str(resolved_job_dir),
                "gate": "gate_consistency",
                "degraded": True,
                "reason": "no_narration_segments",
                "metrics": consistency_metrics,
            }

        gate_alignment_metrics = _as_dict(
            _as_dict(_as_dict(job.load().get("gates")).get("metrics")).get(
                "gate_alignment"
            )
        )
        fallback_align_p95 = _safe_float(gate_alignment_metrics.get("p95"), p95_max_s)

        scores, per_segment = _collect_scores(
            segments=segments,
            job_dir=resolved_job_dir,
            p95_max_s=p95_max_s,
            fallback_align_p95=fallback_align_p95,
            weights=weights,
        )
        mean_score = sum(scores) / len(scores) if scores else 0.0
        p90_score = _percentile(scores, 0.90)
        p95_score = _percentile(scores, 0.95)

        consistency_metrics = {
            "mean": round(mean_score, 4),
            "p90": round(p90_score, 4),
            "p95": round(p95_score, 4),
            "sample_count": len(scores),
            "min_score": round(min_score, 4),
            "target_score": round(target_score, 4),
            "weights": {k: round(v, 4) for k, v in weights.items()},
            "alignment_p95_max_s": round(p95_max_s, 4),
            "per_segment": per_segment,
        }
        _ = job.update_field("gates.metrics.gate_consistency", consistency_metrics)

        if mean_score >= min_score:
            _ = gate.check(
                True,
                "gate_consistency.1_mean",
                f"mean={mean_score:.4f} threshold={min_score:.4f}",
            )
        else:
            gate.warn(
                "gate_consistency.1_mean",
                f"mean={mean_score:.4f} < {min_score:.4f} (MVP 降级放行)",
            )

        if p95_score >= min_score:
            _ = gate.check(
                True,
                "gate_consistency.2_p95",
                f"p95={p95_score:.4f} threshold={min_score:.4f}",
            )
        else:
            gate.warn(
                "gate_consistency.2_p95",
                f"p95={p95_score:.4f} < {min_score:.4f} (MVP 降级放行)",
            )
            if classify_error("E_CONSISTENCY_LOW") == ErrorCategory.DEGRADABLE:
                LOGGER.warning(
                    "一致性评分偏低(可降级): mean=%.4f p95=%.4f", mean_score, p95_score
                )

        return {
            "job_dir": str(resolved_job_dir),
            "gate": "gate_consistency",
            "metrics": consistency_metrics,
        }
    except Exception as exc:
        error_detail = str(exc)
        error_code = (
            exc.code if isinstance(exc, ConsistencyError) else "E_CONSISTENCY_UNKNOWN"
        )
        if classify_error(error_code) == ErrorCategory.DEGRADABLE:
            LOGGER.warning(
                "consistency_gate 失败(可降级): code=%s detail=%s",
                error_code,
                error_detail,
            )
            return {
                "job_dir": str(resolved_job_dir),
                "gate": "gate_consistency",
                "degraded": True,
                "error_code": error_code,
                "error_detail": error_detail,
            }
        LOGGER.exception(
            "consistency_gate 失败: code=%s detail=%s", error_code, error_detail
        )
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )
        if consistency_metrics is not None:
            latest = _as_dict(_as_dict(job.load().get("gates")).get("metrics"))
            merged = dict(_as_dict(latest.get("gate_consistency")))
            merged.update(consistency_metrics)
            _ = job.update_field("gates.metrics.gate_consistency", merged)


def main() -> int:
    parser = argparse.ArgumentParser(description="Consistency gate - 3-dim scoring")
    _ = parser.add_argument("--job-dir", required=True)
    _ = parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    job_dir = cast(str, args.job_dir)
    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))
    result = run_consistency_gate(job_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
