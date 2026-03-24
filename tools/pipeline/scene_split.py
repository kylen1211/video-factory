from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    Gate,
    JobManifest,
    as_dict,
    as_list,
    get_peak_memory_mb,
    load_config,
    to_float,
    to_str,
    validate_input_file,
)

_DEFAULT_MIN_SEGMENT_DURATION_S = 1.5


def _load_split_config() -> dict[str, object]:
    try:
        cfg = load_config(str(_Path(__file__).resolve().parents[2] / "config.json"))
        return as_dict(cfg.get("scene_split"))
    except Exception:
        return {}


from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class SceneSplitError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _ensure_scene_mode(job: JobManifest, data: dict[str, object]) -> None:
    production = as_dict(data.get("production"))
    mode = to_str(production.get("mode"), "factory").strip().lower()
    if mode in {"scene", "combined"}:
        return
    LOGGER.warning("scene_split 自动切换 production.mode: %s -> scene", mode)
    _ = job.update_field("production.mode", "scene")


def _normalize_subtitle_segments(raw_segments: list[object]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in raw_segments:
        subtitle = as_dict(item)
        if not subtitle:
            continue

        start_s = to_float(
            subtitle.get("start_s"), to_float(subtitle.get("start"), -1.0)
        )
        end_s = to_float(subtitle.get("end_s"), to_float(subtitle.get("end"), -1.0))
        if start_s < 0 and end_s < 0:
            continue

        start_s = max(0.0, start_s)
        end_s = max(0.0, end_s)
        if end_s <= start_s:
            continue

        normalized.append(
            {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "text": to_str(subtitle.get("text"), "").strip(),
            }
        )

    normalized.sort(
        key=lambda x: (to_float(x.get("start_s"), 0.0), to_float(x.get("end_s"), 0.0))
    )
    return normalized


def _normalize_scene_ranges(raw_ranges: object) -> list[dict[str, float]]:
    ranges: list[dict[str, float]] = []
    for item in as_list(raw_ranges):
        payload = as_dict(item)
        if not payload:
            continue

        start_s = to_float(payload.get("start_s"), to_float(payload.get("start"), -1.0))
        end_s = to_float(payload.get("end_s"), to_float(payload.get("end"), -1.0))
        if start_s < 0 and end_s < 0:
            continue

        start_s = max(0.0, start_s)
        end_s = max(0.0, end_s)
        if end_s <= start_s:
            continue

        ranges.append(
            {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
            }
        )

    ranges.sort(key=lambda x: (x["start_s"], x["end_s"]))
    return ranges


def _load_scene_ranges(scene_changes_path: str) -> list[dict[str, float]]:
    path = Path(scene_changes_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise SceneSplitError(
            "E_SCENE_SPLIT_SCENE_FILE_NOT_FOUND", f"scene changes 文件不存在: {path}"
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SceneSplitError(
            "E_SCENE_SPLIT_SCENE_FILE_INVALID", f"scene changes JSON 无法解析: {exc}"
        ) from exc

    if isinstance(payload, dict):
        candidates = payload.get("scene_changes")
        if candidates is None:
            candidates = payload.get("scenes")
        ranges = _normalize_scene_ranges(candidates)
    else:
        ranges = _normalize_scene_ranges(payload)

    if not ranges:
        raise SceneSplitError(
            "E_SCENE_SPLIT_SCENE_EMPTY", "scene changes 文件中无有效区间"
        )
    return ranges


def _compose_scene_segment(
    scene_index: int,
    start_s: float,
    end_s: float,
    subtitles: list[dict[str, Any]],
    segment_type: str = "narration",
) -> dict[str, Any]:
    text = " ".join(
        [
            to_str(item.get("text"), "").strip()
            for item in subtitles
            if to_str(item.get("text"), "").strip()
        ]
    )
    duration_s = max(0.0, end_s - start_s)
    return {
        "scene_id": f"S{scene_index:03d}",
        "type": segment_type,
        "start_s": round(start_s, 3),
        "end_s": round(end_s, 3),
        "duration_s": round(duration_s, 3),
        "text": text,
        "subtitle_count": len(subtitles),
    }


def _build_segments_from_scene_ranges(
    scene_ranges: list[dict[str, float]],
    subtitles: list[dict[str, Any]],
    preserve_visual_only: bool = True,
) -> list[dict[str, Any]]:
    scene_segments: list[dict[str, Any]] = []
    for scene_range in scene_ranges:
        start_s = to_float(scene_range.get("start_s"), 0.0)
        end_s = to_float(scene_range.get("end_s"), 0.0)
        if end_s <= start_s:
            continue

        overlaps = [
            subtitle
            for subtitle in subtitles
            if to_float(subtitle.get("end_s"), 0.0) > start_s
            and to_float(subtitle.get("start_s"), 0.0) < end_s
        ]

        if not overlaps:
            if preserve_visual_only:
                scene_segments.append(
                    _compose_scene_segment(
                        scene_index=len(scene_segments) + 1,
                        start_s=start_s,
                        end_s=end_s,
                        subtitles=[],
                        segment_type="visual_only",
                    )
                )
            continue

        seg_start = max(
            start_s, min(to_float(item.get("start_s"), start_s) for item in overlaps)
        )
        seg_end = min(
            end_s, max(to_float(item.get("end_s"), end_s) for item in overlaps)
        )
        if seg_end <= seg_start:
            continue

        scene_segments.append(
            _compose_scene_segment(
                scene_index=len(scene_segments) + 1,
                start_s=seg_start,
                end_s=seg_end,
                subtitles=overlaps,
                segment_type="narration",
            )
        )

    return scene_segments


def _build_segments_from_subtitles(
    subtitles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    scene_segments: list[dict[str, Any]] = []
    for subtitle in subtitles:
        start_s = to_float(subtitle.get("start_s"), 0.0)
        end_s = to_float(subtitle.get("end_s"), 0.0)
        if end_s <= start_s:
            continue

        scene_segments.append(
            _compose_scene_segment(
                scene_index=len(scene_segments) + 1,
                start_s=start_s,
                end_s=end_s,
                subtitles=[subtitle],
            )
        )
    return scene_segments


def _merge_short_segments(
    segments: list[dict[str, Any]],
    min_duration_s: float,
) -> list[dict[str, Any]]:
    if min_duration_s <= 0 or not segments:
        return segments

    result: list[dict[str, Any]] = list(segments)

    changed = True
    while changed:
        changed = False
        merged: list[dict[str, Any]] = []
        skip_next = False
        for i, seg in enumerate(result):
            if skip_next:
                skip_next = False
                continue
            dur = to_float(seg.get("duration_s"), 0.0)
            if dur >= min_duration_s:
                merged.append(seg)
                continue

            if i + 1 < len(result):
                nxt = result[i + 1]
                nxt["start_s"] = round(to_float(seg.get("start_s"), 0.0), 3)
                nxt["duration_s"] = round(
                    to_float(nxt.get("end_s"), 0.0) - to_float(nxt["start_s"], 0.0), 3
                )
                if to_str(seg.get("text"), "").strip():
                    nxt_text = to_str(nxt.get("text"), "").strip()
                    seg_text = to_str(seg.get("text"), "").strip()
                    nxt["text"] = (
                        f"{seg_text} {nxt_text}".strip() if nxt_text else seg_text
                    )
                    nxt["subtitle_count"] = int(seg.get("subtitle_count", 0)) + int(
                        nxt.get("subtitle_count", 0)
                    )
                LOGGER.debug(
                    "merge forward: %s (%.3fs) -> %s",
                    seg.get("scene_id"),
                    dur,
                    nxt.get("scene_id"),
                )
                changed = True
                continue

            if merged:
                prev = merged[-1]
                prev["end_s"] = round(to_float(seg.get("end_s"), 0.0), 3)
                prev["duration_s"] = round(
                    to_float(prev.get("end_s"), 0.0)
                    - to_float(prev.get("start_s"), 0.0),
                    3,
                )
                if to_str(seg.get("text"), "").strip():
                    prev_text = to_str(prev.get("text"), "").strip()
                    seg_text = to_str(seg.get("text"), "").strip()
                    prev["text"] = (
                        f"{prev_text} {seg_text}".strip() if prev_text else seg_text
                    )
                    prev["subtitle_count"] = int(prev.get("subtitle_count", 0)) + int(
                        seg.get("subtitle_count", 0)
                    )
                LOGGER.debug(
                    "merge backward: %s (%.3fs) -> %s",
                    seg.get("scene_id"),
                    dur,
                    prev.get("scene_id"),
                )
                changed = True
                continue

            merged.append(seg)

        result = merged

    return result


def _calc_subtitle_coverage_ratio(
    subtitles: list[dict[str, Any]],
    scene_segments: list[dict[str, Any]],
) -> float:
    total_duration = sum(
        max(0.0, to_float(sub.get("end_s"), 0.0) - to_float(sub.get("start_s"), 0.0))
        for sub in subtitles
    )
    if total_duration <= 0:
        return 0.0

    covered_indices: set[int] = set()
    for segment in scene_segments:
        seg_start = to_float(segment.get("start_s"), 0.0)
        seg_end = to_float(segment.get("end_s"), 0.0)
        if seg_end <= seg_start:
            continue
        for idx, subtitle in enumerate(subtitles):
            sub_start = to_float(subtitle.get("start_s"), 0.0)
            sub_end = to_float(subtitle.get("end_s"), 0.0)
            if sub_end > seg_start and sub_start < seg_end:
                covered_indices.add(idx)

    covered_duration = sum(
        max(
            0.0,
            to_float(subtitles[idx].get("end_s"), 0.0)
            - to_float(subtitles[idx].get("start_s"), 0.0),
        )
        for idx in covered_indices
    )
    return min(1.0, max(0.0, covered_duration / total_duration))


def split_scenes(job_dir: str) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g6_scene", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        _ensure_scene_mode(job, data)

        _ = job.update_stage("scene_split", "running")
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))

        video_path = to_str(artifacts.get("source_video_path"), "").strip()
        if not video_path:
            video_path = to_str(artifacts.get("video_path"), "").strip()
        if not video_path:
            raise SceneSplitError(
                "E_SCENE_SPLIT_VIDEO_MISSING",
                "缺少 artifacts.source_video_path/artifacts.video_path",
            )
        _ = validate_input_file(video_path)

        subtitle_raw = as_list(artifacts.get("subtitle_segments"))
        if not subtitle_raw:
            raise SceneSplitError(
                "E_SCENE_SPLIT_SUBTITLE_MISSING", "缺少 artifacts.subtitle_segments"
            )

        subtitles = _normalize_subtitle_segments(subtitle_raw)
        if not subtitles:
            raise SceneSplitError(
                "E_SCENE_SPLIT_SUBTITLE_EMPTY", "无有效字幕区间可用于切分"
            )

        enhance = as_dict(artifacts.get("enhance"))
        scene_changes_path = to_str(enhance.get("scene_changes_path"), "").strip()

        split_cfg = _load_split_config()
        min_seg_dur = to_float(
            split_cfg.get("min_segment_duration_s"), _DEFAULT_MIN_SEGMENT_DURATION_S
        )
        preserve_visual = split_cfg.get("preserve_visual_only") is not False

        scene_segments: list[dict[str, Any]]
        mode = "subtitle_fallback"
        if scene_changes_path:
            try:
                scene_ranges = _load_scene_ranges(scene_changes_path)
                scene_segments = _build_segments_from_scene_ranges(
                    scene_ranges, subtitles, preserve_visual_only=preserve_visual
                )
                mode = "scene_changes"
            except SceneSplitError as exc:
                LOGGER.warning("scene changes 无法使用, 回退字幕边界切分: %s", exc)
                scene_segments = _build_segments_from_subtitles(subtitles)
        else:
            scene_segments = _build_segments_from_subtitles(subtitles)

        if not scene_segments:
            raise SceneSplitError("E_SCENE_SPLIT_EMPTY", "未生成任何有效场景")

        pre_merge_count = len(scene_segments)
        scene_segments = _merge_short_segments(scene_segments, min_seg_dur)
        merged_count = pre_merge_count - len(scene_segments)
        if merged_count > 0:
            LOGGER.info(
                "scene_split: merged %d short segments (min_duration=%.2fs), %d -> %d",
                merged_count,
                min_seg_dur,
                pre_merge_count,
                len(scene_segments),
            )

        for idx, seg in enumerate(scene_segments, start=1):
            seg["scene_id"] = f"S{idx:03d}"

        coverage_ratio = _calc_subtitle_coverage_ratio(subtitles, scene_segments)

        output_path = str((Path(resolved_job_dir) / "scene_split.json").resolve())
        artifact_path = output_path
        Path(output_path).write_text(
            json.dumps(
                {
                    "mode": mode,
                    "scene_count": len(scene_segments),
                    "subtitle_coverage_ratio": round(coverage_ratio, 6),
                    "scene_segments": scene_segments,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        _ = gate.check(
            len(scene_segments) > 0,
            "g6_scene.1_scene_count",
            f"scene_count={len(scene_segments)}",
        )
        _ = gate.check(
            coverage_ratio > 0.0,
            "g6_scene.2_coverage",
            f"subtitle_coverage_ratio={coverage_ratio:.6f}",
        )

        narration_segs = [
            s
            for s in scene_segments
            if to_str(s.get("type"), "narration") != "visual_only"
        ]
        if narration_segs:
            min_dur = min(to_float(s.get("duration_s"), 0.0) for s in narration_segs)
            _ = gate.check(
                min_dur >= min_seg_dur,
                "g6_scene.3_min_duration",
                f"min_narration_segment_duration={min_dur:.3f}s (required>={min_seg_dur:.3f}s)",
            )

        _ = job.update_field("artifacts.scene_segments", scene_segments)
        _ = job.update_field("artifacts.scene_split_path", output_path)
        _ = job.update_field(
            "gates.metrics.g6_scene.scene_split",
            {
                "scene_count": len(scene_segments),
                "subtitle_coverage_ratio": round(coverage_ratio, 6),
                "source": mode,
            },
        )

        _ = job.update_stage("scene_split", "done")
        return output_path

    except Exception as exc:
        error_detail = str(exc)
        error_code = (
            exc.code if isinstance(exc, SceneSplitError) else "E_SCENE_SPLIT_UNKNOWN"
        )
        LOGGER.exception("scene split 失败: %s", error_detail)
        try:
            _ = job.update_stage("scene_split", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 scene_split failed 状态失败")
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory Scene Split Tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = split_scenes(cast(str, args.job_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
