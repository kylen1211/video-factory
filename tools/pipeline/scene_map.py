from __future__ import annotations

import argparse
import json
import logging
import math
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
)
from tools.scoring import ScoreResult, load_scores_file, score_by_keywords

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class SceneMapError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _ensure_scene_mode(job: JobManifest, data: dict[str, object]) -> None:
    production = as_dict(data.get("production"))
    mode = to_str(production.get("mode"), "factory").strip().lower()
    if mode in {"scene", "combined"}:
        return
    LOGGER.warning("scene_map 自动切换 production.mode: %s -> scene", mode)
    _ = job.update_field("production.mode", "scene")


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _normalize_scene_segments(raw_segments: list[object]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(raw_segments, start=1):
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

        text = to_str(payload.get("text"), "").strip()
        if not text:
            text = to_str(payload.get("transcript"), "").strip()
        if not text:
            text = to_str(payload.get("subtitle_text"), "").strip()

        scene_id = to_str(payload.get("scene_id"), "").strip()
        if not scene_id:
            scene_id = to_str(payload.get("id"), "").strip() or f"S{index:03d}"

        normalized.append(
            {
                "scene_id": scene_id,
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "duration_s": round(end_s - start_s, 3),
                "text": text,
            }
        )

    normalized.sort(
        key=lambda x: (to_float(x.get("start_s"), 0.0), to_float(x.get("end_s"), 0.0))
    )

    for idx, segment in enumerate(normalized, start=1):
        if not to_str(segment.get("scene_id"), "").strip():
            segment["scene_id"] = f"S{idx:03d}"
    return normalized


def _load_segments_from_scene_split(path_value: str) -> list[dict[str, Any]]:
    split_path = Path(path_value).expanduser().resolve()
    if not split_path.exists() or not split_path.is_file():
        raise SceneMapError(
            "E_SCENE_MAP_SPLIT_NOT_FOUND", f"scene split 文件不存在: {split_path}"
        )

    try:
        payload = json.loads(split_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SceneMapError(
            "E_SCENE_MAP_SPLIT_INVALID", f"scene split JSON 无法解析: {exc}"
        ) from exc

    if isinstance(payload, dict):
        raw = as_list(payload.get("scene_segments"))
    else:
        raw = as_list(payload)

    segments = _normalize_scene_segments(raw)
    if not segments:
        raise SceneMapError(
            "E_SCENE_MAP_SPLIT_EMPTY", "scene split 文件中无有效 scene_segments"
        )
    return segments


def _normalize_mode(mode: str) -> str:
    normalized = mode.strip().lower()
    if normalized in {"manual", "auto", "hybrid", "llm"}:
        return normalized
    return "auto"


def _load_scene_map_config() -> dict[str, object]:
    """Load scene_map config section from config.json."""
    try:
        cfg = load_config()
        return as_dict(cfg.get("scene_map"))
    except Exception:
        LOGGER.warning("Failed to load scene_map config, using defaults")
        return {}


def _resolve_auto_config(
    job_scene_map: dict[str, object],
    global_config: dict[str, object],
    source_duration_s: float,
    target_duration_s: float | None,
) -> dict[str, float]:
    job_auto_config = as_dict(job_scene_map.get("auto_config"))
    global_auto_config = as_dict(global_config.get("auto_config"))

    keep_ratio_raw = to_float(
        job_auto_config.get(
            "keep_ratio",
            to_float(
                job_scene_map.get(
                    "keep_ratio",
                    to_float(
                        global_auto_config.get(
                            "keep_ratio",
                            to_float(global_config.get("keep_ratio"), 0.35),
                        ),
                        0.35,
                    ),
                ),
                0.35,
            ),
        ),
        0.35,
    )
    keep_ratio = _clamp(keep_ratio_raw, 0.05, 1.0)

    min_importance_raw = to_float(
        job_auto_config.get(
            "min_importance",
            to_float(
                job_scene_map.get(
                    "min_importance",
                    to_float(
                        global_auto_config.get(
                            "min_importance",
                            to_float(global_config.get("min_importance"), 3.0),
                        ),
                        3.0,
                    ),
                ),
                3.0,
            ),
        ),
        3.0,
    )
    if min_importance_raw <= 1.0:
        min_importance_raw *= 5.0
    min_importance = _clamp(min_importance_raw, 1.0, 5.0)

    resolved_target = target_duration_s
    if resolved_target is None or resolved_target <= 0:
        resolved_target = to_float(
            job_auto_config.get(
                "target_duration_s",
                to_float(
                    job_scene_map.get(
                        "target_duration_s",
                        to_float(
                            global_auto_config.get(
                                "target_duration_s",
                                to_float(global_config.get("target_duration_s"), 0.0),
                            ),
                            0.0,
                        ),
                    ),
                    0.0,
                ),
            ),
            0.0,
        )
    if resolved_target <= 0:
        resolved_target = keep_ratio * max(source_duration_s, 0.0)
    max_target = max(source_duration_s, 0.001)
    resolved_target = _clamp(resolved_target, 0.001, max_target)

    return {
        "target_duration_s": round(resolved_target, 3),
        "min_importance": round(min_importance, 3),
        "keep_ratio": round(keep_ratio, 3),
    }


def _select_keep_indices_auto(
    scene_entries: list[dict[str, Any]],
    target_duration_s: float,
    min_importance: float,
) -> set[int]:
    ranked = sorted(
        enumerate(scene_entries),
        key=lambda item: (
            -to_float(item[1].get("importance"), 1.0),
            -to_float(as_dict(item[1].get("scores")).get("narrative_tension"), 1.0),
            -to_float(item[1].get("end_s"), 0.0)
            + to_float(item[1].get("start_s"), 0.0),
            to_float(item[1].get("start_s"), 0.0),
        ),
    )

    selected: set[int] = set()
    accumulated = 0.0
    target = max(0.0, target_duration_s)

    for idx, scene in ranked:
        importance = to_float(scene.get("importance"), 1.0)
        if selected and importance < min_importance:
            continue

        duration = max(
            0.0,
            to_float(scene.get("end_s"), 0.0) - to_float(scene.get("start_s"), 0.0),
        )
        selected.add(idx)
        accumulated += duration

        if accumulated >= target and len(selected) > 0:
            break

    if not selected and ranked:
        selected.add(ranked[0][0])

    return selected


def _apply_keep_policy(
    scene_entries: list[dict[str, Any]],
    mode: str,
    auto_config: dict[str, float],
) -> set[int]:
    if mode == "manual":
        return set(range(len(scene_entries)))

    selected = _select_keep_indices_auto(
        scene_entries,
        target_duration_s=to_float(auto_config.get("target_duration_s"), 0.0),
        min_importance=to_float(auto_config.get("min_importance"), 3.0),
    )

    if mode == "hybrid" and scene_entries:
        selected.add(0)
        selected.add(len(scene_entries) - 1)

        minimum_count = max(1, int(math.ceil(len(scene_entries) * 0.3)))
        if len(selected) < minimum_count:
            ranked = sorted(
                enumerate(scene_entries),
                key=lambda item: (
                    -to_float(item[1].get("importance"), 1.0),
                    to_float(item[1].get("start_s"), 0.0),
                ),
            )
            for idx, _scene in ranked:
                selected.add(idx)
                if len(selected) >= minimum_count:
                    break

    return selected


def _merge_scores_to_scenes(
    segments: list[dict[str, Any]],
    score_results: list[ScoreResult],
) -> list[dict[str, Any]]:
    score_map = {s.id: s for s in score_results}
    scenes: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        scene_id = str(
            seg.get("scene_id") or seg.get("id") or f"S{idx + 1:03d}"
        ).strip()
        start_s = round(to_float(seg.get("start_s"), 0.0), 3)
        end_s = round(to_float(seg.get("end_s"), 0.0), 3)
        transcript = str(seg.get("text") or "").strip()

        sr = score_map.get(scene_id)
        if sr is not None:
            scores = dict(sr.scores)
            importance = sr.importance
            summary = sr.summary or transcript[:120]
            mood = sr.mood
        else:
            scores = {
                "narrative_tension": 1,
                "info_density": 1,
                "visual_impact": 1,
                "independence": 1,
            }
            importance = 1
            summary = transcript[:120]
            mood = "neutral"

        scenes.append(
            {
                "id": scene_id,
                "summary": summary,
                "mood": mood,
                "scores": scores,
                "importance": importance,
                "start_s": start_s,
                "end_s": end_s,
                "transcript": transcript,
                "keep": False,
                "user_note": "",
            }
        )
    return scenes


def map_scenes(
    job_dir: str,
    mode: str | None = None,
    target_duration_s: float | None = None,
    scores_file: str | None = None,
) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g6_scene", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        _ensure_scene_mode(job, data)

        _ = job.update_stage("scene_map", "running")
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))
        metadata = as_dict(as_dict(artifacts.get("metadata")))

        raw_segments = as_list(artifacts.get("scene_segments"))
        if raw_segments:
            scene_segments = _normalize_scene_segments(raw_segments)
        else:
            scene_split_path = to_str(artifacts.get("scene_split_path"), "").strip()
            if not scene_split_path:
                raise SceneMapError(
                    "E_SCENE_MAP_SEGMENTS_MISSING",
                    "缺少 artifacts.scene_segments 且 artifacts.scene_split_path 为空",
                )
            scene_segments = _load_segments_from_scene_split(scene_split_path)

        if not scene_segments:
            raise SceneMapError("E_SCENE_MAP_EMPTY", "未找到有效场景片段")

        source_duration_s = to_float(metadata.get("duration_s"), 0.0)
        if source_duration_s <= 0:
            source_duration_s = max(
                to_float(scene.get("end_s"), 0.0) for scene in scene_segments
            )

        global_scene_map_cfg = cast(dict[str, object], _load_scene_map_config())
        scene_map_cfg = as_dict(data.get("scene_map"))
        default_mode = _normalize_mode(
            to_str(global_scene_map_cfg.get("default_mode"), "auto")
        )
        fallback_mode_raw = (
            to_str(global_scene_map_cfg.get("fallback_mode"), "keywords")
            .strip()
            .lower()
        )
        if fallback_mode_raw in {"manual", "auto", "hybrid", "llm", "keywords"}:
            fallback_mode = fallback_mode_raw
        else:
            fallback_mode = "keywords"

        resolved_mode = _normalize_mode(to_str(mode, "")) if mode else ""
        if not resolved_mode:
            requested_mode = to_str(scene_map_cfg.get("mode"), "").strip()
            resolved_mode = (
                _normalize_mode(requested_mode) if requested_mode else default_mode
            )

        resolved_auto_config = _resolve_auto_config(
            job_scene_map=scene_map_cfg,
            global_config=global_scene_map_cfg,
            source_duration_s=source_duration_s,
            target_duration_s=target_duration_s,
        )

        llm_model = to_str(scene_map_cfg.get("llm_model"), "").strip()
        if not llm_model:
            llm_model = to_str(global_scene_map_cfg.get("llm_model"), "").strip()

        score_results: list[ScoreResult] | None = None
        scoring_source = "keywords"
        is_llm_fallback = False

        if resolved_mode == "llm" and scores_file:
            score_results = load_scores_file(scores_file)
            if score_results:
                scoring_source = "llm"
                LOGGER.info(
                    "using LLM scores from %s (%d entries)",
                    scores_file,
                    len(score_results),
                )
            else:
                is_llm_fallback = True
                LOGGER.warning(
                    "LLM scores file invalid/empty, fallback to keywords: %s",
                    scores_file,
                )
        elif resolved_mode == "llm":
            is_llm_fallback = True
            LOGGER.warning(
                "mode=llm but --scores-file missing, fallback by config mode=%s",
                fallback_mode,
            )

        if score_results is None:
            score_results = score_by_keywords(scene_segments)
            scoring_source = "keyword_fallback" if is_llm_fallback else "keywords"
            if is_llm_fallback:
                if fallback_mode == "keywords":
                    resolved_mode = "auto"
                else:
                    resolved_mode = _normalize_mode(fallback_mode)
            LOGGER.info(
                "using keyword scoring (%d entries, source=%s)",
                len(score_results),
                scoring_source,
            )

        scenes = _merge_scores_to_scenes(scene_segments, score_results)

        keep_indices = _apply_keep_policy(scenes, resolved_mode, resolved_auto_config)
        for idx, scene in enumerate(scenes):
            scene["keep"] = idx in keep_indices

        kept_count = sum(1 for scene in scenes if bool(scene.get("keep")))
        kept_duration_s = round(
            sum(
                max(
                    0.0,
                    to_float(scene.get("end_s"), 0.0)
                    - to_float(scene.get("start_s"), 0.0),
                )
                for scene in scenes
                if bool(scene.get("keep"))
            ),
            3,
        )

        LOGGER.info(
            "scene_map summary: total=%d kept=%d ratio=%.1f%% target_duration=%.1fs scoring_source=%s mode=%s",
            len(scenes),
            kept_count,
            (kept_count / max(len(scenes), 1)) * 100.0,
            to_float(resolved_auto_config.get("target_duration_s"), 0.0),
            scoring_source,
            resolved_mode,
        )

        scene_map = {
            "video_id": to_str(data.get("job_id"), ""),
            "source_duration_s": round(source_duration_s, 3),
            "mode": resolved_mode,
            "scoring_source": scoring_source,
            "llm_model": llm_model or None,
            "auto_config": resolved_auto_config,
            "scenes": scenes,
        }

        output_path = str((Path(resolved_job_dir) / "scene_map.json").resolve())
        artifact_path = output_path
        Path(output_path).write_text(
            json.dumps(scene_map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        scene_count = len(scenes)
        passed_scene_count = gate.check(
            scene_count > 0,
            "g6_scene.1_scene_count",
            f"scene_count={scene_count}",
        )
        passed_keep_count = gate.check(
            kept_count > 0,
            "g6_scene.2_kept_count",
            f"kept_count={kept_count}",
        )
        if not passed_scene_count or not passed_keep_count:
            raise SceneMapError(
                "E_SCENE_MAP_GATE_FAILED",
                f"G6 scene_map gate failed: scene_count={scene_count}, kept_count={kept_count}",
            )

        metrics_payload = {
            "scene_count": scene_count,
            "kept_count": kept_count,
            "kept_duration_s": kept_duration_s,
            "mode": resolved_mode,
            "scoring_source": scoring_source,
        }
        _ = job.update_field("artifacts.scene_map_path", output_path)
        _ = job.update_field("scene_map", scene_map)
        _ = job.update_field("gates.metrics.g6_scene.scene_map", metrics_payload)

        _ = job.update_stage("scene_map", "done")
        return output_path

    except Exception as exc:
        error_detail = str(exc)
        error_code = (
            exc.code if isinstance(exc, SceneMapError) else "E_SCENE_MAP_UNKNOWN"
        )
        LOGGER.exception("scene map 失败: %s", error_detail)
        try:
            _ = job.update_stage("scene_map", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 scene_map failed 状态失败")
        raise
    finally:
        runtime_metrics: dict[str, Any] = {
            "duration_s": round(time.monotonic() - start_ts, 3),
            "peak_memory_mb": get_peak_memory_mb(),
        }
        if error_detail:
            runtime_metrics["error_detail"] = error_detail
        if artifact_path:
            runtime_metrics["artifact_path"] = artifact_path
        try:
            _ = job.update_field(
                "gates.metrics.g6_scene.scene_map_runtime", runtime_metrics
            )
        except Exception:
            LOGGER.exception("写入 g6_scene scene_map_runtime metrics 失败")


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory Scene Map Tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument(
        "--mode",
        choices=["manual", "auto", "hybrid", "llm"],
        default=None,
        help="SceneMap 模式 (llm 需配合 --scores-file)",
    )
    _ = parser.add_argument(
        "--scores-file",
        type=str,
        default=None,
        help="LLM 评分结果 JSON 文件路径 (配合 --mode llm 使用)",
    )
    _ = parser.add_argument(
        "--target-duration-s",
        type=float,
        default=None,
        help="目标保留时长(秒), 仅 auto/hybrid 参考",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = map_scenes(
        job_dir=cast(str, args.job_dir),
        mode=cast(str | None, args.mode),
        target_duration_s=cast(float | None, args.target_duration_s),
        scores_file=cast(str | None, args.scores_file),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
