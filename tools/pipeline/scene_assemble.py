from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    FFMPEG_BIN,
    Gate,
    JobManifest,
    as_dict,
    as_list,
    get_peak_memory_mb,
    load_config,
    run_ffmpeg,
    to_float,
    to_str,
)
from tools.core.probe import get_media_info
from tools.ops.concat import crossfade_concat


def _load_assemble_config() -> dict[str, object]:
    try:
        cfg = load_config(str(_Path(__file__).resolve().parents[2] / "config.json"))
        return as_dict(cfg.get("scene_assemble"))
    except Exception:
        return {}


from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class SceneAssembleError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _ensure_scene_mode(job: JobManifest, data: dict[str, object]) -> None:
    production = as_dict(data.get("production"))
    mode = to_str(production.get("mode"), "factory").strip().lower()
    if mode in {"scene", "combined"}:
        return
    LOGGER.warning("scene_assemble 自动切换 production.mode: %s -> scene", mode)
    _ = job.update_field("production.mode", "scene")


def _load_scene_map(data: dict[str, object], job_dir: Path) -> dict[str, Any]:
    manifest_scene_map = as_dict(data.get("scene_map"))
    if as_list(manifest_scene_map.get("scenes")):
        return cast(dict[str, Any], manifest_scene_map)

    artifacts = as_dict(data.get("artifacts"))
    scene_map_path = to_str(artifacts.get("scene_map_path"), "").strip()
    if not scene_map_path:
        raise SceneAssembleError(
            "E_SCENE_ASSEMBLE_SCENE_MAP_MISSING",
            "缺少 scene_map 且 artifacts.scene_map_path 为空",
        )

    path = Path(scene_map_path).expanduser()
    if not path.is_absolute():
        path = job_dir / path
    path = path.resolve()
    if not path.exists() or not path.is_file():
        raise SceneAssembleError(
            "E_SCENE_ASSEMBLE_SCENE_MAP_NOT_FOUND",
            f"scene map 文件不存在: {path}",
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SceneAssembleError(
            "E_SCENE_ASSEMBLE_SCENE_MAP_INVALID",
            f"scene map JSON 无法解析: {exc}",
        ) from exc

    loaded = as_dict(payload)
    if not as_list(loaded.get("scenes")):
        raise SceneAssembleError(
            "E_SCENE_ASSEMBLE_SCENE_MAP_EMPTY",
            "scene map 中无有效 scenes",
        )
    return cast(dict[str, Any], loaded)


def _is_keep(scene: dict[str, Any]) -> bool:
    value = scene.get("keep")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return False


def _merge_short_ranges(
    scenes: list[dict[str, Any]],
    source_duration_s: float,
    min_segment_duration_s: float,
) -> list[dict[str, Any]]:
    validated: list[dict[str, Any]] = []
    for idx, scene in enumerate(scenes, start=1):
        start_s = to_float(scene.get("start_s"), -1.0)
        end_s = to_float(scene.get("end_s"), -1.0)
        if end_s <= start_s:
            LOGGER.warning(
                "跳过非法场景 idx=%d id=%s: start=%.6f end=%.6f",
                idx,
                to_str(scene.get("id"), f"S{idx:03d}"),
                start_s,
                end_s,
            )
            continue
        clamped_start = max(0.0, min(start_s, source_duration_s))
        clamped_end = max(0.0, min(end_s, source_duration_s))
        if clamped_end <= clamped_start:
            LOGGER.warning(
                "跳过越界场景 idx=%d id=%s after clamp",
                idx,
                to_str(scene.get("id"), f"S{idx:03d}"),
            )
            continue
        validated.append(
            {
                "id": to_str(scene.get("id"), f"S{idx:03d}"),
                "start_s": clamped_start,
                "end_s": clamped_end,
            }
        )

    if not validated:
        return validated

    # pass 1: backward merge (short seg → previous)
    backward: list[dict[str, Any]] = []
    for current in validated:
        dur = current["end_s"] - current["start_s"]
        if dur < min_segment_duration_s and backward:
            prev = backward[-1]
            prev["end_s"] = max(prev["end_s"], current["end_s"])
            LOGGER.warning(
                "场景过短, 向前合并 id=%s dur=%.3f -> prev_id=%s",
                current["id"],
                dur,
                prev["id"],
            )
            continue
        backward.append(current)

    # pass 2: forward merge (short seg → next)
    forward: list[dict[str, Any]] = []
    skip_next = False
    for i, current in enumerate(backward):
        if skip_next:
            skip_next = False
            continue
        dur = current["end_s"] - current["start_s"]
        if dur < min_segment_duration_s and i + 1 < len(backward):
            nxt = backward[i + 1]
            nxt["start_s"] = min(current["start_s"], nxt["start_s"])
            LOGGER.warning(
                "场景过短, 向后合并 id=%s dur=%.3f -> next_id=%s",
                current["id"],
                dur,
                nxt["id"],
            )
            continue
        forward.append(current)

    # pass 3: extend isolated short segments to min_duration (expand boundaries)
    result: list[dict[str, Any]] = []
    dropped_count = 0
    for current in forward:
        dur = current["end_s"] - current["start_s"]
        if dur < min_segment_duration_s:
            deficit = min_segment_duration_s - dur
            new_start = max(0.0, current["start_s"] - deficit / 2.0)
            new_end = min(source_duration_s, current["end_s"] + deficit / 2.0)
            new_dur = new_end - new_start
            if new_dur >= min_segment_duration_s:
                current["start_s"] = round(new_start, 6)
                current["end_s"] = round(new_end, 6)
                LOGGER.warning(
                    "孤立短段, 扩展边界 id=%s %.3fs -> %.3fs",
                    current["id"],
                    dur,
                    new_dur,
                )
                result.append(current)
            else:
                LOGGER.warning(
                    "孤立短段无法扩展, 丢弃 id=%s dur=%.3fs",
                    current["id"],
                    dur,
                )
                dropped_count += 1
            continue
        result.append(current)

    if dropped_count > 0:
        LOGGER.warning("共丢弃 %d 个无法修复的超短场景", dropped_count)

    return result


def _cut_segment(
    source_video_path: str,
    output_path: str,
    start_s: float,
    end_s: float,
) -> str:
    duration_s = max(0.0, end_s - start_s)
    if duration_s <= 0:
        raise SceneAssembleError(
            "E_SCENE_ASSEMBLE_SEGMENT_INVALID",
            f"切片时长无效: start={start_s:.6f}, end={end_s:.6f}",
        )

    args = [
        FFMPEG_BIN,
        "-y",
        "-ss",
        f"{start_s:.6f}",
        "-i",
        source_video_path,
        "-t",
        f"{duration_s:.6f}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        output_path,
    ]
    _ = run_ffmpeg(
        args,
        description=(
            f"scene_assemble 切片 start={start_s:.3f}s end={end_s:.3f}s dur={duration_s:.3f}s"
        ),
    )
    return output_path


def assemble_scenes(job_dir: str, fade_duration_s: float = 0.5) -> str:
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    job = JobManifest(str(resolved_job_dir))
    gate = Gate("g6_scene", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None
    substep_timing: dict[str, float] = {}

    try:
        data = job.load()
        _ensure_scene_mode(job, data)

        if fade_duration_s <= 0:
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_FADE_INVALID", "fade_duration_s 必须大于 0"
            )

        _ = job.update_stage("scene_assemble", "running")
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))

        source_video_path = to_str(artifacts.get("source_video_path"), "").strip()
        if not source_video_path:
            source_video_path = to_str(artifacts.get("video_path"), "").strip()
        if not source_video_path:
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_VIDEO_MISSING",
                "缺少 artifacts.source_video_path/artifacts.video_path",
            )
        source_path = Path(source_video_path).expanduser().resolve()
        if not source_path.exists() or not source_path.is_file():
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_VIDEO_NOT_FOUND", f"源视频不存在: {source_path}"
            )

        source_info = get_media_info(str(source_path))
        source_duration_s = to_float(source_info.get("duration_s"), 0.0)
        if source_duration_s <= 0:
            source_duration_s = to_float(source_info.get("video_duration_s"), 0.0)
        if source_duration_s <= 0:
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_VIDEO_DURATION_INVALID", "无法获取源视频时长"
            )

        scene_map = _load_scene_map(data, resolved_job_dir)
        scene_items_raw = as_list(scene_map.get("scenes"))
        kept_scenes_raw = [as_dict(item) for item in scene_items_raw if as_dict(item)]
        kept_scenes = [scene for scene in kept_scenes_raw if _is_keep(scene)]

        kept_count = len(kept_scenes)
        passed_keep_count = gate.check(
            kept_count > 0,
            "g6_scene.3_keep_count",
            f"kept_count={kept_count}",
        )
        if not passed_keep_count:
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_KEEP_EMPTY", "scene_map 中没有 keep=true 的场景"
            )

        # --- linked config: read min_segment_duration_s from config ---
        assemble_cfg = _load_assemble_config()
        cfg_fade = to_float(assemble_cfg.get("fade_duration_s"), fade_duration_s)
        if cfg_fade > 0:
            fade_duration_s = cfg_fade
        cfg_min_seg = assemble_cfg.get("min_segment_duration_s")
        if cfg_min_seg is not None:
            min_segment_duration_s = max(0.5, to_float(cfg_min_seg, 1.0))
        else:
            # linked: auto-compute from fade_duration_s + 0.5
            min_segment_duration_s = fade_duration_s + 0.5
        LOGGER.info(
            "scene_assemble config: fade=%.3fs, min_segment=%.3fs (from_config=%s)",
            fade_duration_s,
            min_segment_duration_s,
            cfg_min_seg is not None,
        )

        segment_dir = resolved_job_dir / "scene_segments"
        if segment_dir.exists() and segment_dir.is_dir():
            for stale_file in segment_dir.glob("assembled_segment_*.mp4"):
                stale_file.unlink(missing_ok=True)
        segment_dir.mkdir(parents=True, exist_ok=True)

        step_cut_start = time.monotonic()
        segment_paths: list[str] = []
        segment_durations: list[float] = []
        prepared_ranges = _merge_short_ranges(
            kept_scenes,
            source_duration_s=source_duration_s,
            min_segment_duration_s=min_segment_duration_s,
        )
        substep_timing["prepare_ranges_s"] = round(
            time.monotonic() - step_cut_start,
            3,
        )

        step_cut_start = time.monotonic()
        kept_duration_s = 0.0
        for idx, scene in enumerate(prepared_ranges, start=1):
            clamped_start_s = to_float(scene.get("start_s"), 0.0)
            clamped_end_s = to_float(scene.get("end_s"), clamped_start_s)
            segment_duration_s = clamped_end_s - clamped_start_s
            if segment_duration_s < min_segment_duration_s:
                LOGGER.warning(
                    "跳过超短场景 idx=%d id=%s dur=%.3fs (min=%.3fs)",
                    idx,
                    to_str(scene.get("id"), f"S{idx:03d}"),
                    segment_duration_s,
                    min_segment_duration_s,
                )
                continue

            segment_path = str(
                (segment_dir / f"assembled_segment_{idx:03d}.mp4").resolve()
            )
            _ = _cut_segment(
                source_video_path=str(source_path),
                output_path=segment_path,
                start_s=clamped_start_s,
                end_s=clamped_end_s,
            )
            segment_paths.append(segment_path)
            final_duration = max(0.0, clamped_end_s - clamped_start_s)
            segment_durations.append(final_duration)
            kept_duration_s += final_duration
        substep_timing["cut_segments_s"] = round(time.monotonic() - step_cut_start, 3)

        if not segment_paths:
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_NO_VALID_SEGMENTS", "没有可用的保留场景片段"
            )

        output_path = str((resolved_job_dir / "scene_assembled.mp4").resolve())
        artifact_path = output_path

        step_concat_start = time.monotonic()
        if len(segment_paths) == 1:
            single = Path(segment_paths[0]).resolve()
            out = Path(output_path).resolve()
            if single != out:
                shutil.copyfile(single, out)
        else:
            shortest_seg = min(segment_durations)
            effective_fade = fade_duration_s
            if shortest_seg <= fade_duration_s:
                effective_fade = max(0.05, shortest_seg * 0.4)
                LOGGER.warning(
                    "fade_duration 自动降低: %.3fs -> %.3fs (最短片段=%.3fs)",
                    fade_duration_s,
                    effective_fade,
                    shortest_seg,
                )
            _ = crossfade_concat(
                video_paths=segment_paths,
                output_path=output_path,
                fade_duration_s=effective_fade,
            )
        substep_timing["concat_s"] = round(time.monotonic() - step_concat_start, 3)

        step_probe_start = time.monotonic()
        assembled_info = get_media_info(output_path)
        assembled_duration_s = to_float(assembled_info.get("duration_s"), 0.0)
        if assembled_duration_s <= 0:
            assembled_duration_s = to_float(assembled_info.get("video_duration_s"), 0.0)
        substep_timing["final_probe_s"] = round(time.monotonic() - step_probe_start, 3)

        passed_output_exists = gate.check(
            Path(output_path).exists() and Path(output_path).is_file(),
            "g6_scene.4_output_exists",
            f"output_path={output_path}",
        )
        passed_output_duration = gate.check(
            assembled_duration_s > 0.0,
            "g6_scene.5_output_duration",
            f"assembled_duration_s={assembled_duration_s:.3f}",
        )
        if not passed_output_exists or not passed_output_duration:
            raise SceneAssembleError(
                "E_SCENE_ASSEMBLE_GATE_FAILED",
                (
                    "g6_scene gate failed: "
                    f"output_exists={passed_output_exists}, duration={assembled_duration_s:.3f}"
                ),
            )

        skipped_count = len(prepared_ranges) - len(segment_paths)
        LOGGER.info(
            "scene_assemble summary: segments=%d skipped=%d duration=%.1fs output=%s",
            len(segment_paths),
            skipped_count,
            assembled_duration_s,
            output_path,
        )

        metrics_payload = {
            "kept_count": kept_count,
            "assembled_duration_s": round(assembled_duration_s, 3),
            "fade_duration_s": round(fade_duration_s, 3),
            "kept_duration_s": round(kept_duration_s, 3),
            "segment_count": len(segment_paths),
            "timing": substep_timing,
        }
        _ = job.update_field("artifacts.scene_assembled_path", output_path)
        _ = job.update_field("artifacts.video_path", output_path)
        _ = job.update_field("gates.metrics.g6_scene.scene_assemble", metrics_payload)

        _ = job.update_stage("scene_assemble", "done")
        return output_path

    except Exception as exc:
        error_detail = str(exc)
        error_code = (
            exc.code
            if isinstance(exc, SceneAssembleError)
            else "E_SCENE_ASSEMBLE_UNKNOWN"
        )
        LOGGER.exception("scene assemble 失败: %s", error_detail)
        try:
            _ = job.update_stage("scene_assemble", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 scene_assemble failed 状态失败")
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
                "gates.metrics.g6_scene.scene_assemble_runtime", runtime_metrics
            )
        except Exception:
            LOGGER.exception("写入 g6_scene scene_assemble_runtime metrics 失败")


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory Scene Assemble Tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument(
        "--fade-duration-s",
        type=float,
        default=0.5,
        help="crossfade 时长(秒)",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = assemble_scenes(
        job_dir=cast(str, args.job_dir),
        fade_duration_s=cast(float, args.fade_duration_s),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
