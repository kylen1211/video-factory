from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    Gate,
    JobManifest,
    as_dict,
    get_peak_memory_mb,
    load_config,
    prepare_output_path,
    to_float,
    to_str,
    validate_input_file,
)
from tools.core.probe import get_media_info

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

# -- config-driven defaults --------------------------------------------------
_DEFAULT_THRESHOLD = 27.0
_DEFAULT_MIN_SCENE_LEN_S = 1.5


def _load_scene_detect_config() -> dict[str, object]:
    """Load scene_detect section from config.json, return empty dict on failure."""
    try:
        cfg = load_config(str(_Path(__file__).resolve().parents[2] / "config.json"))
        return as_dict(cfg.get("scene_detect"))
    except Exception:
        LOGGER.debug("scene_detect config not found, using defaults")
        return {}


def _resolve_threshold(
    cli_threshold: float | None,
    duration_s: float,
    scene_cfg: dict[str, object],
) -> float:
    """Determine threshold: CLI override > config override > auto-adaptive > default.

    - Jimi
    """
    # 1. CLI explicit override (non-default)
    if cli_threshold is not None:
        return cli_threshold

    # 2. config.json explicit override
    cfg_threshold = scene_cfg.get("threshold")
    if cfg_threshold is not None:
        val = to_float(cfg_threshold, -1.0)
        if val > 0:
            return val

    # 3. auto-adaptive based on duration
    auto_enabled = scene_cfg.get("threshold_auto")
    if auto_enabled is not False:
        rules = as_dict(scene_cfg.get("threshold_rules"))
        short_max = to_float(rules.get("short_max_min"), 5.0)
        short_th = to_float(rules.get("short_threshold"), 30.0)
        medium_max = to_float(rules.get("medium_max_min"), 20.0)
        medium_th = to_float(rules.get("medium_threshold"), 27.0)
        long_th = to_float(rules.get("long_threshold"), 24.0)

        duration_min = duration_s / 60.0
        if duration_min <= short_max:
            return short_th
        if duration_min <= medium_max:
            return medium_th
        return long_th

    return _DEFAULT_THRESHOLD


class SceneDetectError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _timecode_to_seconds(value: str) -> float:
    text = value.strip()
    if not text:
        return 0.0
    parts = text.split(":")
    if len(parts) != 3:
        return 0.0
    try:
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return 0.0
    return max(0.0, hours * 3600.0 + minutes * 60.0 + seconds)


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        result: dict[str, object] = {}
        for key, item in raw.items():
            if isinstance(key, str):
                result[key] = item
        return result
    return {}


def _run_scenedetect(
    input_path: str,
    job_dir: str,
    threshold: float,
    min_scene_len_s: float = 0.0,
) -> Path:
    output_csv = Path(job_dir) / "scenes.csv"
    detect_args = ["-t", str(threshold)]
    if min_scene_len_s > 0:
        detect_args.extend(["--min-scene-len", f"{min_scene_len_s:.3f}s"])
    args = [
        "-i",
        input_path,
        "detect-content",
        *detect_args,
        "list-scenes",
        "-o",
        job_dir,
        "-f",
        "scenes.csv",
    ]

    commands: list[list[str]] = [
        ["scenedetect", *args],
        [_sys.executable, "-m", "scenedetect", *args],
    ]

    stderr_log = ""
    for command in commands:
        try:
            completed = subprocess.run(command, capture_output=True, text=True)
        except FileNotFoundError:
            LOGGER.warning("未找到可执行命令: %s", command[0])
            continue

        if completed.returncode == 0:
            if not output_csv.exists():
                raise SceneDetectError(
                    "E_SCENE_CSV_MISSING", "SceneDetect 执行成功但未生成 CSV"
                )
            return output_csv

        stderr_log = completed.stderr.strip() or completed.stdout.strip()
        LOGGER.warning(
            "SceneDetect 执行失败 cmd=%s detail=%s", " ".join(command), stderr_log
        )

    if stderr_log:
        raise SceneDetectError(
            "E_SCENE_CLI_FAILED", "SceneDetect 失败: {}".format(stderr_log)
        )
    raise SceneDetectError("E_SCENE_CLI_MISSING", "未找到 scenedetect 命令或模块")


def _parse_scene_csv(csv_path: Path) -> list[dict[str, float | int]]:
    scenes: list[dict[str, float | int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        lines = [line for line in file_obj if not line.lstrip().startswith("#")]

    if not lines:
        raise SceneDetectError("E_SCENE_CSV_INVALID", "Scene CSV 为空")

    header_index = -1
    for idx, line in enumerate(lines):
        lower = line.strip().lower()
        if "start time (seconds)" in lower and "end time (seconds)" in lower:
            header_index = idx
            break

    if header_index < 0:
        raise SceneDetectError(
            "E_SCENE_CSV_INVALID",
            "Scene CSV 缺少可识别表头(可能包含 timecode summary, 但未找到时间列)",
        )

    reader = csv.DictReader(lines[header_index:])
    if reader.fieldnames is None:
        raise SceneDetectError("E_SCENE_CSV_INVALID", "Scene CSV 缺少表头")

    scene_idx = 1
    for row in reader:
        start_s = to_float(row.get("Start Time (seconds)"), -1.0)
        end_s = to_float(row.get("End Time (seconds)"), -1.0)

        if start_s < 0.0:
            start_s = _timecode_to_seconds(to_str(row.get("Start Timecode"), ""))
        if end_s < 0.0:
            end_s = _timecode_to_seconds(to_str(row.get("End Timecode"), ""))
        if end_s < start_s:
            end_s = start_s

        duration_s = max(0.0, end_s - start_s)
        scenes.append(
            {
                "scene_id": scene_idx,
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "duration_s": round(duration_s, 3),
            }
        )
        scene_idx += 1

    return scenes


def _check_torchcodec() -> bool:
    """Pre-flight check for torchcodec availability. Non-blocking."""
    try:
        _ = importlib.import_module("torchcodec")

        return True
    except (ImportError, OSError, RuntimeError) as exc:
        # Known issue: macOS arm64 dylib loading fails for torchcodec.
        # WhisperX fallback handles this gracefully - not a blocking error.
        import platform

        LOGGER.warning(
            "torchcodec unavailable (%s %s): %s. WhisperX fallback will be used (non-blocking).",
            platform.system(),
            platform.machine(),
            exc,
        )
        return False


def detect_scenes(
    job_dir: str,
    threshold: float | None = None,
    min_scene_len_s: float | None = None,
) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("scene_detect", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        _ = job.update_stage("scene_detect", "running")
        data = job.load()
        artifacts = _as_dict(data.get("artifacts"))
        video_path_raw = to_str(artifacts.get("video_path"), "").strip()
        if not video_path_raw:
            raise SceneDetectError("E_SCENE_INPUT_MISSING", "缺少 artifacts.video_path")
        video_path = str(validate_input_file(video_path_raw))

        scene_cfg = _load_scene_detect_config()

        media_info = get_media_info(video_path)
        duration_s = to_float(media_info.get("duration_s"), 0.0)

        resolved_threshold = _resolve_threshold(threshold, duration_s, scene_cfg)
        resolved_min_scene_len = (
            min_scene_len_s
            if min_scene_len_s is not None
            else to_float(scene_cfg.get("min_scene_len_s"), _DEFAULT_MIN_SCENE_LEN_S)
        )

        LOGGER.info(
            "scene_detect: threshold=%.1f (duration=%.0fs), min_scene_len=%.2fs",
            resolved_threshold,
            duration_s,
            resolved_min_scene_len,
        )

        torchcodec_ok = _check_torchcodec()
        LOGGER.info("torchcodec available: %s", torchcodec_ok)

        csv_path = _run_scenedetect(
            video_path, resolved_job_dir, resolved_threshold, resolved_min_scene_len
        )
        scenes = _parse_scene_csv(csv_path)

        output_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "scene_changes.json"))
        )
        artifact_path = output_path
        _ = Path(output_path).write_text(
            json.dumps(scenes, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        _ = job.update_field("artifacts.enhance.scene_changes_path", output_path)
        _ = job.update_field("gates.metrics.scene_detect_scene_count", len(scenes))

        LOGGER.info(
            "scene_detect summary: scenes=%d, threshold=%.1f, duration=%.0fs, min_scene_len=%.2fs, torchcodec=%s",
            len(scenes),
            resolved_threshold,
            duration_s,
            resolved_min_scene_len,
            torchcodec_ok,
        )

        _ = job.update_stage("scene_detect", "done")
        return output_path

    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("scene detect 失败: %s", error_detail)
        try:
            _ = job.update_stage("scene_detect", "failed")
        except Exception:
            LOGGER.exception("写入 scene_detect failed 状态失败")
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory scene detection tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument(
        "--threshold", type=float, default=None, help="内容检测阈值 (None=auto)"
    )
    _ = parser.add_argument(
        "--min-scene-len",
        type=float,
        default=None,
        help="最短场景时长(秒), None=从 config 读取",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(
        log_level=cast(str, args.log_level), job_dir=getattr(args, "job_dir", None)
    )

    _ = detect_scenes(
        job_dir=cast(str, args.job_dir),
        threshold=cast(float | None, args.threshold),
        min_scene_len_s=cast(float | None, args.min_scene_len),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
