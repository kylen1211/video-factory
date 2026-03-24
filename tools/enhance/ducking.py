from __future__ import annotations

import argparse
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
    Gate,
    JobManifest,
    as_dict,
    get_peak_memory_mb,
    prepare_output_path,
    run_ffmpeg,
    to_float,
    to_str,
    validate_input_file,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class DuckingError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _db_to_linear(db_value: float) -> float:
    return math.pow(10.0, db_value / 20.0)


def _pick_tracks(artifacts: dict[str, object]) -> tuple[str, str]:
    voice_raw = to_str(artifacts.get("tts_audio_path"), "").strip()
    if not voice_raw:
        raise DuckingError("E_DUCKING_VOICE_MISSING", "缺少 artifacts.tts_audio_path")

    enhance = as_dict(artifacts.get("enhance"))
    bgm_raw = to_str(enhance.get("bgm_track"), "").strip()
    if not bgm_raw:
        bgm_raw = to_str(artifacts.get("audio_path"), "").strip()
    if not bgm_raw:
        raise DuckingError(
            "E_DUCKING_BGM_MISSING",
            "缺少 artifacts.enhance.bgm_track 或 artifacts.audio_path",
        )

    try:
        voice_path = str(validate_input_file(voice_raw))
    except FileNotFoundError as exc:
        raise DuckingError("E_DUCKING_VOICE_NOT_FOUND", str(exc)) from exc

    try:
        bgm_path = str(validate_input_file(bgm_raw))
    except FileNotFoundError as exc:
        raise DuckingError("E_DUCKING_BGM_NOT_FOUND", str(exc)) from exc

    return voice_path, bgm_path


def _resolve_ducking_config(
    data: dict[str, object],
) -> tuple[float, float, float, float]:
    enhancement = as_dict(data.get("enhancement"))
    cfg = as_dict(enhancement.get("audio_ducking"))
    threshold_db = to_float(cfg.get("threshold_db"), -30.0)
    attenuation_db = to_float(cfg.get("attenuation_db"), 12.0)
    attack_ms = to_float(cfg.get("attack_ms"), 50.0)
    release_ms = to_float(cfg.get("release_ms"), 300.0)
    return threshold_db, attenuation_db, attack_ms, release_ms


def apply_ducking(job_dir: str) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g5a_enhance_ducking", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))
        voice_path, bgm_path = _pick_tracks(artifacts)

        threshold_db, attenuation_db, attack_ms, release_ms = _resolve_ducking_config(
            data
        )
        threshold_linear = max(0.000001, min(1.0, _db_to_linear(threshold_db)))
        attenuation_linear = max(0.0, _db_to_linear(-abs(attenuation_db)))

        output_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "enhanced_ducked.wav"))
        )
        artifact_path = output_path

        LOGGER.info(
            "开始 BGM ducking threshold_db=%s attenuation_db=%s attack_ms=%s release_ms=%s",
            threshold_db,
            attenuation_db,
            attack_ms,
            release_ms,
        )

        filter_expr = (
            "[1:a][0:a]sidechaincompress=threshold={}:ratio=8:attack={}:release={}:makeup=1"
            "[ducked];"
            "[ducked]volume={}[out]"
        ).format(
            threshold_linear,
            attack_ms,
            release_ms,
            attenuation_linear,
        )
        args = [
            FFMPEG_BIN,
            "-hide_banner",
            "-y",
            "-i",
            voice_path,
            "-i",
            bgm_path,
            "-filter_complex",
            filter_expr,
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            output_path,
        ]
        _ = run_ffmpeg(args, description="enhance sidechain ducking")
        _ = validate_input_file(output_path)

        _ = job.update_field("artifacts.enhance.ducked_audio", output_path)
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.ducking.threshold_db", threshold_db
        )
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.ducking.attenuation_db", attenuation_db
        )
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.ducking.attack_ms", attack_ms
        )
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.ducking.release_ms", release_ms
        )
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.ducking.threshold_linear", threshold_linear
        )

        return output_path

    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("ducking 失败: %s", error_detail)
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory BGM ducking tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = apply_ducking(cast(str, args.job_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
