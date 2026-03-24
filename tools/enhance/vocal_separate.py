from __future__ import annotations

import argparse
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
    Gate,
    JobManifest,
    as_dict,
    get_peak_memory_mb,
    prepare_output_path,
    run_ffmpeg,
    to_str,
    validate_input_file,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class VocalSeparateError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _pick_input_audio(artifacts: dict[str, object]) -> str:
    enhance = as_dict(artifacts.get("enhance"))
    candidates = [
        to_str(enhance.get("ducked_audio"), "").strip(),
        to_str(artifacts.get("tts_audio_path"), "").strip(),
        to_str(artifacts.get("audio_path"), "").strip(),
    ]

    selected = next((candidate for candidate in candidates if candidate), "")
    if not selected:
        raise VocalSeparateError(
            "E_VOCAL_INPUT_MISSING",
            "缺少 artifacts.enhance.ducked_audio / artifacts.tts_audio_path / artifacts.audio_path",
        )

    try:
        return str(validate_input_file(selected))
    except FileNotFoundError as exc:
        raise VocalSeparateError("E_VOCAL_INPUT_NOT_FOUND", str(exc)) from exc


def _render_vocal_track(source_audio: str, vocal_output: str) -> None:
    args = [
        FFMPEG_BIN,
        "-hide_banner",
        "-y",
        "-i",
        source_audio,
        "-vn",
        "-af",
        "highpass=f=120,volume=1.8",
        "-ar",
        "48000",
        "-ac",
        "2",
        vocal_output,
    ]
    _ = run_ffmpeg(args, description="vocal separate cpu fallback vocals")


def _render_accompaniment_track(source_audio: str, accompaniment_output: str) -> None:
    args = [
        FFMPEG_BIN,
        "-hide_banner",
        "-y",
        "-i",
        source_audio,
        "-vn",
        "-af",
        "lowpass=f=3500",
        "-ar",
        "48000",
        "-ac",
        "2",
        accompaniment_output,
    ]
    _ = run_ffmpeg(args, description="vocal separate cpu fallback accompaniment")


def separate_vocals(
    job_dir: str, force_cpu: bool = False, model: str = "htdemucs"
) -> tuple[str, str]:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g5a_enhance_vocal_separate", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))
        source_audio = _pick_input_audio(artifacts)

        if not force_cpu:
            LOGGER.warning(
                "vocal separate 需要 GPU, 当前默认跳过. source=%s model=%s force_cpu=%s",
                source_audio,
                model,
                force_cpu,
            )
            gate.warn(
                "vocal_separate_skipped_gpu_required",
                "vocal separate skipped because Demucs path is disabled by default",
            )
            _ = job.update_field("artifacts.enhance.vocal_track", source_audio)
            _ = job.update_field("artifacts.enhance.accompaniment_track", source_audio)
            _ = job.update_field(
                "gates.metrics.g5a_enhance_hard.vocal_separate",
                {
                    "status": "skipped",
                    "reason": "gpu_required",
                    "force_cpu": False,
                    "model": model,
                    "source": source_audio,
                },
            )
            artifact_path = source_audio
            return source_audio, source_audio

        vocal_output = str(
            prepare_output_path(str(Path(resolved_job_dir) / "vocals_track.wav"))
        )
        accompaniment_output = str(
            prepare_output_path(str(Path(resolved_job_dir) / "accompaniment_track.wav"))
        )

        _render_vocal_track(source_audio, vocal_output)
        _render_accompaniment_track(source_audio, accompaniment_output)

        _ = validate_input_file(vocal_output)
        _ = validate_input_file(accompaniment_output)

        LOGGER.info(
            "vocal separate CPU 占位处理完成 source=%s vocal=%s accompaniment=%s model=%s",
            source_audio,
            vocal_output,
            accompaniment_output,
            model,
        )

        _ = job.update_field("artifacts.enhance.vocal_track", vocal_output)
        _ = job.update_field(
            "artifacts.enhance.accompaniment_track", accompaniment_output
        )
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.vocal_separate",
            {
                "status": "cpu_fallback",
                "force_cpu": True,
                "model": model,
                "source": source_audio,
                "vocal_track": vocal_output,
                "accompaniment_track": accompaniment_output,
            },
        )
        artifact_path = vocal_output
        return vocal_output, accompaniment_output

    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("vocal separate 失败: %s", error_detail)
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Video Factory vocal separate fallback tool"
    )
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="显式启用 CPU 占位分离 (默认跳过)",
    )
    _ = parser.add_argument(
        "--model",
        default="htdemucs",
        help="占位记录模型名 (默认 htdemucs)",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = separate_vocals(
        job_dir=cast(str, args.job_dir),
        force_cpu=cast(bool, args.force_cpu),
        model=cast(str, args.model),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
