from __future__ import annotations

import argparse
import logging
import shutil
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
    prepare_output_path,
    to_str,
    validate_input_file,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class InpaintError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _pick_input_video(artifacts: dict[str, object]) -> str:
    enhance = as_dict(artifacts.get("enhance"))
    candidates = [
        to_str(enhance.get("cropped_video"), "").strip(),
        to_str(enhance.get("normalized_video"), "").strip(),
        to_str(artifacts.get("output_path"), "").strip(),
        to_str(artifacts.get("video_path"), "").strip(),
    ]

    selected = next((candidate for candidate in candidates if candidate), "")
    if not selected:
        raise InpaintError(
            "E_INPAINT_INPUT_MISSING",
            "缺少 artifacts.enhance.cropped_video / artifacts.enhance.normalized_video / artifacts.output_path / artifacts.video_path",
        )

    try:
        return str(validate_input_file(selected))
    except FileNotFoundError as exc:
        raise InpaintError("E_INPAINT_INPUT_NOT_FOUND", str(exc)) from exc


def inpaint_video(job_dir: str, force_cpu: bool = False) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g5a_enhance_inpaint", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))
        input_path = _pick_input_video(artifacts)

        if not force_cpu:
            LOGGER.warning(
                "inpaint 需要 GPU, 当前默认跳过. source=%s force_cpu=%s",
                input_path,
                force_cpu,
            )
            gate.warn(
                "inpaint_skipped_gpu_required",
                "inpaint skipped because GPU-heavy path is disabled by default",
            )
            _ = job.update_field("artifacts.enhance.inpainted_video", input_path)
            _ = job.update_field(
                "gates.metrics.g5a_enhance_hard.inpaint",
                {
                    "status": "skipped",
                    "reason": "gpu_required",
                    "force_cpu": False,
                    "source": input_path,
                },
            )
            artifact_path = input_path
            return input_path

        output_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "enhanced_inpainted.mp4"))
        )
        shutil.copy2(input_path, output_path)
        _ = validate_input_file(output_path)

        LOGGER.info(
            "inpaint 使用 CPU 占位处理完成 source=%s output=%s",
            input_path,
            output_path,
        )

        _ = job.update_field("artifacts.enhance.inpainted_video", output_path)
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.inpaint",
            {
                "status": "cpu_fallback",
                "force_cpu": True,
                "model": "lama_placeholder",
                "source": input_path,
                "output": output_path,
            },
        )
        artifact_path = output_path
        return output_path

    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("inpaint 失败: %s", error_detail)
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory inpaint fallback tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="显式启用 CPU 占位处理 (默认跳过)",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = inpaint_video(
        job_dir=cast(str, args.job_dir),
        force_cpu=cast(bool, args.force_cpu),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
