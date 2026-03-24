"""Preflight environment capability detection for video-factory pipeline. — Jimi"""

from __future__ import annotations

import importlib
import json
import logging
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

FFMPEG_BIN = os.environ.get("FFMPEG_BIN", "/opt/homebrew/bin/ffmpeg")
FFPROBE_BIN = os.environ.get("FFPROBE_BIN", "/opt/homebrew/bin/ffprobe")

REPORT_FILE = "preflight_report.json"
MIN_DISK_GB = 1.0


def _check_ffmpeg() -> dict[str, Any]:
    """Check FFmpeg availability, version, subtitles filter, and libass support."""
    result: dict[str, Any] = {
        "available": False,
        "version": "",
        "subtitles_filter": False,
        "libass": False,
    }
    try:
        proc = subprocess.run(
            [FFMPEG_BIN, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            result["available"] = True
            first_line = proc.stdout.split("\n")[0] if proc.stdout else ""
            parts = first_line.split()
            result["version"] = parts[2] if len(parts) >= 3 else first_line.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        LOGGER.warning("ffmpeg check failed: %s", exc)
        return result

    # subtitles filter
    try:
        proc = subprocess.run(
            [FFMPEG_BIN, "-filters"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and "subtitles" in proc.stdout:
            result["subtitles_filter"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    # libass
    try:
        proc = subprocess.run(
            [FFMPEG_BIN, "-buildconf"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and "enable-libass" in proc.stdout:
            result["libass"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    return result


def _check_whisperx() -> dict[str, Any]:
    """Check WhisperX availability and compute device."""
    result: dict[str, Any] = {"available": False, "device": "cpu"}
    try:
        importlib.import_module("whisperx")
        result["available"] = True
    except ImportError:
        return result

    try:
        torch = importlib.import_module("torch")
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            result["device"] = "cuda"
    except ImportError:
        pass
    return result


def _check_edge_tts() -> dict[str, Any]:
    """Check edge-tts availability."""
    try:
        importlib.import_module("edge_tts")
        return {"available": True}
    except ImportError:
        return {"available": False}


def _check_dependencies() -> dict[str, bool]:
    """Check key Python dependencies."""
    deps = {}
    for name in ("moviepy", "yt_dlp", "whisperx"):
        try:
            importlib.import_module(name)
            deps[name] = True
        except ImportError:
            deps[name] = False
    return deps


def _check_disk_space(path: str) -> float:
    """Return free disk space in GB for the given path."""
    try:
        usage = shutil.disk_usage(path)
        return round(usage.free / (1024**3), 2)
    except OSError:
        return 0.0


def _check_gpu() -> dict[str, Any]:
    """Check GPU availability via torch."""
    try:
        torch = importlib.import_module("torch")
        available = hasattr(torch, "cuda") and torch.cuda.is_available()
        return {"available": available}
    except ImportError:
        return {"available": False}


def run_preflight(job_dir: str) -> dict[str, Any]:
    """Run all preflight checks and return structured report."""
    warnings: list[str] = []
    blockers: list[str] = []

    ffmpeg = _check_ffmpeg()
    if not ffmpeg["available"]:
        blockers.append("ffmpeg not found or not executable")
    elif not ffmpeg["subtitles_filter"]:
        warnings.append("ffmpeg subtitles filter not available")
    if ffmpeg["available"] and not ffmpeg["libass"]:
        warnings.append("libass not compiled — subtitle burn-in may not work")

    whisperx = _check_whisperx()
    if not whisperx["available"]:
        warnings.append("whisperx not installed — forced alignment unavailable")

    edge_tts = _check_edge_tts()
    if not edge_tts["available"]:
        blockers.append("edge-tts not installed — TTS generation unavailable")

    dependencies = _check_dependencies()
    missing = [k for k, v in dependencies.items() if not v]
    if missing:
        warnings.append(f"missing optional dependencies: {', '.join(missing)}")

    disk_space_gb = _check_disk_space(job_dir)
    if disk_space_gb < MIN_DISK_GB:
        blockers.append(
            f"disk space critically low: {disk_space_gb} GB (min {MIN_DISK_GB} GB)"
        )

    gpu = _check_gpu()

    if blockers:
        overall = "fail"
    elif warnings:
        overall = "warn"
    else:
        overall = "pass"

    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "checks": {
            "ffmpeg": ffmpeg,
            "whisperx": whisperx,
            "edge_tts": edge_tts,
            "dependencies": dependencies,
            "disk_space_gb": disk_space_gb,
            "gpu": gpu,
        },
        "warnings": warnings,
        "blockers": blockers,
        "overall": overall,
    }

    # Write report
    job_path = Path(job_dir)
    job_path.mkdir(parents=True, exist_ok=True)
    report_path = job_path / REPORT_FILE
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    LOGGER.info("Preflight report written to %s — overall: %s", report_path, overall)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preflight environment check")
    parser.add_argument(
        "--job-dir", required=True, help="Job directory for report output"
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=args.job_dir)

    report = run_preflight(args.job_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["overall"] != "fail" else 1)
