from __future__ import annotations

import argparse
import logging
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
    prepare_output_path,
    run_ffmpeg,
    to_float,
    to_str,
    validate_input_file,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

_STYLE_MAP: dict[str, dict[str, str]] = {
    "modern": {
        "Fontname": "Source Han Sans SC",
        "Fontsize": "44",
        "PrimaryColour": "&H00FFFFFF",
        "SecondaryColour": "&H00FFFFFF",
        "OutlineColour": "&H00101010",
        "BackColour": "&H80000000",
        "Bold": "0",
        "Italic": "0",
        "Underline": "0",
        "StrikeOut": "0",
        "ScaleX": "100",
        "ScaleY": "100",
        "Spacing": "0",
        "Angle": "0",
        "BorderStyle": "1",
        "Outline": "2.4",
        "Shadow": "0.6",
        "Alignment": "2",
        "MarginL": "40",
        "MarginR": "40",
        "MarginV": "38",
        "Encoding": "1",
    },
    "karaoke": {
        "Fontname": "Source Han Sans SC",
        "Fontsize": "46",
        "PrimaryColour": "&H0000F5FF",
        "SecondaryColour": "&H00FFFFFF",
        "OutlineColour": "&H00181818",
        "BackColour": "&H80000000",
        "Bold": "1",
        "Italic": "0",
        "Underline": "0",
        "StrikeOut": "0",
        "ScaleX": "100",
        "ScaleY": "100",
        "Spacing": "0",
        "Angle": "0",
        "BorderStyle": "1",
        "Outline": "2.8",
        "Shadow": "0.8",
        "Alignment": "2",
        "MarginL": "44",
        "MarginR": "44",
        "MarginV": "44",
        "Encoding": "1",
    },
    "pop": {
        "Fontname": "Source Han Sans SC",
        "Fontsize": "48",
        "PrimaryColour": "&H00A0FFFF",
        "SecondaryColour": "&H00FFFFFF",
        "OutlineColour": "&H00301A10",
        "BackColour": "&H80000000",
        "Bold": "1",
        "Italic": "0",
        "Underline": "0",
        "StrikeOut": "0",
        "ScaleX": "103",
        "ScaleY": "103",
        "Spacing": "0",
        "Angle": "0",
        "BorderStyle": "1",
        "Outline": "3.2",
        "Shadow": "1.1",
        "Alignment": "2",
        "MarginL": "34",
        "MarginR": "34",
        "MarginV": "42",
        "Encoding": "1",
    },
    "typewriter": {
        "Fontname": "Courier New",
        "Fontsize": "42",
        "PrimaryColour": "&H00FFFFFF",
        "SecondaryColour": "&H00FFFFFF",
        "OutlineColour": "&H00202020",
        "BackColour": "&H80000000",
        "Bold": "0",
        "Italic": "0",
        "Underline": "0",
        "StrikeOut": "0",
        "ScaleX": "100",
        "ScaleY": "100",
        "Spacing": "0",
        "Angle": "0",
        "BorderStyle": "1",
        "Outline": "2.2",
        "Shadow": "0.6",
        "Alignment": "2",
        "MarginL": "48",
        "MarginR": "48",
        "MarginV": "42",
        "Encoding": "1",
    },
    "highlight_keyword": {
        "Fontname": "Source Han Sans SC",
        "Fontsize": "46",
        "PrimaryColour": "&H0000FF66",
        "SecondaryColour": "&H00FFFFFF",
        "OutlineColour": "&H00141414",
        "BackColour": "&H80000000",
        "Bold": "1",
        "Italic": "0",
        "Underline": "0",
        "StrikeOut": "0",
        "ScaleX": "100",
        "ScaleY": "100",
        "Spacing": "0",
        "Angle": "0",
        "BorderStyle": "1",
        "Outline": "2.6",
        "Shadow": "0.7",
        "Alignment": "2",
        "MarginL": "40",
        "MarginR": "40",
        "MarginV": "40",
        "Encoding": "1",
    },
}


class SubtitleError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _pick_input_video(artifacts: dict[str, object]) -> str:
    enhance = as_dict(artifacts.get("enhance"))
    cropped_video = to_str(enhance.get("cropped_video"), "").strip()
    normalized_video = to_str(enhance.get("normalized_video"), "").strip()
    output_path = to_str(artifacts.get("output_path"), "").strip()
    video_path = to_str(artifacts.get("video_path"), "").strip()

    candidate = cropped_video or normalized_video or output_path or video_path
    if not candidate:
        raise SubtitleError(
            "E_SUBTITLE_INPUT_MISSING",
            "Missing artifacts.enhance.cropped_video / artifacts.enhance.normalized_video / artifacts.output_path / artifacts.video_path",
        )
    try:
        return str(validate_input_file(candidate))
    except FileNotFoundError as exc:
        raise SubtitleError("E_SUBTITLE_INPUT_NOT_FOUND", str(exc)) from exc


def _normalize_subtitle_segments(raw_segments: list[object]) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for item in raw_segments:
        payload = as_dict(item)
        if not payload:
            continue

        start_s = to_float(payload.get("start"), to_float(payload.get("start_s"), -1.0))
        end_s = to_float(payload.get("end"), to_float(payload.get("end_s"), -1.0))
        if start_s < 0.0 or end_s <= start_s:
            continue

        text = to_str(payload.get("text"), "").replace("\r", "\n").strip()
        if not text:
            continue

        normalized.append(
            {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "text": text,
            }
        )

    normalized.sort(
        key=lambda item: (
            to_float(item.get("start_s"), 0.0),
            to_float(item.get("end_s"), 0.0),
        )
    )
    return normalized


def _format_ass_timestamp(seconds: float) -> str:
    safe_seconds = max(0.0, seconds)
    total_cs = int(round(safe_seconds * 100.0))

    hours = total_cs // 360000
    remain = total_cs % 360000
    minutes = remain // 6000
    remain = remain % 6000
    secs = remain // 100
    centis = remain % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    escaped = text.replace("\\", r"\\")
    escaped = escaped.replace("{", r"\{").replace("}", r"\}")
    escaped = escaped.replace("\n", r"\N")
    return escaped.strip() or " "


def _build_ass_document(
    style_name: str,
    subtitle_segments: list[dict[str, object]],
) -> str:
    style = _STYLE_MAP.get(style_name)
    if style is None:
        raise SubtitleError("E_SUBTITLE_STYLE_UNKNOWN", f"Unknown style: {style_name}")

    style_line = (
        "Style: Default,{Fontname},{Fontsize},{PrimaryColour},{SecondaryColour},"
        "{OutlineColour},{BackColour},{Bold},{Italic},{Underline},{StrikeOut},"
        "{ScaleX},{ScaleY},{Spacing},{Angle},{BorderStyle},{Outline},{Shadow},"
        "{Alignment},{MarginL},{MarginR},{MarginV},{Encoding}"
    ).format(**style)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        style_line,
        "",
        "[Events]",
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]

    for segment in subtitle_segments:
        start_s = to_float(segment.get("start_s"), 0.0)
        end_s = to_float(segment.get("end_s"), 0.0)
        if end_s <= start_s:
            continue
        event_text = _escape_ass_text(to_str(segment.get("text"), ""))
        lines.append(
            "Dialogue: 0,{},{},Default,,0,0,0,,{}".format(
                _format_ass_timestamp(start_s),
                _format_ass_timestamp(end_s),
                event_text,
            )
        )

    return "\n".join(lines) + "\n"


def _escape_filter_path(path_value: str) -> str:
    escaped = path_value.replace("\\", r"\\")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace(",", r"\,")
    escaped = escaped.replace("[", r"\[")
    escaped = escaped.replace("]", r"\]")
    return escaped


def _burn_subtitles(input_video: str, subtitle_ass: str, output_path: str) -> None:
    subtitle_filter = "subtitles=filename={}".format(_escape_filter_path(subtitle_ass))
    args = [
        FFMPEG_BIN,
        "-hide_banner",
        "-y",
        "-i",
        input_video,
        "-vf",
        subtitle_filter,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        output_path,
    ]
    _ = run_ffmpeg(args, description="enhance subtitle burn-in")


def render_subtitle_effect(job_dir: str, style_name: str) -> str:
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("g5a_enhance_subtitle", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        data = job.load()
        artifacts = as_dict(data.get("artifacts"))

        input_video = _pick_input_video(artifacts)
        subtitle_raw = as_list(artifacts.get("subtitle_segments"))
        if not subtitle_raw:
            raise SubtitleError(
                "E_SUBTITLE_SEGMENTS_MISSING", "Missing artifacts.subtitle_segments"
            )

        subtitle_segments = _normalize_subtitle_segments(subtitle_raw)
        if not subtitle_segments:
            raise SubtitleError(
                "E_SUBTITLE_SEGMENTS_EMPTY", "No valid subtitle segments found"
            )

        ass_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "enhanced_subtitles.ass"))
        )
        output_path = str(
            prepare_output_path(str(Path(resolved_job_dir) / "enhanced_subtitled.mp4"))
        )
        artifact_path = output_path

        ass_payload = _build_ass_document(style_name, subtitle_segments)
        _ = Path(ass_path).write_text(ass_payload, encoding="utf-8")
        _ = validate_input_file(ass_path)

        LOGGER.info(
            "Start subtitle burn-in style=%s subtitle_count=%s",
            style_name,
            len(subtitle_segments),
        )
        _burn_subtitles(
            input_video=input_video, subtitle_ass=ass_path, output_path=output_path
        )
        _ = validate_input_file(output_path)

        _ = job.update_field("artifacts.enhance.subtitled_video", output_path)
        _ = job.update_field(
            "gates.metrics.g5a_enhance_hard.subtitle",
            {
                "style": style_name,
                "subtitle_count": len(subtitle_segments),
                "output_path": output_path,
            },
        )

        return output_path
    except Exception as exc:
        error_detail = str(exc)
        LOGGER.exception("subtitle render failed: %s", error_detail)
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory subtitle effect tool")
    _ = parser.add_argument("--job-dir", required=True, help="job directory")
    _ = parser.add_argument(
        "--style",
        default="modern",
        choices=sorted(_STYLE_MAP.keys()),
        help="subtitle style name",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="log level")
    args = parser.parse_args()

    style_name = cast(str, args.style)
    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = render_subtitle_effect(cast(str, args.job_dir), style_name=style_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
