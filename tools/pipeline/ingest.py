from __future__ import annotations

import argparse
import importlib
import logging
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    FFPROBE_BIN,
    Gate,
    JobManifest,
    get_peak_memory_mb,
    load_config,
    maybe_cleanup,
    run_ffprobe,
    validate_input_file,
)
from tools.core.audio import extract_audio
from tools.core.probe import extract_keyframes

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class IngestError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _safe_float(value: Any, default: float = 0.0) -> float:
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


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _parse_ts_to_seconds(ts: str) -> float:
    text = ts.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) == 2:
        minutes = _safe_float(parts[0])
        seconds = _safe_float(parts[1])
        return minutes * 60.0 + seconds
    if len(parts) == 3:
        hours = _safe_float(parts[0])
        minutes = _safe_float(parts[1])
        seconds = _safe_float(parts[2])
        return hours * 3600.0 + minutes * 60.0 + seconds
    return _safe_float(text)


def _tokenize_words_with_estimated_time(
    text: str, start_s: float, end_s: float
) -> list[dict[str, Any]]:
    tokens = [token for token in re.split(r"\s+", text.strip()) if token]
    if not tokens:
        return []

    duration = max(0.0, end_s - start_s)
    step = duration / len(tokens) if duration > 0 else 0.0
    words: list[dict[str, Any]] = []
    for i, token in enumerate(tokens):
        token_start = start_s + step * i
        token_end = start_s + step * (i + 1)
        words.append(
            {
                "word": token,
                "start": round(token_start, 3),
                "end": round(token_end, 3),
            }
        )
    return words


def _parse_subtitle_file(file_path: str) -> list[dict[str, Any]]:
    path = Path(file_path)
    content = path.read_text(encoding="utf-8", errors="ignore")
    lines = content.splitlines()

    pattern = re.compile(
        r"(?P<start>\d{2}:\d{2}:\d{2}[\.,]\d{3}|\d{2}:\d{2}[\.,]\d{3})"
        r"\s*-->\s*"
        r"(?P<end>\d{2}:\d{2}:\d{2}[\.,]\d{3}|\d{2}:\d{2}[\.,]\d{3})"
    )

    segments: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if (
            not line
            or line.isdigit()
            or line == "WEBVTT"
            or line.startswith("NOTE")
            or line.startswith("STYLE")
        ):
            i += 1
            continue

        match = pattern.search(line)
        if not match:
            i += 1
            continue

        start_s = _parse_ts_to_seconds(match.group("start"))
        end_s = _parse_ts_to_seconds(match.group("end"))
        i += 1

        text_lines: list[str] = []
        while i < len(lines):
            text_line = lines[i].strip()
            if not text_line:
                break
            if pattern.search(text_line):
                break
            text_lines.append(text_line)
            i += 1

        text = re.sub(r"<[^>]+>", "", " ".join(text_lines)).strip()
        if text:
            segments.append(
                {
                    "start": round(start_s, 3),
                    "end": round(end_s, 3),
                    "text": text,
                    "words": _tokenize_words_with_estimated_time(text, start_s, end_s),
                }
            )

        i += 1

    return segments


def _detect_subtitle_files(job_dir: str) -> list[str]:
    path = Path(job_dir)
    candidates: list[Path] = []
    for ext in ("*.vtt", "*.srt"):
        candidates.extend(path.glob(ext))

    if not candidates:
        return []

    lang_priority = [".en.", ".zh-hans.", ".zh-hant.", ".zh."]

    def sort_key(item: Path) -> tuple[int, int, str]:
        name = item.name.lower()
        score = len(lang_priority)
        for idx, mark in enumerate(lang_priority):
            if mark in name:
                score = idx
                break
        suffix_score = 0 if item.suffix.lower() == ".srt" else 1
        return (score, suffix_score, name)

    return [str(p) for p in sorted(candidates, key=sort_key)]


def _import_yt_dlp() -> Any:
    try:
        yt_dlp = importlib.import_module("yt_dlp")
    except ImportError as exc:
        raise IngestError("E_DEP_YTDLP_MISSING", "yt-dlp 未安装") from exc
    return yt_dlp


def _import_whisperx() -> Any:
    try:
        whisperx = importlib.import_module("whisperx")
    except ImportError as exc:
        raise IngestError(
            "E_DEP_WHISPERX_MISSING", "whisperx 未安装，且缺少 YouTube 字幕"
        ) from exc
    return whisperx


def _build_cookie_opts(
    cookies_from_browser: str | None, cookies_file: str | None
) -> dict[str, Any]:
    if cookies_file:
        cookie_path = Path(cookies_file).expanduser().resolve()
        if not cookie_path.is_file():
            raise ValueError("cookies_file does not exist or is not a file")
        LOGGER.debug("Using yt-dlp cookies from file")
        return {"cookiefile": str(cookie_path)}

    if cookies_from_browser:
        LOGGER.debug("Using yt-dlp cookies from browser")
        return {"cookiesfrombrowser": (cookies_from_browser,)}

    return {}


def _extract_youtube_info(
    url: str,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> dict[str, Any]:
    yt_dlp = _import_yt_dlp()
    ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    ydl_opts.update(_build_cookie_opts(cookies_from_browser, cookies_file))
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not isinstance(info, dict):
        raise IngestError("E_YTDLP_INFO", "yt-dlp 返回的元数据格式不合法")
    return info


def _download_video_and_subtitles(
    url: str,
    job_dir: str,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> dict[str, Any]:
    yt_dlp = _import_yt_dlp()

    # 先下载视频 (不含字幕, 避免字幕 429 导致整体失败)
    video_opts = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": os.path.join(job_dir, "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
    }
    video_opts.update(_build_cookie_opts(cookies_from_browser, cookies_file))
    with yt_dlp.YoutubeDL(video_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    if not isinstance(info, dict):
        raise IngestError("E_YTDLP_DOWNLOAD", "下载结果格式不合法")

    # 单独尝试下载字幕 (失败不阻断)
    sub_opts = {
        "outtmpl": os.path.join(job_dir, "%(id)s.%(ext)s"),
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "zh-Hans", "zh-Hant"],
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
    }
    sub_opts.update(_build_cookie_opts(cookies_from_browser, cookies_file))
    try:
        with yt_dlp.YoutubeDL(sub_opts) as ydl:
            ydl.extract_info(url, download=True)
        LOGGER.info("字幕下载完成")
    except Exception as exc:
        LOGGER.warning("字幕下载失败 (将回退 WhisperX): %s", exc)

    return info


def _pick_video_path(job_dir: str, video_id: str | None = None) -> str:
    root = Path(job_dir)
    exts = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}

    candidates: list[Path] = []
    for path in root.iterdir():
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if video_id and not path.name.startswith(video_id):
            continue
        candidates.append(path)

    if not candidates and video_id is not None:
        for path in root.iterdir():
            if path.is_file() and path.suffix.lower() in exts:
                candidates.append(path)

    if not candidates:
        raise IngestError("E_VIDEO_NOT_FOUND", "未找到下载后的视频文件")

    selected = max(candidates, key=lambda p: p.stat().st_size)
    return str(selected)


def _best_height(info: dict[str, Any]) -> int:
    direct_height = _safe_int(info.get("height"), 0)
    if direct_height > 0:
        return direct_height

    formats = info.get("formats")
    if not isinstance(formats, list):
        return 0

    heights = []
    for item in formats:
        if isinstance(item, dict):
            heights.append(_safe_int(item.get("height"), 0))
    return max(heights, default=0)


def _has_any_subtitle(info: dict[str, Any]) -> bool:
    subtitles = info.get("subtitles")
    if isinstance(subtitles, dict) and len(subtitles) > 0:
        return True
    auto_subtitles = info.get("automatic_captions")
    if isinstance(auto_subtitles, dict) and len(auto_subtitles) > 0:
        return True
    return False


def _run_ffmpeg_segment(
    audio_path: str, segment_dir: str, segment_seconds: int
) -> list[str]:
    from tools.common import FFMPEG_BIN

    segment_root = Path(segment_dir)
    segment_root.mkdir(parents=True, exist_ok=True)
    out_pattern = segment_root / "segment_%03d.wav"

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        audio_path,
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-c",
        "copy",
        str(out_pattern),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise IngestError(
            "E_AUDIO_SEGMENT",
            f"音频切分失败: {completed.stderr.strip() or completed.stdout.strip()}",
        )

    segments = sorted(segment_root.glob("segment_*.wav"))
    if not segments:
        raise IngestError("E_AUDIO_SEGMENT_EMPTY", "音频切分后未产出任何分段")
    return [str(p) for p in segments]


def _select_whisper_device(config: dict[str, Any]) -> tuple[str, str]:
    """Select WhisperX device and compute_type. Returns (device, compute_type)."""
    resources = config.get("resources", {})
    cfg_device = str(resources.get("whisperx_device", "auto"))
    cfg_compute = str(resources.get("whisperx_compute_type", "auto"))

    # Explicit config overrides auto-detection
    if cfg_device != "auto" and cfg_compute != "auto":
        return cfg_device, cfg_compute

    # Auto-detection
    try:
        torch = importlib.import_module("torch")

        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
        else:
            device = "cpu"
            compute_type = "int8"
    except ImportError:
        device = "cpu"
        compute_type = "int8"

    # Override with explicit config if only one is set
    if cfg_device != "auto":
        device = cfg_device
    if cfg_compute != "auto":
        compute_type = cfg_compute

    return device, compute_type


def _transcribe_whisperx(
    audio_path: str,
    config: dict[str, Any],
    duration_s: float,
    job_dir: str,
) -> list[dict[str, Any]]:
    whisperx = _import_whisperx()

    model_name = str(config["resources"]["whisperx_model"])
    max_segment_min = int(config["resources"]["max_segment_duration_min"])
    segment_seconds = max(60, max_segment_min * 60)
    needs_chunking = duration_s > 20 * 60

    device, compute_type = _select_whisper_device(config)
    LOGGER.info(
        "WhisperX device=%s compute_type=%s model=%s",
        device,
        compute_type,
        model_name,
    )

    try:
        model = whisperx.load_model(model_name, device, compute_type=compute_type)
    except Exception:
        if device != "cpu":
            LOGGER.warning("WhisperX %s 加载失败, 回退到 cpu/int8", device)
            device, compute_type = "cpu", "int8"
            model = whisperx.load_model(model_name, device, compute_type=compute_type)
        else:
            raise

    audio_files: list[tuple[str, float]] = []
    if needs_chunking:
        segment_dir = os.path.join(job_dir, "audio_segments")
        chunks = _run_ffmpeg_segment(audio_path, segment_dir, segment_seconds)
        for idx, chunk in enumerate(chunks):
            audio_files.append((chunk, idx * float(segment_seconds)))
    else:
        audio_files.append((audio_path, 0.0))

    merged_segments: list[dict[str, Any]] = []
    for chunk_path, offset_s in audio_files:
        audio = whisperx.load_audio(chunk_path)
        result = model.transcribe(audio)
        language = result.get("language", "en")

        align_model, align_metadata = whisperx.load_align_model(
            language_code=language,
            device=device,
        )
        aligned = whisperx.align(
            result["segments"], align_model, align_metadata, audio, device
        )

        raw_segments = aligned.get("segments", [])
        if not isinstance(raw_segments, list):
            continue

        for segment in raw_segments:
            if not isinstance(segment, dict):
                continue
            start_s = _safe_float(segment.get("start"), 0.0) + offset_s
            end_s = _safe_float(segment.get("end"), start_s) + offset_s
            text = str(segment.get("text", "")).strip()
            if not text:
                continue

            raw_words = segment.get("words", [])
            words: list[dict[str, Any]] = []
            if isinstance(raw_words, list):
                for word_info in raw_words:
                    if not isinstance(word_info, dict):
                        continue
                    word_text = str(word_info.get("word", "")).strip()
                    if not word_text:
                        continue
                    word_start = _safe_float(word_info.get("start"), 0.0) + offset_s
                    word_end = _safe_float(word_info.get("end"), word_start) + offset_s
                    words.append(
                        {
                            "word": word_text,
                            "start": round(word_start, 3),
                            "end": round(word_end, 3),
                        }
                    )

            merged_segments.append(
                {
                    "start": round(start_s, 3),
                    "end": round(end_s, 3),
                    "text": text,
                    "words": words,
                }
            )

    if not merged_segments:
        raise IngestError("E_WHISPERX_EMPTY", "WhisperX 未产出可用字幕")

    return merged_segments


def _load_subtitle_segments_or_asr(
    job_dir: str,
    audio_path: str,
    config: dict[str, Any],
    duration_s: float,
) -> tuple[list[dict[str, Any]], bool]:
    subtitle_files = _detect_subtitle_files(job_dir)
    if subtitle_files:
        LOGGER.info("检测到 YouTube 字幕: %s", subtitle_files[0])
        segments = _parse_subtitle_file(subtitle_files[0])
        if segments:
            return segments, True
        LOGGER.warning("字幕文件存在但解析为空，回退 WhisperX")

    LOGGER.info("未找到可用字幕，启用 WhisperX")
    segments = _transcribe_whisperx(audio_path, config, duration_s, job_dir)
    return segments, False


def _ensure_job_dir(
    config: dict[str, Any], job_dir: str | None
) -> tuple[str, str | None]:
    if job_dir:
        resolved = str(Path(job_dir).expanduser().resolve())
        return resolved, None

    workspace = str(Path(config["paths"]["workspace"]).expanduser().resolve())
    generated_id = str(uuid.uuid4())
    resolved = os.path.join(workspace, generated_id)
    return resolved, generated_id


def _probe_local_video(video_path: str) -> dict[str, Any]:
    """Probe a local video file with ffprobe and return metadata dict."""
    args = [
        FFPROBE_BIN,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = run_ffprobe(args, description="probe local video")
    import json as _json

    data = _json.loads(result.stdout)
    fmt = data.get("format", {})
    duration_s = _safe_float(fmt.get("duration"), 0.0)

    height = 0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            h = _safe_int(stream.get("height"), 0)
            if h > height:
                height = h

    title = Path(video_path).stem
    return {
        "duration": duration_s,
        "height": height,
        "title": title,
        "id": None,
        "uploader": None,
        "view_count": 0,
    }


def ingest(
    url: str,
    job_dir: str | None = None,
    local_path: str | None = None,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> str:
    config = load_config()
    resolved_job_dir, generated_id = _ensure_job_dir(config, job_dir)
    Path(resolved_job_dir).mkdir(parents=True, exist_ok=True)

    is_local = local_path is not None
    effective_url = url if not is_local else f"local://{local_path}"

    job = JobManifest(resolved_job_dir)
    _ = job.create(effective_url)
    if generated_id is not None:
        _ = job.update_field("job_id", generated_id)

    gate = Gate("gate_1", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        _ = job.update_stage("ingest", "running")

        resolved_local: Path | None = None
        downloaded_info: dict[str, Any] = {}

        if is_local:
            assert local_path is not None
            resolved_local = validate_input_file(local_path)
            info = _probe_local_video(str(resolved_local))
            duration_s = _safe_float(info.get("duration"), 0.0)
            height = _safe_int(info.get("height"), 0)
        else:
            info = _extract_youtube_info(
                url,
                cookies_from_browser=cookies_from_browser,
                cookies_file=cookies_file,
            )
            duration_s = _safe_float(info.get("duration"), 0.0)
            height = _best_height(info)

        max_duration_min = _safe_float(
            config["gates"]["gate_1"]["max_duration_min"], 40.0
        )
        min_resolution = _safe_int(config["gates"]["gate_1"]["min_resolution"], 480)

        duration_ok = duration_s <= max_duration_min * 60.0
        _ = gate.check(
            duration_ok,
            "gate_1.1_duration",
            f"duration={duration_s:.2f}s, limit={max_duration_min * 60.0:.2f}s",
        )
        if not duration_ok:
            raise IngestError("E_GATE1_DURATION", "视频时长超过 Gate 1 限制")

        resolution_ok = height >= min_resolution
        if resolution_ok:
            _ = gate.check(
                True, "gate_1.2_resolution", f"height={height}, min={min_resolution}"
            )
        else:
            gate.warn(
                "gate_1.2_resolution",
                f"分辨率偏低 height={height}, min={min_resolution}",
            )

        if is_local:
            gate.warn("gate_1.3_subtitle", "本地文件模式, 字幕需手动提供或 WhisperX")
            assert resolved_local is not None
            video_path = str(resolved_local)
        else:
            subtitle_available = _has_any_subtitle(info)
            if subtitle_available:
                _ = gate.check(True, "gate_1.3_subtitle", "检测到可用字幕")
            else:
                gate.warn("gate_1.3_subtitle", "未检测到字幕，将回退 WhisperX")

            downloaded_info = _download_video_and_subtitles(
                url,
                resolved_job_dir,
                cookies_from_browser=cookies_from_browser,
                cookies_file=cookies_file,
            )
            video_id = (
                str(downloaded_info.get("id")) if downloaded_info.get("id") else None
            )
            video_path = _pick_video_path(resolved_job_dir, video_id)

        artifact_path = video_path

        audio_path = extract_audio(
            video_path,
            os.path.join(resolved_job_dir, "source_audio.wav"),
            format="wav",
        )

        segments, used_youtube_subtitles = _load_subtitle_segments_or_asr(
            resolved_job_dir,
            audio_path,
            config,
            duration_s,
        )

        screenshots_dir = os.path.join(resolved_job_dir, "keyframes")
        screenshot_paths = extract_keyframes(video_path, screenshots_dir)

        if is_local:
            metadata = {
                "title": info.get("title"),
                "uploader": None,
                "duration_s": duration_s,
                "view_count": 0,
                "subtitle_source": "whisperx",
                "local_path": str(local_path),
            }
        else:
            metadata = {
                "title": downloaded_info.get("title") or info.get("title"),
                "uploader": (downloaded_info.get("uploader") or info.get("uploader")),
                "duration_s": duration_s,
                "view_count": _safe_int(
                    downloaded_info.get("view_count") or info.get("view_count"),
                    0,
                ),
                "subtitle_source": (
                    "youtube" if used_youtube_subtitles else "whisperx"
                ),
            }

        _ = job.update_field("artifacts.video_path", video_path)
        _ = job.update_field("artifacts.source_video_path", video_path)
        _ = job.update_field("artifacts.audio_path", audio_path)
        _ = job.update_field("artifacts.subtitle_segments", segments)
        _ = job.update_field("artifacts.screenshots", screenshot_paths)
        _ = job.update_field("artifacts.metadata", metadata)

        _ = job.update_stage("ingest", "done")
        maybe_cleanup(str(Path(resolved_job_dir).parent))
        return str(Path(resolved_job_dir) / "job.json")

    except Exception as exc:
        error_detail = str(exc)
        error_code = exc.code if isinstance(exc, IngestError) else "E_INGEST_UNKNOWN"
        LOGGER.exception("ingest 失败: %s", error_detail)
        try:
            _ = job.update_stage("ingest", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 ingest failed 状态失败")
        raise
    finally:
        duration = time.monotonic() - start_ts
        gate.record_metrics(
            duration_s=duration,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory ingest tool")
    source = parser.add_mutually_exclusive_group(required=True)
    _ = source.add_argument("--url", help="YouTube URL")
    _ = source.add_argument("--local", help="Local video file path")
    _ = parser.add_argument("--job-dir", default=None, help="可选: 指定 job 目录")
    _ = parser.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Browser to read cookies from (e.g. chrome, firefox)",
    )
    _ = parser.add_argument(
        "--cookies-file",
        default=None,
        help="Path to Netscape format cookies file for yt-dlp",
    )
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = ingest(
        url=args.url or "",
        job_dir=args.job_dir,
        local_path=args.local,
        cookies_from_browser=args.cookies_from_browser,
        cookies_file=args.cookies_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
