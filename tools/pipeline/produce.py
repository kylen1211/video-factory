#!/usr/bin/env python3
"""vf_produce — 视频合成与渲染工具 (FFmpeg/MoviePy 双引擎)
Author: Jimi
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import (
    FFMPEG_BIN,
    FFmpegError,
    Gate,
    JobManifest,
    get_peak_memory_mb,
    load_config,
)
from tools.core.audio import (
    adjust_atempo,
    extract_audio,
    fix_clipping,
    normalize_loudness,
)
from tools.core.encode import replace_audio, vfr_to_cfr
from tools.core.fingerprint import (
    check_fingerprint,
    compute_stage_input_fingerprint,
    store_fingerprint,
)
from tools.core.probe import detect_clipping, get_media_info
from tools.ops.concat import crossfade_concat
from tools.ops.cut import split_video as _split_video_fn
from tools.ops.overlay import add_watermark, overlay_image

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class ProduceError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _safe_float(value: object, default: float = 0.0) -> float:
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


def _safe_int(value: object, default: int = 0) -> int:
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


def _safe_str(value: object, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        out: dict[str, object] = {}
        for key, item in raw.items():
            if isinstance(key, str):
                out[key] = item
        return out
    return {}


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return cast(list[object], value)
    return []


def _resolve_file(path_text: str, base_dir: Path) -> Path:
    candidate = Path(path_text).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def _validate_existing_file(path: Path, field_name: str) -> str:
    if not path.exists():
        raise ProduceError("E_PRODUCE_FILE_NOT_FOUND", f"{field_name} 不存在: {path}")
    if not path.is_file():
        raise ProduceError("E_PRODUCE_FILE_INVALID", f"{field_name} 不是文件: {path}")
    return str(path)


def _ensure_parent(path_text: str) -> Path:
    path = Path(path_text).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _ffmpeg_run(args: list[str], description: str) -> None:
    LOGGER.info("[ffmpeg] %s", description)
    LOGGER.debug("[ffmpeg] cmd=%s", " ".join(args))
    cp = subprocess.run(args, capture_output=True, text=True)
    if cp.returncode != 0:
        raise FFmpegError(" ".join(args), cp.returncode, cp.stderr)
    if cp.stderr.strip():
        LOGGER.debug("[ffmpeg] stderr=%s", cp.stderr.strip())


@lru_cache(maxsize=1)
def _ffmpeg_encoders() -> set[str]:
    try:
        cp = subprocess.run(
            [FFMPEG_BIN, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
        )
    except Exception:
        LOGGER.debug("ffmpeg encoder list unavailable", exc_info=True)
        return set()

    if cp.returncode != 0:
        return set()

    encoders: set[str] = set()
    for line in cp.stdout.splitlines():
        text = line.strip()
        if not text or text.startswith("Encoders:") or text.startswith("------"):
            continue
        parts = text.split()
        if len(parts) < 2:
            continue
        flags = parts[0]
        name = parts[1]
        if "V" in flags:
            encoders.add(name)
    return encoders


def _select_h264_encoder(config: dict[str, object]) -> str:
    if not bool(config.get("gpu_available", False)):
        return "libx264"

    encoders = _ffmpeg_encoders()
    preferred = _safe_str(config.get("preferred_h264_encoder"), "").strip().lower()
    if preferred and preferred in encoders:
        return preferred

    for candidate in ("h264_nvenc", "h264_amf", "h264_vaapi", "h264_videotoolbox"):
        if candidate in encoders:
            return candidate
    return "libx264"


def _get_config(manifest: dict[str, object]) -> dict[str, object]:
    config = _as_dict(manifest.get("config"))
    if config:
        return config
    loaded = load_config()
    return cast(dict[str, object], loaded)


def _normalize_card_overlays(
    items: list[object], job_dir: Path
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for idx, raw in enumerate(items, start=1):
        item = _as_dict(raw)
        if not item:
            LOGGER.warning("跳过非法 card_overlay idx=%d", idx)
            continue

        card_path_text = _safe_str(item.get("card_path")).strip()
        if not card_path_text:
            LOGGER.warning("跳过 card_overlay idx=%d: card_path 为空", idx)
            continue
        card_path = _resolve_file(card_path_text, job_dir)
        if not card_path.exists() or not card_path.is_file():
            LOGGER.warning("跳过 card_overlay idx=%d: 文件不存在 %s", idx, card_path)
            continue

        timestamp_s = max(0.0, _safe_float(item.get("timestamp_s"), 0.0))
        duration_s = max(0.0, _safe_float(item.get("duration_s"), 0.0))
        if duration_s <= 0:
            LOGGER.warning("跳过 card_overlay idx=%d: duration_s<=0", idx)
            continue

        out.append(
            {
                "card_path": str(card_path),
                "timestamp_s": round(timestamp_s, 6),
                "duration_s": round(duration_s, 6),
                "x": _safe_int(item.get("x"), 0),
                "y": _safe_int(item.get("y"), 0),
                "width": max(0, _safe_int(item.get("width"), 0)),
                "height": max(0, _safe_int(item.get("height"), 0)),
            }
        )

    out.sort(key=lambda x: _safe_float(x.get("timestamp_s"), 0.0))
    return out


def _normalize_chart_overlays(
    items: list[object], job_dir: Path
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for idx, raw in enumerate(items, start=1):
        item = _as_dict(raw)
        if not item:
            LOGGER.warning("跳过非法 chart_overlay idx=%d", idx)
            continue

        chart_path_text = _safe_str(item.get("chart_path")).strip()
        if not chart_path_text:
            LOGGER.warning("跳过 chart_overlay idx=%d: chart_path 为空", idx)
            continue
        chart_path = _resolve_file(chart_path_text, job_dir)
        if not chart_path.exists() or not chart_path.is_file():
            LOGGER.warning("跳过 chart_overlay idx=%d: 文件不存在 %s", idx, chart_path)
            continue

        timestamp_s = max(0.0, _safe_float(item.get("timestamp_s"), 0.0))
        duration_s = max(0.0, _safe_float(item.get("duration_s"), 0.0))
        if duration_s <= 0:
            LOGGER.warning("跳过 chart_overlay idx=%d: duration_s<=0", idx)
            continue

        out.append(
            {
                "chart_path": str(chart_path),
                "timestamp_s": round(timestamp_s, 6),
                "duration_s": round(duration_s, 6),
                "width": max(0, _safe_int(item.get("width"), 0)),
                "height": max(0, _safe_int(item.get("height"), 0)),
                "x": _safe_int(item.get("x"), -1),
                "y": _safe_int(item.get("y"), -1),
            }
        )

    out.sort(key=lambda x: _safe_float(x.get("timestamp_s"), 0.0))
    return out


def _pick_source_video_path(
    artifacts: dict[str, object],
    job_dir: Path,
    config: dict[str, object],
) -> str:
    enhance = _as_dict(artifacts.get("enhance"))
    allow_inpaint_mainflow = bool(config.get("allow_inpaint_mainflow", False))
    enabled_raw = _as_list(config.get("enhance_enabled"))
    enabled = {
        _safe_str(item, "").strip().lower()
        for item in enabled_raw
        if _safe_str(item, "").strip()
    }

    wm_removal = _as_dict(artifacts.get("watermark_removal"))

    candidates: list[tuple[str, str, str]] = [
        (
            _safe_str(wm_removal.get("output_video")),
            "artifacts.watermark_removal.output_video",
            "watermark_removal",
        ),
        (
            _safe_str(enhance.get("inpainted_video")),
            "artifacts.enhance.inpainted_video",
            "inpaint",
        ),
        (
            _safe_str(enhance.get("subtitled_video")),
            "artifacts.enhance.subtitled_video",
            "subtitle",
        ),
        (
            _safe_str(enhance.get("cropped_video")),
            "artifacts.enhance.cropped_video",
            "crop",
        ),
        (
            _safe_str(enhance.get("normalized_video")),
            "artifacts.enhance.normalized_video",
            "normalize",
        ),
        (
            _safe_str(artifacts.get("scene_assembled_path")),
            "artifacts.scene_assembled_path",
            "scene",
        ),
        (_safe_str(artifacts.get("video_path")), "artifacts.video_path", "base"),
    ]

    for path_text, field_name, feature in candidates:
        if feature == "inpaint" and not allow_inpaint_mainflow:
            continue
        if enabled and feature not in enabled and feature != "base":
            continue
        candidate = path_text.strip()
        if not candidate:
            continue
        resolved = _resolve_file(candidate, job_dir)
        if resolved.exists() and resolved.is_file():
            if field_name != "artifacts.video_path":
                LOGGER.info(
                    "使用增强产物作为输入视频: %s(feature=%s) -> %s",
                    field_name,
                    feature,
                    resolved,
                )
            return str(resolved)

    raise ProduceError("E_PRODUCE_VIDEO_MISSING", "缺少可用输入视频路径")


def _enabled_enhance_features(config: dict[str, object]) -> set[str]:
    enabled_raw = _as_list(config.get("enhance_enabled"))
    return {
        _safe_str(item, "").strip().lower()
        for item in enabled_raw
        if _safe_str(item, "").strip()
    }


def _run_optional_enhance_steps(
    config: dict[str, object],
    job_dir: Path,
) -> dict[str, object]:
    enabled = _enabled_enhance_features(config)
    if not enabled:
        return {"enabled": [], "executed": []}

    metrics: dict[str, object] = {
        "enabled": sorted(enabled),
        "executed": [],
    }

    if "inpaint" in enabled:
        force_cpu = bool(config.get("force_cpu_inpaint", False))
        try:
            inpaint_module = importlib.import_module("enhance.inpaint")
            inpaint_func = getattr(inpaint_module, "inpaint_video")
            output_path = inpaint_func(str(job_dir), force_cpu=force_cpu)
            _as_list(metrics.get("executed")).append("inpaint")
            metrics["inpaint"] = {
                "status": "ok",
                "force_cpu": force_cpu,
                "output": _safe_str(output_path),
            }
        except Exception as exc:
            LOGGER.warning("inpaint 步骤执行失败, 继续主流程: %s", exc)
            metrics["inpaint"] = {
                "status": "error",
                "force_cpu": force_cpu,
                "error": str(exc),
            }

    if "vocal_separate" in enabled:
        force_cpu = bool(config.get("force_cpu_vocal_separate", False))
        model = _safe_str(config.get("vocal_separate_model"), "htdemucs")
        try:
            vocal_module = importlib.import_module("enhance.vocal_separate")
            vocal_func = getattr(vocal_module, "separate_vocals")
            vocal_path, accompaniment_path = vocal_func(
                str(job_dir),
                force_cpu=force_cpu,
                model=model,
            )
            _as_list(metrics.get("executed")).append("vocal_separate")
            metrics["vocal_separate"] = {
                "status": "ok",
                "force_cpu": force_cpu,
                "model": model,
                "vocal_track": _safe_str(vocal_path),
                "accompaniment_track": _safe_str(accompaniment_path),
            }
        except Exception as exc:
            LOGGER.warning("vocal_separate 步骤执行失败, 继续主流程: %s", exc)
            metrics["vocal_separate"] = {
                "status": "error",
                "force_cpu": force_cpu,
                "model": model,
                "error": str(exc),
            }

    return metrics


def _extract_sync_strategy(manifest: dict[str, object]) -> tuple[str, float]:
    production = _as_dict(manifest.get("production"))
    sync_strategy = _as_dict(production.get("sync_strategy"))
    method = _safe_str(sync_strategy.get("method"), "none").strip().lower() or "none"
    factor = _safe_float(sync_strategy.get("factor"), 1.0)
    return method, factor


def _prepare_synced_audio(
    tts_audio_path: str,
    sync_method: str,
    sync_factor: float,
    job_dir: Path,
) -> str:
    if sync_method == "rewrite":
        raise ProduceError(
            "E_PRODUCE_SYNC_REWRITE_REQUIRED",
            "sync_strategy.method=rewrite 应在上游处理，produce 不允许继续",
        )

    if sync_method == "none":
        LOGGER.info("sync strategy=none")
        return tts_audio_path

    if sync_method == "atempo":
        if math.isclose(sync_factor, 1.0, rel_tol=1e-9):
            LOGGER.info("sync strategy=atempo, factor≈1.0，跳过调整")
            return tts_audio_path
        if sync_factor <= 0:
            raise ProduceError(
                "E_PRODUCE_SYNC_FACTOR_INVALID",
                f"atempo factor 必须大于 0，当前={sync_factor}",
            )

        adjusted_audio = str((job_dir / "tts_adjusted.wav").resolve())
        LOGGER.info("sync strategy=atempo factor=%.6f", sync_factor)
        return adjust_atempo(tts_audio_path, adjusted_audio, sync_factor)

    raise ProduceError(
        "E_PRODUCE_SYNC_METHOD_INVALID", f"未知 sync strategy: {sync_method}"
    )


def _resolve_optional_media_path(
    path_text: str,
    job_dir: Path,
    field_name: str,
) -> str | None:
    raw = path_text.strip()
    if not raw:
        return None

    try:
        resolved = _resolve_file(raw, job_dir)
        return _validate_existing_file(resolved, field_name)
    except ProduceError:
        LOGGER.warning("跳过 %s: 文件不存在或不可用 path=%s", field_name, raw)
        return None


def _count_valid_bumpers(artifacts: dict[str, object], job_dir: Path) -> int:
    count = 0
    intro = _resolve_optional_media_path(
        _safe_str(artifacts.get("bumper_intro")),
        job_dir,
        "artifacts.bumper_intro",
    )
    outro = _resolve_optional_media_path(
        _safe_str(artifacts.get("bumper_outro")),
        job_dir,
        "artifacts.bumper_outro",
    )
    if intro:
        count += 1
    if outro:
        count += 1

    inserts = _as_list(artifacts.get("bumper_inserts"))
    for idx, raw in enumerate(inserts, start=1):
        if isinstance(raw, str):
            path_text = raw
        else:
            path_text = _safe_str(_as_dict(raw).get("path"))
        insert_path = _resolve_optional_media_path(
            path_text, job_dir, f"artifacts.bumper_inserts[{idx}]"
        )
        if insert_path:
            count += 1
    return count


def _apply_logo_replace(
    video_path: str,
    artifacts: dict[str, object],
    job_dir: Path,
) -> str:
    logo_replace = _as_dict(artifacts.get("logo_replace"))
    if not logo_replace:
        LOGGER.info("logo replace 未配置，跳过")
        return video_path

    overlay_path_text = _safe_str(logo_replace.get("overlay_path")).strip()
    if not overlay_path_text:
        LOGGER.info("logo replace overlay_path 为空，跳过")
        return video_path

    x = _safe_int(logo_replace.get("x"), 0)
    y = _safe_int(logo_replace.get("y"), 0)
    width = max(0, _safe_int(logo_replace.get("width"), 0))
    height = max(0, _safe_int(logo_replace.get("height"), 0))

    overlay_path = _validate_existing_file(
        _resolve_file(overlay_path_text, job_dir),
        "artifacts.logo_replace.overlay_path",
    )
    duration_s = _safe_float(get_media_info(video_path).get("duration_s"), 0.0)
    if duration_s <= 0:
        raise ProduceError("E_PRODUCE_LOGO_DURATION", "logo replace: 视频时长无效")

    output = str((job_dir / "video_logo_replaced.mp4").resolve())
    LOGGER.info(
        "应用 logo replace x=%d y=%d width=%d height=%d",
        x,
        y,
        width,
        height,
    )
    return overlay_image(
        video_path=video_path,
        image_path=overlay_path,
        output_path=output,
        x=x,
        y=y,
        start_s=0.0,
        end_s=duration_s,
    )


def _apply_watermark(
    video_path: str,
    manifest: dict[str, object],
    job_dir: Path,
) -> str:
    production = _as_dict(manifest.get("production"))
    watermark = _as_dict(production.get("watermark"))
    if not watermark:
        LOGGER.info("watermark 未配置，跳过")
        return video_path

    text = _safe_str(watermark.get("text")).strip()
    if not text:
        LOGGER.info("watermark.text 为空，跳过")
        return video_path

    position = _safe_str(watermark.get("position"), "top-right").strip() or "top-right"
    opacity = _safe_float(watermark.get("opacity"), 0.7)
    size_pct = _safe_float(watermark.get("size_pct"), 3.0)
    margin_pct = _safe_float(watermark.get("margin_pct"), 2.0)

    output = str((job_dir / "video_watermarked.mp4").resolve())
    LOGGER.info(
        "应用 watermark position=%s opacity=%.3f size_pct=%.3f margin_pct=%.3f",
        position,
        opacity,
        size_pct,
        margin_pct,
    )
    return add_watermark(
        video_path=video_path,
        output_path=output,
        text=text,
        position=position,
        opacity=opacity,
        size_pct=size_pct,
        margin_pct=margin_pct,
    )


def _split_video(
    video_path: str, split_points_s: list[float], job_dir: Path
) -> list[str]:
    try:
        return _split_video_fn(video_path, split_points_s, job_dir)
    except ValueError as exc:
        raise ProduceError("E_PRODUCE_BUMPER_SPLIT_DURATION", str(exc)) from exc


def _concat_with_bumpers(
    main_video: str,
    artifacts: dict[str, object],
    manifest: dict[str, object],
    job_dir: Path,
) -> str:
    intro = _resolve_optional_media_path(
        _safe_str(artifacts.get("bumper_intro")),
        job_dir,
        "artifacts.bumper_intro",
    )
    outro = _resolve_optional_media_path(
        _safe_str(artifacts.get("bumper_outro")),
        job_dir,
        "artifacts.bumper_outro",
    )

    insert_items: list[tuple[float, str]] = []
    inserts = _as_list(artifacts.get("bumper_inserts"))
    production = _as_dict(manifest.get("production"))
    creative_inserts_cfg = _as_list(production.get("creative_inserts"))
    for idx, raw in enumerate(inserts):
        if isinstance(raw, str):
            insert_path = _resolve_optional_media_path(
                raw, job_dir, f"artifacts.bumper_inserts[{idx}]"
            )
            cfg = (
                _as_dict(creative_inserts_cfg[idx])
                if idx < len(creative_inserts_cfg)
                else {}
            )
            timestamp_s = max(0.0, _safe_float(cfg.get("timestamp_s"), 0.0))
        else:
            insert = _as_dict(raw)
            insert_path = _resolve_optional_media_path(
                _safe_str(insert.get("path")),
                job_dir,
                f"artifacts.bumper_inserts[{idx}].path",
            )
            timestamp_s = max(0.0, _safe_float(insert.get("timestamp_s"), 0.0))
        if not insert_path:
            continue
        insert_items.append((timestamp_s, insert_path))

    insert_items.sort(key=lambda x: x[0])
    if not intro and not outro and not insert_items:
        LOGGER.info("无 bumper 配置，跳过拼接")
        return main_video

    if not insert_items:
        video_list: list[str] = []
        if intro:
            video_list.append(intro)
        video_list.append(main_video)
        if outro:
            video_list.append(outro)
        if len(video_list) <= 1:
            return main_video

        output = str((job_dir / "video_with_bumpers.mp4").resolve())
        LOGGER.info("拼接 bumper (intro/outro) count=%d", len(video_list) - 1)
        for i, vp in enumerate(video_list):
            LOGGER.info("  concat_list[%d]: %s", i, Path(vp).name)
        return crossfade_concat(video_list, output, fade_duration_s=0.5)

    split_points = [item[0] for item in insert_items]
    LOGGER.info("split_points=%s", split_points)
    segments = _split_video(main_video, split_points, job_dir)
    for i, seg in enumerate(segments):
        info = get_media_info(seg)
        LOGGER.info(
            "  segment[%d]: %s v_dur=%.3fs a_dur=%.3fs fmt_dur=%.3fs",
            i,
            Path(seg).name,
            float(info.get("video_duration_s", 0)),
            float(info.get("audio_duration_s", 0)),
            float(info.get("duration_s", 0)),
        )

    video_list = []
    if intro:
        video_list.append(intro)

    segment_idx = 0
    for _, insert_path in insert_items:
        if segment_idx < len(segments):
            video_list.append(segments[segment_idx])
            segment_idx += 1
        video_list.append(insert_path)

    while segment_idx < len(segments):
        video_list.append(segments[segment_idx])
        segment_idx += 1

    if outro:
        video_list.append(outro)

    if len(video_list) <= 1:
        return main_video

    output = str((job_dir / "video_with_bumpers.mp4").resolve())
    LOGGER.info(
        "拼接 bumper(含 inserts) main_segments=%d inserts=%d total_inputs=%d",
        len(segments),
        len(insert_items),
        len(video_list),
    )
    for i, vp in enumerate(video_list):
        LOGGER.info("  concat_list[%d]: %s", i, Path(vp).name)
    return crossfade_concat(video_list, output, fade_duration_s=0.5)


def _apply_loudness_normalization(
    video_path: str,
    job_dir: Path,
    config: dict[str, object],
) -> str:
    extracted_audio = str((job_dir / "produce_audio_raw.wav").resolve())
    normalized_audio = str((job_dir / "produce_audio_normalized.wav").resolve())
    normalized_video = str((job_dir / "video_normalized.mp4").resolve())

    input_info = get_media_info(video_path)
    LOGGER.info(
        "loudness_norm input: %s v_dur=%.3fs a_dur=%.3fs fmt_dur=%.3fs",
        Path(video_path).name,
        float(input_info.get("video_duration_s", 0)),
        float(input_info.get("audio_duration_s", 0)),
        float(input_info.get("duration_s", 0)),
    )

    profile_name = _safe_str(config.get("loudness_profile"), "youtube").strip().lower()
    profiles = _as_dict(config.get("loudness_profiles"))
    profile_cfg = _as_dict(profiles.get(profile_name))
    if not profile_cfg:
        profile_cfg = _as_dict(profiles.get("youtube"))
    target_lufs = _safe_float(profile_cfg.get("target_lufs"), -14.0)

    _ = extract_audio(video_path, extracted_audio, format="wav")
    _ = normalize_loudness(
        extracted_audio,
        normalized_audio,
        target_lufs=target_lufs,
    )
    _ = replace_audio(video_path, normalized_audio, normalized_video)

    output_info = get_media_info(normalized_video)
    LOGGER.info(
        "loudness_norm output: %s v_dur=%.3fs a_dur=%.3fs fmt_dur=%.3fs",
        Path(normalized_video).name,
        float(output_info.get("video_duration_s", 0)),
        float(output_info.get("audio_duration_s", 0)),
        float(output_info.get("duration_s", 0)),
    )
    return normalized_video


def _should_use_moviepy(
    card_overlays: list[dict[str, object]],
    chart_overlays: list[dict[str, object]],
) -> bool:
    _ = card_overlays
    return bool(chart_overlays)


def _build_multi_overlay_filter(
    card_overlays: list[dict[str, object]],
) -> tuple[str, list[str]]:
    if not card_overlays:
        return "", []

    filter_parts: list[str] = []
    input_files: list[str] = []
    current_label = "0:v"

    for idx, card in enumerate(card_overlays, start=1):
        card_path = _safe_str(card.get("card_path"))
        input_files.append(card_path)

        x = _safe_int(card.get("x"), 0)
        y = _safe_int(card.get("y"), 0)
        width = _safe_int(card.get("width"), 0)
        height = _safe_int(card.get("height"), 0)
        start_s = _safe_float(card.get("timestamp_s"), 0.0)
        duration_s = _safe_float(card.get("duration_s"), 0.0)
        end_s = start_s + duration_s

        input_label = f"{idx}:v"
        overlay_label = f"ov{idx}"
        out_label = "v" if idx == len(card_overlays) else f"tmp{idx}"

        if width > 0 and height > 0:
            filter_parts.append(
                f"[{input_label}]scale={width}:{height}[{overlay_label}]"
            )
            card_label = overlay_label
        else:
            card_label = input_label

        filter_parts.append(
            f"[{current_label}][{card_label}]"
            f"overlay={x}:{y}:enable='between(t,{start_s:.6f},{end_s:.6f})'[{out_label}]"
        )
        current_label = out_label

    return ";".join(filter_parts), input_files


def _overlay_cards_ffmpeg(
    source_video: str,
    card_overlays: list[dict[str, object]],
    output_video: str,
    video_codec: str,
) -> str:
    if not card_overlays:
        return source_video

    out_path = _ensure_parent(output_video)
    filter_complex, inputs = _build_multi_overlay_filter(card_overlays)

    args: list[str] = [FFMPEG_BIN, "-y", "-i", source_video]
    for f in inputs:
        args.extend(["-i", f])

    args.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:v",
            video_codec,
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            str(out_path),
        ]
    )

    try:
        _ffmpeg_run(
            args, f"批量叠加卡片 count={len(card_overlays)} codec={video_codec}"
        )
    except FFmpegError:
        if video_codec != "libx264":
            LOGGER.warning("GPU 编码失败, 回退 libx264: codec=%s", video_codec)
            fallback = list(args)
            idx = fallback.index("-c:v") + 1
            fallback[idx] = "libx264"
            _ffmpeg_run(
                fallback, f"批量叠加卡片回退 libx264 count={len(card_overlays)}"
            )
        else:
            raise
    return str(out_path)


def _import_moviepy() -> tuple[Any, Any, Any, Any]:
    try:
        module = importlib.import_module("moviepy.editor")
        return (
            module.VideoFileClip,
            module.AudioFileClip,
            module.ImageClip,
            module.CompositeVideoClip,
        )
    except ImportError:
        module = importlib.import_module("moviepy")
        return (
            getattr(module, "VideoFileClip"),
            getattr(module, "AudioFileClip"),
            getattr(module, "ImageClip"),
            getattr(module, "CompositeVideoClip"),
        )


def _set_clip_start(clip: Any, start_s: float) -> Any:
    if hasattr(clip, "with_start"):
        return clip.with_start(start_s)
    return clip.set_start(start_s)


def _set_clip_duration(clip: Any, duration_s: float) -> Any:
    if hasattr(clip, "with_duration"):
        return clip.with_duration(duration_s)
    return clip.set_duration(duration_s)


def _set_clip_position(clip: Any, position: tuple[int, int] | tuple[str, str]) -> Any:
    if hasattr(clip, "with_position"):
        return clip.with_position(position)
    return clip.set_position(position)


def _set_clip_audio(clip: Any, audio_clip: Any) -> Any:
    if hasattr(clip, "with_audio"):
        return clip.with_audio(audio_clip)
    return clip.set_audio(audio_clip)


def _remove_clip_audio(clip: Any) -> Any:
    if hasattr(clip, "without_audio"):
        return clip.without_audio()
    return clip.set_audio(None)


def _resize_clip(clip: Any, width: int, height: int) -> Any:
    if width <= 0 or height <= 0:
        return clip
    if hasattr(clip, "resized"):
        try:
            return clip.resized(new_size=(width, height))
        except TypeError:
            return clip.resized((width, height))
    return clip.resize(newsize=(width, height))


def _subclip_to_duration(clip: Any, duration_s: float) -> Any:
    if duration_s <= 0:
        return clip
    if hasattr(clip, "subclipped"):
        return clip.subclipped(0, duration_s)
    return clip.subclip(0, duration_s)


def _resolve_chart_position(
    chart_overlay: dict[str, object],
    video_width: int,
    video_height: int,
) -> tuple[int, int] | tuple[str, str]:
    x = _safe_int(chart_overlay.get("x"), -1)
    y = _safe_int(chart_overlay.get("y"), -1)
    if x >= 0 and y >= 0:
        return (x, y)

    width = _safe_int(chart_overlay.get("width"), 0)
    height = _safe_int(chart_overlay.get("height"), 0)
    margin = 40
    fallback_w = width if width > 0 else 640
    fallback_h = height if height > 0 else 360
    calc_x = max(0, video_width - fallback_w - margin)
    calc_y = max(0, min(margin, video_height - fallback_h - margin))
    return (calc_x, calc_y)


def _render_with_moviepy(
    video_path: str,
    audio_path: str,
    card_overlays: list[dict[str, object]],
    chart_overlays: list[dict[str, object]],
    output_path: str,
) -> str:
    out_path = _ensure_parent(output_path)
    try:
        VideoFileClip, AudioFileClip, ImageClip, CompositeVideoClip = _import_moviepy()
    except ImportError as exc:
        raise ProduceError(
            "E_DEP_MOVIEPY_MISSING", "chart overlays 存在但 moviepy 未安装"
        ) from exc

    closeables: list[Any] = []
    composite_clip: Any = None
    try:
        base_clip = VideoFileClip(video_path)
        closeables.append(base_clip)
        video_width = int(_safe_int(getattr(base_clip, "w", 0), 1920))
        video_height = int(_safe_int(getattr(base_clip, "h", 0), 1080))
        fps = _safe_float(getattr(base_clip, "fps", 30.0), 30.0)
        if fps <= 0:
            fps = 30.0

        layers: list[Any] = [base_clip]

        for overlay in card_overlays:
            card_path = _safe_str(overlay.get("card_path"))
            start_s = _safe_float(overlay.get("timestamp_s"), 0.0)
            duration_s = _safe_float(overlay.get("duration_s"), 0.0)
            if duration_s <= 0:
                continue

            x = _safe_int(overlay.get("x"), 0)
            y = _safe_int(overlay.get("y"), 0)
            width = _safe_int(overlay.get("width"), 0)
            height = _safe_int(overlay.get("height"), 0)

            image_clip = ImageClip(card_path)
            closeables.append(image_clip)
            image_clip = _resize_clip(image_clip, width, height)
            image_clip = _set_clip_start(image_clip, start_s)
            image_clip = _set_clip_duration(image_clip, duration_s)
            image_clip = _set_clip_position(image_clip, (x, y))
            layers.append(image_clip)

        for overlay in chart_overlays:
            chart_path = _safe_str(overlay.get("chart_path"))
            start_s = _safe_float(overlay.get("timestamp_s"), 0.0)
            duration_s = _safe_float(overlay.get("duration_s"), 0.0)
            if duration_s <= 0:
                continue

            width = _safe_int(overlay.get("width"), 0)
            height = _safe_int(overlay.get("height"), 0)
            chart_clip = VideoFileClip(chart_path)
            closeables.append(chart_clip)
            chart_clip = _remove_clip_audio(chart_clip)

            raw_duration = _safe_float(getattr(chart_clip, "duration", 0.0), 0.0)
            use_duration = duration_s
            if raw_duration > 0:
                use_duration = min(duration_s, raw_duration)
                chart_clip = _subclip_to_duration(chart_clip, use_duration)

            chart_clip = _resize_clip(chart_clip, width, height)
            chart_clip = _set_clip_start(chart_clip, start_s)
            chart_clip = _set_clip_duration(chart_clip, use_duration)
            chart_clip = _set_clip_position(
                chart_clip,
                _resolve_chart_position(overlay, video_width, video_height),
            )
            layers.append(chart_clip)

        composite_clip = CompositeVideoClip(layers, size=(video_width, video_height))
        audio_clip = AudioFileClip(audio_path)
        closeables.append(audio_clip)
        composite_clip = _set_clip_audio(composite_clip, audio_clip)

        LOGGER.info(
            "MoviePy 合成 cards=%d charts=%d",
            len(card_overlays),
            len(chart_overlays),
        )
        composite_clip.write_videofile(
            str(out_path),
            codec="libx264",
            audio_codec="aac",
            fps=float(fps),
            preset="medium",
            threads=max(1, os.cpu_count() or 1),
            logger=None,
        )
        return str(out_path)
    finally:
        if composite_clip is not None:
            try:
                composite_clip.close()
            except Exception:
                LOGGER.debug("moviepy close composite failed", exc_info=True)
        for clip in reversed(closeables):
            try:
                clip.close()
            except Exception:
                LOGGER.debug("moviepy close clip failed", exc_info=True)


def _render_creative_only(
    video_path: str,
    card_overlays: list[dict[str, object]],
    chart_overlays: list[dict[str, object]],
    job_dir: Path,
    video_codec: str,
) -> str:
    current = video_path
    if card_overlays:
        current = _overlay_cards_ffmpeg(
            source_video=current,
            card_overlays=card_overlays,
            output_video=str((job_dir / "video_with_cards.mp4").resolve()),
            video_codec=video_codec,
        )
    if chart_overlays:
        try:
            VideoFileClip, AudioFileClip, ImageClip, CompositeVideoClip = (
                _import_moviepy()
            )
        except ImportError as exc:
            raise ProduceError(
                "E_DEP_MOVIEPY_MISSING", "chart overlays 存在但 moviepy 未安装"
            ) from exc
        closeables: list[Any] = []
        composite_clip: Any = None
        try:
            base_clip = VideoFileClip(current)
            closeables.append(base_clip)
            video_width = int(_safe_int(getattr(base_clip, "w", 0), 1920))
            video_height = int(_safe_int(getattr(base_clip, "h", 0), 1080))
            fps = _safe_float(getattr(base_clip, "fps", 30.0), 30.0)
            if fps <= 0:
                fps = 30.0
            layers: list[Any] = [base_clip]
            for overlay in chart_overlays:
                chart_path = _safe_str(overlay.get("chart_path"))
                start_s = _safe_float(overlay.get("timestamp_s"), 0.0)
                duration_s = _safe_float(overlay.get("duration_s"), 0.0)
                if duration_s <= 0:
                    continue
                width = _safe_int(overlay.get("width"), 0)
                height = _safe_int(overlay.get("height"), 0)
                chart_clip = VideoFileClip(chart_path)
                closeables.append(chart_clip)
                chart_clip = _remove_clip_audio(chart_clip)
                raw_duration = _safe_float(getattr(chart_clip, "duration", 0.0), 0.0)
                use_duration = duration_s
                if raw_duration > 0:
                    use_duration = min(duration_s, raw_duration)
                    chart_clip = _subclip_to_duration(chart_clip, use_duration)
                chart_clip = _resize_clip(chart_clip, width, height)
                chart_clip = _set_clip_start(chart_clip, start_s)
                chart_clip = _set_clip_duration(chart_clip, use_duration)
                chart_clip = _set_clip_position(
                    chart_clip,
                    _resolve_chart_position(overlay, video_width, video_height),
                )
                layers.append(chart_clip)
            composite_clip = CompositeVideoClip(
                layers, size=(video_width, video_height)
            )
            out_path = str((job_dir / "output_creative.mp4").resolve())
            LOGGER.info("MoviePy 创意合成 charts=%d", len(chart_overlays))
            composite_clip.write_videofile(
                out_path,
                codec="libx264",
                audio_codec="aac",
                fps=float(fps),
                preset="medium",
                threads=max(1, os.cpu_count() or 1),
                logger=None,
            )
            current = out_path
        finally:
            if composite_clip is not None:
                try:
                    composite_clip.close()
                except Exception:
                    LOGGER.debug("moviepy close composite failed", exc_info=True)
            for clip in reversed(closeables):
                try:
                    clip.close()
                except Exception:
                    LOGGER.debug("moviepy close clip failed", exc_info=True)
    LOGGER.info("创意-only 渲染完成, 保留原声")
    return current


def _render_ffmpeg_only(
    cfr_video_path: str,
    synced_audio_path: str,
    card_overlays: list[dict[str, object]],
    job_dir: Path,
    video_codec: str,
) -> str:
    output_video = str((job_dir / "output_ffmpeg.mp4").resolve())
    if not card_overlays:
        _ = replace_audio(cfr_video_path, synced_audio_path, output_video)
        return output_video

    out_path = _ensure_parent(output_video)
    filter_complex, inputs = _build_multi_overlay_filter(card_overlays)

    args: list[str] = [FFMPEG_BIN, "-y", "-i", cfr_video_path]
    for item in inputs:
        args.extend(["-i", item])
    args.extend(["-i", synced_audio_path])

    audio_input_index = len(inputs) + 1
    args.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            f"{audio_input_index}:a:0",
            "-shortest",
            "-c:v",
            video_codec,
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
            str(out_path),
        ]
    )
    try:
        _ffmpeg_run(
            args,
            f"FFmpeg 渲染+替换音频 cards={len(card_overlays)} codec={video_codec}",
        )
    except FFmpegError:
        if video_codec != "libx264":
            LOGGER.warning("GPU 编码失败, 回退 libx264: codec=%s", video_codec)
            fallback = list(args)
            idx = fallback.index("-c:v") + 1
            fallback[idx] = "libx264"
            _ffmpeg_run(
                fallback,
                f"FFmpeg 渲染+替换音频回退 libx264 cards={len(card_overlays)}",
            )
        else:
            raise
    return output_video


def _render_moviepy_if_needed(
    cfr_video_path: str,
    synced_audio_path: str,
    card_overlays: list[dict[str, object]],
    chart_overlays: list[dict[str, object]],
    job_dir: Path,
) -> str:
    return _render_with_moviepy(
        video_path=cfr_video_path,
        audio_path=synced_audio_path,
        card_overlays=card_overlays,
        chart_overlays=chart_overlays,
        output_path=str((job_dir / "output_moviepy.mp4").resolve()),
    )


def _gate_4_check_output_exists(gate: Any, output_video: str) -> None:
    p = Path(output_video)
    ok = p.exists() and p.is_file() and p.stat().st_size > 0
    _ = gate.check(ok, "gate_4.1_output", f"exists={ok} path={output_video}")
    if not ok:
        raise ProduceError(
            "E_GATE4_OUTPUT_EMPTY", f"输出文件不存在或为空: {output_video}"
        )


def _gate_4_check_duration(
    gate: Any,
    output_video: str,
    expected_duration_s: float,
) -> dict[str, float]:
    info = get_media_info(output_video)
    actual_duration_s = _safe_float(info.get("duration_s"), 0.0)

    if expected_duration_s <= 0:
        diff_pct = 0.0
        ok = actual_duration_s > 0
    else:
        diff_pct = abs(actual_duration_s - expected_duration_s) / expected_duration_s
        ok = diff_pct <= 0.02

    message = (
        f"expected={expected_duration_s:.3f}s actual={actual_duration_s:.3f}s "
        f"diff_pct={diff_pct:.6f} limit=0.020000"
    )
    _ = gate.check(ok, "gate_4.2_duration", message)
    if not ok:
        raise ProduceError("E_GATE4_DURATION", f"Gate 4.2 未通过: {message}")

    return {
        "expected_duration_s": round(expected_duration_s, 3),
        "actual_duration_s": round(actual_duration_s, 3),
        "diff_pct": round(diff_pct, 6),
    }


def _gate_4_clipping_and_fix(
    gate: Any,
    config: dict[str, object],
    output_video: str,
    job_dir: Path,
) -> tuple[str, dict[str, object]]:
    gate_cfg = _as_dict(_as_dict(config.get("gates")).get("gate_4"))
    threshold_db = _safe_float(gate_cfg.get("clipping_threshold_db"), -0.5)
    auto_fix = bool(gate_cfg.get("auto_fix_clipping", True))

    clipping = detect_clipping(output_video, threshold_db=threshold_db)

    metrics: dict[str, object] = {
        "clipping_detected": clipping,
        "clipping_threshold_db": threshold_db,
        "auto_fix_clipping": auto_fix,
    }

    if not clipping:
        _ = gate.check(True, "gate_4.3_clipping", "未检测到削波")
        return output_video, metrics

    if not auto_fix:
        _ = gate.check(
            False, "gate_4.3_clipping", "检测到削波且 auto_fix_clipping=false"
        )
        raise ProduceError("E_GATE4_CLIPPING", "检测到削波且未启用自动修复")

    gate.warn("gate_4.3_clipping", "检测到削波，执行自动修复")
    output_audio = str((job_dir / "produce_output_audio.wav").resolve())
    _ = extract_audio(output_video, output_audio, format="wav")
    fixed_audio = str((job_dir / "produce_output_audio_fixed.wav").resolve())
    _ = fix_clipping(output_audio, fixed_audio, target_db=-1.5)

    fixed_video = str((job_dir / "output_clipping_fixed.mp4").resolve())
    _ = replace_audio(output_video, fixed_audio, fixed_video)

    clipping_after = detect_clipping(fixed_video, threshold_db=threshold_db)
    metrics["clipping_after_fix"] = clipping_after

    _ = gate.check(
        not clipping_after,
        "gate_4.3_clipping_fix",
        f"修复后 clipping={clipping_after}",
    )
    if clipping_after:
        raise ProduceError("E_GATE4_CLIPPING_FIX", "削波自动修复后仍检测到削波")

    return fixed_video, metrics


def _gate_4_check_audio_track(gate: Any, output_video: str) -> dict[str, object]:
    info = get_media_info(output_video)
    has_audio = bool(info.get("has_audio", False))
    _ = gate.check(has_audio, "gate_4.4_audio", f"has_audio={has_audio}")
    if not has_audio:
        raise ProduceError("E_GATE4_AUDIO_MISSING", "输出视频缺少音轨")
    return {"has_audio": has_audio}


def _copy_to_output(
    config: dict[str, object],
    job_id: str,
    output_video: str,
) -> str:
    output_dir_text = _safe_str(_as_dict(config.get("paths")).get("output"))
    if not output_dir_text:
        raise ProduceError("E_PRODUCE_OUTPUT_DIR", "config.paths.output 缺失")

    output_dir = Path(output_dir_text).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / f"{job_id}_final.mp4"
    _ = shutil.copy2(output_video, final_path)
    return str(final_path)


def run_produce(job_dir: str) -> dict[str, object]:
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    if not resolved_job_dir.exists() or not resolved_job_dir.is_dir():
        raise ProduceError("E_PRODUCE_JOB_DIR", f"job_dir 不存在: {resolved_job_dir}")

    job = JobManifest(str(resolved_job_dir))
    gate = Gate("gate_4", job)
    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None
    substep_timing: dict[str, float] = {}

    try:
        manifest = job.load()
        stages = _as_dict(manifest.get("stages"))
        produce_stage = _as_dict(stages.get("produce"))
        if _safe_str(produce_stage.get("status")) == "done":
            # Fingerprint check: skip only if upstream unchanged
            try:
                fp_match, _, _ = check_fingerprint(str(resolved_job_dir), "produce")
            except Exception:
                LOGGER.debug(
                    "fingerprint check failed, treating as changed", exc_info=True
                )
                fp_match = False
            if fp_match:
                existing_output = _safe_str(
                    _as_dict(manifest.get("artifacts")).get("output_path")
                )
                LOGGER.info("produce 已完成且指纹一致, 跳过: %s", existing_output)
                return {
                    "status": "skipped",
                    "job_dir": str(resolved_job_dir),
                    "output_path": existing_output,
                    "reason": "stage_done",
                }
            LOGGER.info("produce 已完成但上游指纹变更, 强制重新执行")

        _ = job.update_stage("produce", "running")
        manifest = job.load()
        config = _get_config(manifest)

        step_start = time.monotonic()
        enhance_step_metrics = _run_optional_enhance_steps(config, resolved_job_dir)
        substep_timing["enhance_steps_s"] = round(time.monotonic() - step_start, 3)
        if _as_list(enhance_step_metrics.get("enabled")):
            _ = job.update_field(
                "gates.metrics.enhance_execution", enhance_step_metrics
            )
            manifest = job.load()

        artifacts = _as_dict(manifest.get("artifacts"))

        tts_audio_raw = _safe_str(artifacts.get("tts_audio_path")).strip()
        source_video = _pick_source_video_path(artifacts, resolved_job_dir, config)

        # 创意-only 模式: 无 TTS 音频时保留原声
        tts_audio: str | None = None
        creative_only = not tts_audio_raw
        if tts_audio_raw:
            tts_audio = _validate_existing_file(
                _resolve_file(tts_audio_raw, resolved_job_dir),
                "artifacts.tts_audio_path",
            )
        else:
            LOGGER.info("无 tts_audio_path, 进入创意-only 模式, 保留原声")

        card_overlays = _normalize_card_overlays(
            _as_list(artifacts.get("card_overlays")),
            resolved_job_dir,
        )
        chart_overlays = _normalize_chart_overlays(
            _as_list(artifacts.get("chart_overlays")),
            resolved_job_dir,
        )

        cfr_video = str((resolved_job_dir / "video_cfr.mp4").resolve())
        step_start = time.monotonic()
        _ = vfr_to_cfr(source_video, cfr_video, target_fps=30.0)
        substep_timing["vfr_to_cfr_s"] = round(time.monotonic() - step_start, 3)

        step_start = time.monotonic()
        logo_video = _apply_logo_replace(cfr_video, artifacts, resolved_job_dir)
        substep_timing["logo_replace_s"] = round(time.monotonic() - step_start, 3)

        step_start = time.monotonic()
        watermark_video = _apply_watermark(logo_video, manifest, resolved_job_dir)
        substep_timing["watermark_s"] = round(time.monotonic() - step_start, 3)

        step_start = time.monotonic()
        bumper_video = _concat_with_bumpers(
            watermark_video, artifacts, manifest, resolved_job_dir
        )
        substep_timing["bumpers_concat_s"] = round(time.monotonic() - step_start, 3)

        synced_audio: str | None = None
        sync_method = "none"
        sync_factor = 1.0
        if tts_audio is not None:
            sync_method, sync_factor = _extract_sync_strategy(manifest)
            step_start = time.monotonic()
            synced_audio = _prepare_synced_audio(
                tts_audio_path=tts_audio,
                sync_method=sync_method,
                sync_factor=sync_factor,
                job_dir=resolved_job_dir,
            )
            substep_timing["audio_sync_s"] = round(time.monotonic() - step_start, 3)

        use_moviepy = _should_use_moviepy(card_overlays, chart_overlays)
        engine = "moviepy" if use_moviepy else "ffmpeg"
        video_codec = _select_h264_encoder(config)
        LOGGER.info(
            "渲染引擎=%s cards=%d charts=%d creative_only=%s codec=%s",
            engine,
            len(card_overlays),
            len(chart_overlays),
            creative_only,
            video_codec,
        )

        step_start = time.monotonic()
        if synced_audio is None:
            rendered_video = _render_creative_only(
                video_path=bumper_video,
                card_overlays=card_overlays,
                chart_overlays=chart_overlays,
                job_dir=resolved_job_dir,
                video_codec=video_codec,
            )
        elif use_moviepy:
            rendered_video = _render_moviepy_if_needed(
                cfr_video_path=bumper_video,
                synced_audio_path=synced_audio,
                card_overlays=card_overlays,
                chart_overlays=chart_overlays,
                job_dir=resolved_job_dir,
            )
        else:
            rendered_video = _render_ffmpeg_only(
                cfr_video_path=bumper_video,
                synced_audio_path=synced_audio,
                card_overlays=card_overlays,
                job_dir=resolved_job_dir,
                video_codec=video_codec,
            )
        substep_timing["render_s"] = round(time.monotonic() - step_start, 3)

        step_start = time.monotonic()
        normalized_video = _apply_loudness_normalization(
            rendered_video,
            resolved_job_dir,
            config,
        )
        substep_timing["loudness_norm_s"] = round(time.monotonic() - step_start, 3)

        _gate_4_check_output_exists(gate, normalized_video)

        bumper_count = _count_valid_bumpers(artifacts, resolved_job_dir)

        expected_duration_s = _safe_float(
            get_media_info(bumper_video).get("duration_s"),
            0.0,
        )
        if expected_duration_s <= 0 and synced_audio is not None:
            expected_duration_s = _safe_float(
                get_media_info(synced_audio).get("duration_s"), 0.0
            )

        step_start = time.monotonic()
        duration_metrics = _gate_4_check_duration(
            gate=gate,
            output_video=normalized_video,
            expected_duration_s=expected_duration_s,
        )
        substep_timing["gate_duration_s"] = round(time.monotonic() - step_start, 3)

        step_start = time.monotonic()
        clipped_video, clipping_metrics = _gate_4_clipping_and_fix(
            gate=gate,
            config=config,
            output_video=normalized_video,
            job_dir=resolved_job_dir,
        )
        substep_timing["gate_clipping_s"] = round(time.monotonic() - step_start, 3)

        step_start = time.monotonic()
        audio_metrics = _gate_4_check_audio_track(gate, clipped_video)
        substep_timing["gate_audio_track_s"] = round(time.monotonic() - step_start, 3)
        artifact_path = clipped_video

        job_id = _safe_str(manifest.get("job_id")).strip()
        if not job_id:
            raise ProduceError("E_PRODUCE_JOB_ID_MISSING", "manifest.job_id 缺失")

        step_start = time.monotonic()
        final_output = _copy_to_output(config, job_id, clipped_video)
        substep_timing["copy_output_s"] = round(time.monotonic() - step_start, 3)
        artifact_path = final_output

        gate4_metrics: dict[str, object] = {
            "engine": engine,
            "video_codec": video_codec,
            "cards_count": len(card_overlays),
            "charts_count": len(chart_overlays),
            "sync_method": sync_method,
            "sync_factor": round(sync_factor, 6),
            "logo_replaced": logo_video != cfr_video,
            "watermark_applied": watermark_video != logo_video,
            "bumpers_count": bumper_count,
            "loudness_normalized": True,
            "enhance_execution": enhance_step_metrics,
            "timing": substep_timing,
            **duration_metrics,
            **clipping_metrics,
            **audio_metrics,
        }
        _ = job.update_field("gates.metrics.gate_4_validation", gate4_metrics)
        _ = job.update_field("artifacts.output_path", final_output)
        _ = job.update_field("artifacts.produce_engine", engine)
        _ = job.update_field("production.sync_applied.method", sync_method)
        _ = job.update_field("production.sync_applied.factor", round(sync_factor, 6))

        _produce_fp = compute_stage_input_fingerprint(str(resolved_job_dir), "produce")
        store_fingerprint(str(resolved_job_dir), "produce", _produce_fp)

        _ = job.update_stage("produce", "done")
        return {
            "status": "ok",
            "job_dir": str(resolved_job_dir),
            "engine": engine,
            "output_path": final_output,
            "cards_count": len(card_overlays),
            "charts_count": len(chart_overlays),
            "sync_method": sync_method,
            "sync_factor": round(sync_factor, 6),
        }

    except Exception as exc:
        error_detail = str(exc)
        error_code = exc.code if isinstance(exc, ProduceError) else "E_PRODUCE_UNKNOWN"
        LOGGER.exception("produce 失败: %s", error_detail)
        try:
            _ = job.update_stage("produce", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 produce failed 状态失败")
        raise
    finally:
        duration_s = time.monotonic() - start_ts
        gate.record_metrics(
            duration_s=duration_s,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def _format_result(result: dict[str, object]) -> str:
    try:
        return json.dumps(result, ensure_ascii=False)
    except Exception:
        return str(result)


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory Produce Tool")
    _ = parser.add_argument("--job-dir", required=True)
    _ = parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    result = run_produce(cast(str, args.job_dir))
    LOGGER.info("produce 完成: %s", _format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
