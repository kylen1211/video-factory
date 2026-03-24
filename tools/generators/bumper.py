#!/usr/bin/env python3
"""Video Factory Bumper Tool — 片头/片尾/创意插入视频生成器.
Author: Jimi
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import argparse
import asyncio
import importlib
import logging
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol, cast

from tools.common import FFMPEG_BIN, JobManifest, run_ffmpeg
from tools.core.audio import amix_ducking
from tools.core.probe import get_media_info
from tools.core.encode import align_av_duration
from tools.ops.effects import (
    resize_and_crop_fill as _ops_resize_and_crop_fill,
    make_blur_keyframe_bg as _ops_make_blur_keyframe_bg,
    make_ken_burns_bg as _ops_make_ken_burns_bg,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

Position = tuple[int | str, int | str]

UNIFIED_FPS = 30
UNIFIED_CODEC = "libx264"
UNIFIED_AUDIO_CODEC = "aac"
UNIFIED_AUDIO_RATE = 48000
UNIFIED_PIX_FMT = "yuv420p"


class BumperError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class EdgeCommunicate(Protocol):
    async def save(self, output_path: str) -> None: ...


class EdgeTTSModule(Protocol):
    Communicate: Callable[[str, str], EdgeCommunicate]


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


def _as_text_lines(value: object) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        lines: list[str] = []
        for item in value:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    lines.append(cleaned)
        return lines
    return []


def _set_clip_start(clip: Any, start_s: float) -> Any:
    if hasattr(clip, "with_start"):
        return clip.with_start(start_s)
    return clip.set_start(start_s)


def _set_clip_duration(clip: Any, duration_s: float) -> Any:
    if hasattr(clip, "with_duration"):
        return clip.with_duration(duration_s)
    return clip.set_duration(duration_s)


def _set_clip_position(clip: Any, position: Position) -> Any:
    if hasattr(clip, "with_position"):
        return clip.with_position(position)
    return clip.set_position(position)


def _set_clip_audio(clip: Any, audio_clip: Any) -> Any:
    if hasattr(clip, "with_audio"):
        return clip.with_audio(audio_clip)
    return clip.set_audio(audio_clip)


def _resize_clip(clip: Any, size_or_factor: object) -> Any:
    if hasattr(clip, "resized"):
        try:
            return clip.resized(size_or_factor)
        except TypeError:
            try:
                if isinstance(size_or_factor, tuple):
                    return clip.resized(new_size=size_or_factor)
                return clip.resize(size_or_factor)
            except Exception:
                LOGGER.debug("resized 回退失败", exc_info=True)
                raise
    if isinstance(size_or_factor, tuple):
        return clip.resize(newsize=size_or_factor)
    return clip.resize(size_or_factor)


def _apply_fadein(clip: Any, duration_s: float, vfx_module: Any) -> Any:
    if duration_s <= 0:
        return clip
    if hasattr(clip, "crossfadein"):
        return clip.crossfadein(duration_s)

    if hasattr(vfx_module, "fadein") and hasattr(clip, "fx"):
        try:
            return clip.fx(vfx_module.fadein, duration_s)
        except Exception:
            LOGGER.debug("fadein(vfx.fadein) 应用失败，跳过", exc_info=True)

    if hasattr(vfx_module, "FadeIn") and hasattr(clip, "with_effects"):
        try:
            return clip.with_effects([vfx_module.FadeIn(duration_s)])
        except Exception:
            LOGGER.debug("fadein(vfx.FadeIn) 应用失败，跳过", exc_info=True)
    return clip


def _import_moviepy() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        editor = importlib.import_module("moviepy.editor")
        vfx = importlib.import_module("moviepy.video.fx.all")
        return (
            editor.ColorClip,
            editor.ImageClip,
            editor.TextClip,
            editor.CompositeVideoClip,
            editor.AudioClip,
            editor.AudioFileClip,
            vfx,
        )
    except ImportError:
        try:
            module = importlib.import_module("moviepy")
            vfx = importlib.import_module("moviepy.video.fx")
            return (
                getattr(module, "ColorClip"),
                getattr(module, "ImageClip"),
                getattr(module, "TextClip"),
                getattr(module, "CompositeVideoClip"),
                getattr(module, "AudioClip"),
                getattr(module, "AudioFileClip"),
                vfx,
            )
        except ImportError as exc:
            raise BumperError(
                "E_DEP_MOVIEPY_MISSING", "moviepy 未安装，无法生成 bumper"
            ) from exc


def _import_edge_tts() -> EdgeTTSModule:
    try:
        module = importlib.import_module("edge_tts")
        return cast(EdgeTTSModule, cast(object, module))
    except ImportError as exc:
        raise BumperError("E_DEP_EDGE_TTS_MISSING", "edge-tts 未安装") from exc


def _import_pillow() -> tuple[Any, Any]:
    try:
        image = importlib.import_module("PIL.Image")
        image_filter = importlib.import_module("PIL.ImageFilter")
        return image, image_filter
    except ImportError as exc:
        raise BumperError("E_DEP_PILLOW_MISSING", "Pillow 未安装") from exc


@lru_cache(maxsize=1)
def _find_font_path() -> str:
    font_candidates = (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    )
    for font_path in font_candidates:
        if Path(font_path).exists():
            return font_path
    LOGGER.warning("未找到中文字体，TextClip 将使用 moviepy 默认字体")
    return ""


def _hex_to_rgb(value: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    text = value.strip()
    if not text:
        return default
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return default
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except ValueError:
        return default


def _resolve_keyframe_path(
    source: str,
    screenshots: list[str],
    job_dir: Path,
) -> Path:
    src = source.strip()
    if not src:
        raise BumperError("E_BUMPER_KEYFRAME_SOURCE_EMPTY", "background.source 为空")

    direct = Path(src).expanduser()
    if direct.is_absolute() and direct.exists() and direct.is_file():
        return direct.resolve()

    rel = (job_dir / direct).resolve()
    if rel.exists() and rel.is_file():
        return rel

    source_name = Path(src).name
    source_stem = Path(source_name).stem
    for item in screenshots:
        cand = Path(item).expanduser()
        if not cand.is_absolute():
            cand = (job_dir / cand).resolve()
        if not cand.exists() or not cand.is_file():
            continue
        if cand.name == source_name or cand.stem == source_stem:
            return cand

    keyframes_dir = job_dir / "keyframes"
    for suffix in ("", ".jpg", ".jpeg", ".png", ".webp"):
        cand = (keyframes_dir / f"{src}{suffix}").resolve()
        if cand.exists() and cand.is_file():
            return cand

    raise BumperError(
        "E_BUMPER_KEYFRAME_NOT_FOUND",
        f"未找到关键帧: source={source}",
    )


def _save_temp_image(image: Any, temp_files: list[Path], prefix: str) -> Path:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False, prefix=prefix) as tf:
        temp_path = Path(tf.name).resolve()
    image.save(temp_path, format="PNG")
    temp_files.append(temp_path)
    return temp_path


def _escape_drawtext_text(text: str) -> str:
    escaped = text.replace("\\", r"\\")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace(",", r"\,")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace("%", r"\%")
    return escaped


def _alpha_expr(
    start_s: float, fade_in_s: float, end_s: float, fade_out_s: float
) -> str:
    st = max(0.0, start_s)
    fi = max(0.05, fade_in_s)
    en = max(st + fi + 0.05, end_s)
    fo = max(0.05, fade_out_s)
    return (
        "if(lt(t,{st:.3f}),0,"
        "if(lt(t,{sti:.3f}),(t-{st:.3f})/{fi:.3f},"
        "if(lt(t,{enf:.3f}),1,"
        "if(lt(t,{enfo:.3f}),({en:.3f}-t)/{fo:.3f},0))))"
    ).format(st=st, sti=st + fi, fi=fi, enf=en - fo, enfo=en, en=en, fo=fo)


def _build_gradient_image(
    width: int, height: int, colors: list[str], temp_files: list[Path]
) -> Path:
    PIL_Image, _ = _import_pillow()
    top = _hex_to_rgb(colors[0] if colors else "#111111", (17, 17, 17))
    bottom = _hex_to_rgb(colors[1] if len(colors) > 1 else "#000000", (0, 0, 0))

    image = PIL_Image.new("RGB", (width, height), color=top)
    for y in range(height):
        ratio = y / max(1, height - 1)
        row_color = (
            int(top[0] * (1 - ratio) + bottom[0] * ratio),
            int(top[1] * (1 - ratio) + bottom[1] * ratio),
            int(top[2] * (1 - ratio) + bottom[2] * ratio),
        )
        image.paste(row_color, (0, y, width, y + 1))
    return _save_temp_image(image, temp_files, prefix="vf_bumper_gradient_ffmpeg_")


def _ffmpeg_supported(spec: dict[str, object]) -> bool:
    bg = _as_dict(spec.get("background"))
    bg_type = _safe_str(bg.get("type"), "solid").strip().lower() or "solid"
    if bg_type not in {"solid", "gradient"}:
        return False

    animation = _safe_str(spec.get("text_animation"), "fade_line").strip().lower()
    return animation in {"fade_line"}


def _build_segment_ffmpeg(
    spec: dict[str, object],
    job_dir: Path,
    video_width: int,
    video_height: int,
    output_path: Path,
    output_suffix: str,
) -> str:
    duration_s = _safe_float(spec.get("duration_s"), 0.0)
    if duration_s <= 0:
        raise BumperError("E_BUMPER_DURATION_INVALID", "duration_s 必须 > 0")

    lines = _as_text_lines(spec.get("text"))
    if not lines:
        raise BumperError("E_BUMPER_TEXT_REQUIRED", "segment.text 不能为空")

    animation = _safe_str(spec.get("text_animation"), "fade_line").strip().lower()
    font_size_pct = _safe_float(spec.get("font_size_pct"), 5.0)
    font_size = max(18, int(video_height * max(1.0, font_size_pct) / 100.0))
    color = _safe_str(spec.get("text_color"), "#FFFFFF") or "#FFFFFF"
    attribution = _safe_str(spec.get("attribution"), "").strip() or None
    font_path = _find_font_path()

    bgm_cfg = _as_dict(spec.get("bgm"))
    bgm_track = _safe_str(bgm_cfg.get("track"), "").strip()
    tts_enabled = bool(spec.get("tts", False))
    need_audio_clip = (not tts_enabled) or bgm_track in {"epic", "gentle"}

    AudioClip: Any = None
    if need_audio_clip:
        (_, _, _, _, AudioClip, _, _) = _import_moviepy()
    audio_path = _resolve_audio_for_segment(
        AudioClip=AudioClip,
        spec=spec,
        duration_s=duration_s,
        job_dir=job_dir,
        output_suffix=output_suffix,
    )

    temp_files: list[Path] = []
    try:
        bg = _as_dict(spec.get("background"))
        bg_type = _safe_str(bg.get("type"), "solid").strip().lower() or "solid"

        command: list[str] = [FFMPEG_BIN, "-y"]
        if bg_type == "gradient":
            colors = [str(v) for v in _as_list(bg.get("colors")) if isinstance(v, str)]
            gradient_path = _build_gradient_image(
                video_width, video_height, colors, temp_files
            )
            command.extend(
                [
                    "-loop",
                    "1",
                    "-framerate",
                    str(UNIFIED_FPS),
                    "-t",
                    f"{duration_s:.3f}",
                    "-i",
                    str(gradient_path),
                ]
            )
        else:
            bg_color = _safe_str(bg.get("color"), "#000000") or "#000000"
            command.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c={bg_color}:s={video_width}x{video_height}:r={UNIFIED_FPS}:d={duration_s:.3f}",
                ]
            )

        command.extend(["-i", str(audio_path)])

        positioned, attr_pos = _line_layout(
            lines,
            video_width,
            video_height,
            font_size,
            attribution,
        )

        draw_filters: list[str] = []
        stagger = max(0.2, duration_s / max(2.0, len(lines) + 1.5))
        fade_in = max(0.2, min(0.8, stagger * 0.85))
        fade_out = min(0.5, max(0.2, duration_s * 0.1))

        if animation == "scale_fade":
            stagger = max(0.18, duration_s / max(2.0, len(lines) + 2.2))
            fade_in = max(0.2, min(0.9, stagger * 1.2))

        for idx, (line, pos) in enumerate(positioned):
            y = pos[1] if isinstance(pos[1], int) else int(video_height * 0.5)
            start_s = min(duration_s - 0.01, idx * stagger)
            alpha = _alpha_expr(start_s, fade_in, duration_s, fade_out)
            escaped_text = _escape_drawtext_text(line)

            item = (
                f"drawtext=text='{escaped_text}':fontfile='{font_path}'"
                if font_path
                else f"drawtext=text='{escaped_text}':"
            )
            if font_path:
                item += ":"
            item += (
                f"fontcolor={color}:fontsize={font_size}:"
                "x=(w-text_w)/2:"
                f"y={y}:"
                f"alpha='{alpha}'"
            )
            draw_filters.append(item)

        if attribution and attr_pos is not None:
            y = (
                attr_pos[1]
                if isinstance(attr_pos[1], int)
                else int(video_height * 0.75)
            )
            attr_font = max(14, int(font_size * 0.6))
            attr_start = max(0.0, duration_s * 0.4)
            attr_alpha = _alpha_expr(
                attr_start, min(0.8, duration_s * 0.2), duration_s, fade_out
            )
            escaped_attr = _escape_drawtext_text(f"—— {attribution}")
            item = (
                f"drawtext=text='{escaped_attr}':fontfile='{font_path}'"
                if font_path
                else f"drawtext=text='{escaped_attr}':"
            )
            if font_path:
                item += ":"
            item += (
                f"fontcolor=#D0D0D0:fontsize={attr_font}:"
                "x=(w-text_w)/2:"
                f"y={y}:"
                f"alpha='{attr_alpha}'"
            )
            draw_filters.append(item)

        vf = ",".join(draw_filters)
        command.extend(
            [
                "-vf",
                vf,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-shortest",
                "-r",
                str(UNIFIED_FPS),
                "-c:v",
                UNIFIED_CODEC,
                "-pix_fmt",
                UNIFIED_PIX_FMT,
                "-c:a",
                UNIFIED_AUDIO_CODEC,
                "-ar",
                str(UNIFIED_AUDIO_RATE),
                str(output_path),
            ]
        )
        run_ffmpeg(command, description=f"render bumper segment {output_suffix}")

        raw_path = str(output_path.resolve())
        aligned_path = str(output_path.with_suffix(".aligned.mp4").resolve())
        result = align_av_duration(raw_path, aligned_path, target_duration_s=duration_s)
        if result != raw_path:
            Path(raw_path).unlink(missing_ok=True)
            Path(result).rename(output_path)
        return str(output_path.resolve())
    finally:
        for temp_file in temp_files:
            temp_file.unlink(missing_ok=True)


def _make_solid_bg(
    ColorClip: Any,
    width: int,
    height: int,
    duration_s: float,
    color: str = "#000000",
) -> Any:
    rgb = _hex_to_rgb(color, (0, 0, 0))
    clip = ColorClip(size=(width, height), color=rgb)
    return _set_clip_duration(clip, duration_s)


def _make_gradient_bg(
    ImageClip: Any,
    width: int,
    height: int,
    duration_s: float,
    colors: list[str],
    temp_files: list[Path],
) -> Any:
    PIL_Image, _ = _import_pillow()
    top = _hex_to_rgb(colors[0] if colors else "#111111", (17, 17, 17))
    bottom = _hex_to_rgb(colors[1] if len(colors) > 1 else "#000000", (0, 0, 0))

    image = PIL_Image.new("RGB", (width, height), color=top)
    for y in range(height):
        ratio = y / max(1, height - 1)
        row_color = (
            int(top[0] * (1 - ratio) + bottom[0] * ratio),
            int(top[1] * (1 - ratio) + bottom[1] * ratio),
            int(top[2] * (1 - ratio) + bottom[2] * ratio),
        )
        image.paste(row_color, (0, y, width, y + 1))

    temp_path = _save_temp_image(image, temp_files, prefix="vf_bumper_gradient_")
    clip = ImageClip(str(temp_path))
    return _set_clip_duration(clip, duration_s)


def _resize_and_crop_fill(image: Any, width: int, height: int) -> Any:
    try:
        return _ops_resize_and_crop_fill(image, width, height)
    except ValueError as exc:
        raise BumperError("E_BUMPER_IMAGE_INVALID", str(exc)) from exc


def _make_blur_keyframe_bg(
    ImageClip: Any,
    width: int,
    height: int,
    duration_s: float,
    keyframe_path: Path,
    blur_radius: float,
    temp_files: list[Path],
) -> Any:
    return _ops_make_blur_keyframe_bg(
        ImageClip=ImageClip,
        width=width,
        height=height,
        duration_s=duration_s,
        keyframe_path=keyframe_path,
        blur_radius=blur_radius,
        temp_files=temp_files,
        set_clip_duration_fn=_set_clip_duration,
    )


def _make_ken_burns_bg(
    ImageClip: Any,
    width: int,
    height: int,
    duration_s: float,
    keyframe_path: Path,
    blur_radius: float,
    zoom: float,
    temp_files: list[Path],
) -> Any:
    return _ops_make_ken_burns_bg(
        ImageClip=ImageClip,
        width=width,
        height=height,
        duration_s=duration_s,
        keyframe_path=keyframe_path,
        blur_radius=blur_radius,
        zoom=zoom,
        temp_files=temp_files,
        set_clip_duration_fn=_set_clip_duration,
        resize_clip_fn=_resize_clip,
    )


def _create_text_clip(
    TextClip: Any,
    text: str,
    font_path: str,
    font_size: int,
    color: str,
) -> Any:
    if not text.strip():
        raise BumperError("E_BUMPER_TEXT_EMPTY", "text 为空")

    kwargs_v2 = {
        "text": text,
        "font": font_path if font_path else None,
        "font_size": font_size,
        "color": color,
        "method": "label",
    }
    kwargs_v2 = {k: v for k, v in kwargs_v2.items() if v is not None}
    try:
        return TextClip(**kwargs_v2)
    except TypeError:
        kwargs_v1 = {
            "txt": text,
            "font": font_path if font_path else None,
            "fontsize": font_size,
            "color": color,
            "method": "label",
        }
        kwargs_v1 = {k: v for k, v in kwargs_v1.items() if v is not None}
        return TextClip(**kwargs_v1)


def _line_layout(
    lines: list[str],
    width: int,
    height: int,
    font_size: int,
    attribution: str | None,
) -> tuple[list[tuple[str, Position]], Position | None]:
    line_height = max(1, int(font_size * 1.35))
    attr_height = max(1, int(font_size * 0.9)) if attribution else 0
    gap = max(8, int(font_size * 0.5)) if attribution else 0
    total_h = len(lines) * line_height + attr_height + gap
    start_y = max(0, (height - total_h) // 2)

    positioned: list[tuple[str, Position]] = []
    for idx, line in enumerate(lines):
        y = start_y + idx * line_height
        positioned.append((line, ("center", y)))

    attr_pos: Position | None = None
    if attribution:
        attr_pos = ("center", start_y + len(lines) * line_height + gap)
    _ = width
    return positioned, attr_pos


def _make_fade_line_text(
    TextClip: Any,
    CompositeVideoClip: Any,
    vfx_module: Any,
    lines: list[str],
    width: int,
    height: int,
    duration_s: float,
    font_size: int,
    color: str,
    attribution: str | None,
    closeables: list[Any],
) -> Any:
    font_path = _find_font_path()
    layers: list[Any] = []
    positioned, attr_pos = _line_layout(lines, width, height, font_size, attribution)
    stagger = max(0.2, duration_s / max(2.0, len(lines) + 1.5))

    for idx, (line, pos) in enumerate(positioned):
        text_clip = _create_text_clip(TextClip, line, font_path, font_size, color)
        closeables.append(text_clip)
        start_s = min(duration_s - 0.01, idx * stagger)
        text_clip = _set_clip_start(text_clip, start_s)
        text_clip = _set_clip_duration(text_clip, max(0.01, duration_s - start_s))
        text_clip = _set_clip_position(text_clip, pos)
        text_clip = _apply_fadein(text_clip, min(0.6, stagger * 0.85), vfx_module)
        layers.append(text_clip)

    if attribution and attr_pos is not None:
        attr_font = max(14, int(font_size * 0.6))
        attr_clip = _create_text_clip(
            TextClip,
            f"—— {attribution}",
            font_path,
            attr_font,
            "#DDDDDD",
        )
        closeables.append(attr_clip)
        attr_clip = _set_clip_start(attr_clip, max(0.0, duration_s * 0.35))
        attr_clip = _set_clip_duration(attr_clip, max(0.01, duration_s * 0.65))
        attr_clip = _set_clip_position(attr_clip, attr_pos)
        attr_clip = _apply_fadein(attr_clip, min(0.8, duration_s * 0.2), vfx_module)
        layers.append(attr_clip)

    clip = CompositeVideoClip(layers, size=(width, height))
    return _set_clip_duration(clip, duration_s)


def _make_scale_fade_text(
    TextClip: Any,
    CompositeVideoClip: Any,
    vfx_module: Any,
    lines: list[str],
    width: int,
    height: int,
    duration_s: float,
    font_size: int,
    color: str,
    attribution: str | None,
    closeables: list[Any],
) -> Any:
    font_path = _find_font_path()
    layers: list[Any] = []
    positioned, attr_pos = _line_layout(lines, width, height, font_size, attribution)
    stagger = max(0.18, duration_s / max(2.0, len(lines) + 2.2))
    anim_len = max(0.2, min(0.9, stagger * 1.2))

    for idx, (line, pos) in enumerate(positioned):
        text_clip = _create_text_clip(TextClip, line, font_path, font_size, color)
        closeables.append(text_clip)
        start_s = min(duration_s - 0.01, idx * stagger)
        text_clip = _set_clip_start(text_clip, start_s)
        text_clip = _set_clip_duration(text_clip, max(0.01, duration_s - start_s))
        text_clip = _set_clip_position(text_clip, pos)
        scale_fn = lambda t, d=anim_len: 0.5 + 0.5 * min(
            1.0, max(0.0, t / max(d, 1e-6))
        )
        text_clip = _resize_clip(text_clip, scale_fn)
        text_clip = _apply_fadein(text_clip, anim_len, vfx_module)
        layers.append(text_clip)

    if attribution and attr_pos is not None:
        attr_font = max(14, int(font_size * 0.6))
        attr_clip = _create_text_clip(
            TextClip,
            f"—— {attribution}",
            font_path,
            attr_font,
            "#D0D0D0",
        )
        closeables.append(attr_clip)
        attr_clip = _set_clip_start(attr_clip, max(0.0, duration_s * 0.4))
        attr_clip = _set_clip_duration(attr_clip, max(0.01, duration_s * 0.6))
        attr_clip = _set_clip_position(attr_clip, attr_pos)
        attr_clip = _apply_fadein(attr_clip, min(0.8, duration_s * 0.2), vfx_module)
        layers.append(attr_clip)

    clip = CompositeVideoClip(layers, size=(width, height))
    return _set_clip_duration(clip, duration_s)


def _make_typewriter_text(
    TextClip: Any,
    CompositeVideoClip: Any,
    lines: list[str],
    width: int,
    height: int,
    duration_s: float,
    font_size: int,
    color: str,
    attribution: str | None,
    closeables: list[Any],
) -> Any:
    font_path = _find_font_path()
    full_text = "\n".join(lines)
    total_chars = max(1, len(full_text))
    chars_per_sec = 4.0
    reveal_s = min(duration_s * 0.9, total_chars / chars_per_sec)
    reveal_s = max(0.2, reveal_s)
    frame_dt = 1.0 / float(UNIFIED_FPS)

    layers: list[Any] = []
    last_count = -1
    segment_start = 0.0
    segment_text = ""
    t = 0.0

    while t <= reveal_s + 1e-6:
        progress = min(1.0, max(0.0, t / max(reveal_s, 1e-6)))
        count = max(1, int(round(progress * total_chars)))
        if count != last_count:
            if last_count >= 0 and segment_text:
                text_clip = _create_text_clip(
                    TextClip,
                    segment_text,
                    font_path,
                    font_size,
                    color,
                )
                closeables.append(text_clip)
                text_clip = _set_clip_start(text_clip, segment_start)
                text_clip = _set_clip_duration(text_clip, max(0.01, t - segment_start))
                text_clip = _set_clip_position(text_clip, ("center", "center"))
                layers.append(text_clip)

            segment_start = t
            segment_text = full_text[:count]
            last_count = count
        t += frame_dt

    if segment_text:
        tail_clip = _create_text_clip(
            TextClip, segment_text, font_path, font_size, color
        )
        closeables.append(tail_clip)
        tail_clip = _set_clip_start(tail_clip, segment_start)
        tail_clip = _set_clip_duration(tail_clip, max(0.01, duration_s - segment_start))
        tail_clip = _set_clip_position(tail_clip, ("center", "center"))
        layers.append(tail_clip)

    if attribution:
        attr_font = max(14, int(font_size * 0.6))
        attr_clip = _create_text_clip(
            TextClip,
            f"—— {attribution}",
            font_path,
            attr_font,
            "#DDDDDD",
        )
        closeables.append(attr_clip)
        attr_clip = _set_clip_start(attr_clip, max(0.0, reveal_s))
        attr_clip = _set_clip_duration(attr_clip, max(0.01, duration_s - reveal_s))
        attr_clip = _set_clip_position(attr_clip, ("center", int(height * 0.75)))
        layers.append(attr_clip)

    clip = CompositeVideoClip(layers, size=(width, height))
    return _set_clip_duration(clip, duration_s)


def _pick_background_clip(
    spec: dict[str, object],
    width: int,
    height: int,
    duration_s: float,
    screenshots: list[str],
    job_dir: Path,
    ImageClip: Any,
    ColorClip: Any,
    temp_files: list[Path],
) -> Any:
    bg = _as_dict(spec.get("background"))
    bg_type = _safe_str(bg.get("type"), "solid").strip().lower() or "solid"

    if bg_type == "gradient":
        color_values = _as_list(bg.get("colors"))
        colors = [str(v) for v in color_values if isinstance(v, str)]
        return _make_gradient_bg(
            ImageClip, width, height, duration_s, colors, temp_files
        )

    if bg_type in {"blur_keyframe", "ken_burns"}:
        source = _safe_str(bg.get("source"), "")
        keyframe = _resolve_keyframe_path(source, screenshots, job_dir)
        blur_radius = _safe_float(bg.get("blur"), 15.0)
        if bg_type == "blur_keyframe":
            return _make_blur_keyframe_bg(
                ImageClip,
                width,
                height,
                duration_s,
                keyframe,
                blur_radius,
                temp_files,
            )
        zoom = _safe_float(bg.get("zoom"), 1.15)
        return _make_ken_burns_bg(
            ImageClip,
            width,
            height,
            duration_s,
            keyframe,
            blur_radius,
            zoom,
            temp_files,
        )

    color = _safe_str(bg.get("color"), "#000000")
    return _make_solid_bg(ColorClip, width, height, duration_s, color)


def _pick_text_clip(
    spec: dict[str, object],
    width: int,
    height: int,
    duration_s: float,
    TextClip: Any,
    CompositeVideoClip: Any,
    vfx_module: Any,
    closeables: list[Any],
) -> Any:
    lines = _as_text_lines(spec.get("text"))
    if not lines:
        raise BumperError("E_BUMPER_TEXT_REQUIRED", "segment.text 不能为空")

    font_size_pct = _safe_float(spec.get("font_size_pct"), 5.0)
    font_size = max(18, int(height * max(1.0, font_size_pct) / 100.0))
    color = _safe_str(spec.get("text_color"), "#FFFFFF") or "#FFFFFF"
    attribution = _safe_str(spec.get("attribution"), "").strip() or None
    animation = _safe_str(spec.get("text_animation"), "fade_line").strip().lower()

    if animation == "scale_fade":
        return _make_scale_fade_text(
            TextClip,
            CompositeVideoClip,
            vfx_module,
            lines,
            width,
            height,
            duration_s,
            font_size,
            color,
            attribution,
            closeables,
        )
    if animation == "typewriter":
        return _make_typewriter_text(
            TextClip,
            CompositeVideoClip,
            lines,
            width,
            height,
            duration_s,
            font_size,
            color,
            attribution,
            closeables,
        )

    return _make_fade_line_text(
        TextClip,
        CompositeVideoClip,
        vfx_module,
        lines,
        width,
        height,
        duration_s,
        font_size,
        color,
        attribution,
        closeables,
    )


async def _generate_tts(text: str, output_path: str, voice: str) -> str:
    module = _import_edge_tts()
    communicate = module.Communicate(text, voice)
    await communicate.save(output_path)
    return output_path


def _generate_tts_sync(text: str, output_path: str, voice: str) -> str:
    return asyncio.run(_generate_tts(text=text, output_path=output_path, voice=voice))


def _generate_sine_audio(
    AudioClip: Any,
    duration_s: float,
    output_path: Path,
    frequency: float,
    volume: float,
) -> str:
    numpy = importlib.import_module("numpy")
    amp = max(0.0, min(1.0, volume))

    def _tone(t: float | Any) -> Any:
        if frequency <= 0:
            return numpy.zeros_like(t)
        return amp * numpy.sin(2.0 * math.pi * frequency * t)

    clip = AudioClip(_tone, duration=duration_s, fps=UNIFIED_AUDIO_RATE)
    try:
        clip.write_audiofile(
            str(output_path),
            fps=UNIFIED_AUDIO_RATE,
            nbytes=2,
            codec="pcm_s16le",
            logger=None,
        )
    finally:
        clip.close()
    return str(output_path)


def _ensure_silence_audio(AudioClip: Any, duration_s: float, output_path: Path) -> str:
    return _generate_sine_audio(
        AudioClip=AudioClip,
        duration_s=duration_s,
        output_path=output_path,
        frequency=0.0,
        volume=0.0,
    )


def _build_bgm_track(
    AudioClip: Any,
    spec: dict[str, object],
    duration_s: float,
    job_dir: Path,
    output_suffix: str,
) -> tuple[str, float] | None:
    bgm_cfg = _as_dict(spec.get("bgm"))
    if not bgm_cfg:
        return None

    track = _safe_str(bgm_cfg.get("track"), "").strip()
    if not track:
        return None

    volume = max(0.0, min(1.0, _safe_float(bgm_cfg.get("volume"), 0.3)))
    output_path = (job_dir / f"bumper_bgm_{output_suffix}.wav").resolve()

    if track in {"epic", "gentle"}:
        freq = 196.0 if track == "epic" else 132.0
        bgm_path = _generate_sine_audio(
            AudioClip=AudioClip,
            duration_s=duration_s,
            output_path=output_path,
            frequency=freq,
            volume=volume,
        )
        return bgm_path, volume

    candidate = Path(track).expanduser()
    if not candidate.is_absolute():
        candidate = (job_dir / candidate).resolve()
    if not candidate.exists() or not candidate.is_file():
        raise BumperError("E_BUMPER_BGM_NOT_FOUND", f"BGM 文件不存在: {candidate}")
    return str(candidate), volume


def _resolve_audio_for_segment(
    AudioClip: Any,
    spec: dict[str, object],
    duration_s: float,
    job_dir: Path,
    output_suffix: str,
) -> str:
    lines = _as_text_lines(spec.get("text"))
    tts_enabled = bool(spec.get("tts", False))
    voice = _safe_str(spec.get("tts_voice"), "zh-CN-YunxiNeural")
    tts_audio_path: str | None = None

    if tts_enabled:
        tts_text = "，".join(lines).strip()
        if not tts_text:
            raise BumperError("E_BUMPER_TTS_TEXT_EMPTY", "tts=true 但 text 为空")
        tts_out = (job_dir / f"bumper_tts_{output_suffix}.mp3").resolve()
        LOGGER.info("开始生成 TTS: voice=%s output=%s", voice, tts_out)
        tts_audio_path = _generate_tts_sync(tts_text, str(tts_out), voice)

    bgm = _build_bgm_track(AudioClip, spec, duration_s, job_dir, output_suffix)
    if bgm and tts_audio_path:
        bgm_path, bgm_volume = bgm
        mixed_path = (job_dir / f"bumper_audio_mix_{output_suffix}.wav").resolve()
        return amix_ducking(
            voice_path=tts_audio_path,
            bgm_path=bgm_path,
            output_path=str(mixed_path),
            bgm_volume=bgm_volume,
            duck_volume=max(0.05, bgm_volume * 0.33),
            voice_duration_s=duration_s,
        )

    if tts_audio_path:
        return tts_audio_path

    if bgm:
        return bgm[0]

    silence_path = (job_dir / f"bumper_silence_{output_suffix}.wav").resolve()
    return _ensure_silence_audio(AudioClip, duration_s, silence_path)


def build_segment(
    spec: dict[str, object],
    job_dir: Path,
    video_width: int,
    video_height: int,
    output_path: Path,
    screenshots: list[str],
    output_suffix: str,
) -> str:
    duration_s = _safe_float(spec.get("duration_s"), 0.0)
    if duration_s <= 0:
        raise BumperError("E_BUMPER_DURATION_INVALID", "duration_s 必须 > 0")

    if _ffmpeg_supported(spec):
        try:
            return _build_segment_ffmpeg(
                spec=spec,
                job_dir=job_dir,
                video_width=video_width,
                video_height=video_height,
                output_path=output_path,
                output_suffix=output_suffix,
            )
        except Exception as exc:
            LOGGER.warning("FFmpeg 渲染路径失败, 回退 MoviePy: %s", exc)

    (
        ColorClip,
        ImageClip,
        TextClip,
        CompositeVideoClip,
        AudioClip,
        AudioFileClip,
        vfx,
    ) = _import_moviepy()

    closeables: list[Any] = []
    temp_files: list[Path] = []
    composite_clip: Any = None
    try:
        bg_clip = _pick_background_clip(
            spec=spec,
            width=video_width,
            height=video_height,
            duration_s=duration_s,
            screenshots=screenshots,
            job_dir=job_dir,
            ImageClip=ImageClip,
            ColorClip=ColorClip,
            temp_files=temp_files,
        )
        closeables.append(bg_clip)

        text_clip = _pick_text_clip(
            spec=spec,
            width=video_width,
            height=video_height,
            duration_s=duration_s,
            TextClip=TextClip,
            CompositeVideoClip=CompositeVideoClip,
            vfx_module=vfx,
            closeables=closeables,
        )
        closeables.append(text_clip)

        audio_path = _resolve_audio_for_segment(
            AudioClip=AudioClip,
            spec=spec,
            duration_s=duration_s,
            job_dir=job_dir,
            output_suffix=output_suffix,
        )
        audio_clip = AudioFileClip(audio_path)
        closeables.append(audio_clip)

        composite_clip = CompositeVideoClip(
            [bg_clip, text_clip], size=(video_width, video_height)
        )
        composite_clip = _set_clip_duration(composite_clip, duration_s)
        composite_clip = _set_clip_audio(composite_clip, audio_clip)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        composite_clip.write_videofile(
            str(output_path),
            fps=UNIFIED_FPS,
            codec=UNIFIED_CODEC,
            audio_codec=UNIFIED_AUDIO_CODEC,
            audio_fps=UNIFIED_AUDIO_RATE,
            ffmpeg_params=["-pix_fmt", UNIFIED_PIX_FMT],
            logger=None,
        )

        raw_path = str(output_path.resolve())
        aligned_path = str(output_path.with_suffix(".aligned.mp4").resolve())
        result = align_av_duration(raw_path, aligned_path, target_duration_s=duration_s)
        if result != raw_path:
            Path(raw_path).unlink(missing_ok=True)
            Path(result).rename(output_path)
        return str(output_path.resolve())
    finally:
        if composite_clip is not None:
            try:
                composite_clip.close()
            except Exception:
                LOGGER.debug("关闭 composite 失败", exc_info=True)
        for clip in reversed(closeables):
            try:
                clip.close()
            except Exception:
                LOGGER.debug("关闭 clip 失败", exc_info=True)
        for temp_file in temp_files:
            temp_file.unlink(missing_ok=True)


def _resolve_video_size(manifest: dict[str, object], job_dir: Path) -> tuple[int, int]:
    artifacts = _as_dict(manifest.get("artifacts"))
    metadata = _as_dict(artifacts.get("metadata"))
    width = _safe_int(metadata.get("width"), 0)
    height = _safe_int(metadata.get("height"), 0)
    if width > 0 and height > 0:
        return width, height

    video_path_text = _safe_str(artifacts.get("video_path"), "")
    if video_path_text:
        video_path = Path(video_path_text).expanduser()
        if not video_path.is_absolute():
            video_path = (job_dir / video_path).resolve()
        if video_path.exists() and video_path.is_file():
            info = get_media_info(str(video_path))
            width = _safe_int(info.get("width"), 0)
            height = _safe_int(info.get("height"), 0)
            if width > 0 and height > 0:
                return width, height

    screenshots_raw = _as_list(artifacts.get("screenshots"))
    first_image = ""
    for item in screenshots_raw:
        if isinstance(item, str) and item.strip():
            first_image = item.strip()
            break

    if first_image:
        PIL_Image, _ = _import_pillow()
        image_path = Path(first_image).expanduser()
        if not image_path.is_absolute():
            image_path = (job_dir / image_path).resolve()
        if image_path.exists() and image_path.is_file():
            with PIL_Image.open(str(image_path)) as image:
                return int(image.width), int(image.height)

    return 1920, 1080


def _resolve_screenshots(manifest: dict[str, object], job_dir: Path) -> list[str]:
    artifacts = _as_dict(manifest.get("artifacts"))
    screenshots_raw = _as_list(artifacts.get("screenshots"))
    screenshots: list[str] = []
    for item in screenshots_raw:
        if not isinstance(item, str):
            continue
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = (job_dir / path).resolve()
        screenshots.append(str(path))
    return screenshots


def run_bumper(job_dir: str) -> dict[str, object]:
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    if not resolved_job_dir.exists() or not resolved_job_dir.is_dir():
        raise BumperError("E_BUMPER_JOB_DIR", f"job_dir 不存在: {resolved_job_dir}")

    job = JobManifest(str(resolved_job_dir))
    manifest = cast(dict[str, object], job.load())
    production = _as_dict(manifest.get("production"))
    screenshots = _resolve_screenshots(manifest, resolved_job_dir)
    width, height = _resolve_video_size(manifest, resolved_job_dir)

    intro = _as_dict(production.get("intro"))
    outro = _as_dict(production.get("outro"))
    inserts_raw = _as_list(production.get("creative_inserts"))
    inserts = [_as_dict(item) for item in inserts_raw if _as_dict(item)]

    bumper_intro: str | None = None
    bumper_outro: str | None = None
    bumper_inserts: list[str] = []

    if intro:
        intro_path = (resolved_job_dir / "bumper_intro.mp4").resolve()
        LOGGER.info("生成 intro: %s", intro_path)
        bumper_intro = build_segment(
            spec=intro,
            job_dir=resolved_job_dir,
            video_width=width,
            video_height=height,
            output_path=intro_path,
            screenshots=screenshots,
            output_suffix="intro",
        )

    if outro:
        outro_path = (resolved_job_dir / "bumper_outro.mp4").resolve()
        LOGGER.info("生成 outro: %s", outro_path)
        bumper_outro = build_segment(
            spec=outro,
            job_dir=resolved_job_dir,
            video_width=width,
            video_height=height,
            output_path=outro_path,
            screenshots=screenshots,
            output_suffix="outro",
        )

    for idx, spec in enumerate(inserts):
        insert_path = (resolved_job_dir / f"bumper_insert_{idx}.mp4").resolve()
        LOGGER.info("生成 creative insert #%d: %s", idx, insert_path)
        result_path = build_segment(
            spec=spec,
            job_dir=resolved_job_dir,
            video_width=width,
            video_height=height,
            output_path=insert_path,
            screenshots=screenshots,
            output_suffix=f"insert_{idx}",
        )
        bumper_inserts.append(result_path)

    if bumper_intro is not None:
        _ = job.update_field("artifacts.bumper_intro", bumper_intro)
    if bumper_outro is not None:
        _ = job.update_field("artifacts.bumper_outro", bumper_outro)
    _ = job.update_field("artifacts.bumper_inserts", bumper_inserts)

    return {
        "status": "ok",
        "job_dir": str(resolved_job_dir),
        "video_width": width,
        "video_height": height,
        "bumper_intro": bumper_intro,
        "bumper_outro": bumper_outro,
        "bumper_inserts": bumper_inserts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory Bumper Tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    result = run_bumper(cast(str, args.job_dir))
    LOGGER.info(
        "bumper 完成: intro=%s outro=%s inserts=%d",
        result.get("bumper_intro"),
        result.get("bumper_outro"),
        len(cast(list[str], result.get("bumper_inserts", []))),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
