#!/usr/bin/env python3
"""Video Factory Logo Tool — Logo 检测与文字替换. Author: Jimi"""

from __future__ import annotations

import argparse
import importlib
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from tools.common import JobManifest
from tools.core.probe import get_media_info
from tools.detect.logo import (
    bbox_to_rect as _bbox_to_rect,
    determine_logo_area as _determine_logo_area,
    extract_first_frame as _extract_first_frame,
    scan_corners_for_text as _scan_corners_for_text,
)

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

_pil_import_error: Exception | None = None

try:
    PIL_Image = importlib.import_module("PIL.Image")
    PIL_ImageDraw = importlib.import_module("PIL.ImageDraw")
    PIL_ImageFont = importlib.import_module("PIL.ImageFont")
except Exception as exc:
    PIL_Image = None
    PIL_ImageDraw = None
    PIL_ImageFont = None
    _pil_import_error = exc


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


def _safe_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    return {}


def _normalize_corner(value: str) -> str:
    allowed = {"top-left", "top-right", "bottom-left", "bottom-right"}
    normalized = value.strip().lower()
    if normalized in allowed:
        return normalized
    return ""


@lru_cache(maxsize=32)
def _find_cjk_font(size: int) -> Any:
    if PIL_ImageFont is None:
        raise RuntimeError(f"Pillow 不可用: {_pil_import_error}")

    candidates = (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    )
    for font_path in candidates:
        try:
            return PIL_ImageFont.truetype(font_path, size=size)
        except OSError:
            continue
    LOGGER.warning("未找到 CJK 字体, 回退 PIL 默认字体")
    return PIL_ImageFont.load_default()


def _parse_hex_color(color_text: str) -> tuple[int, int, int, int] | None:
    text = color_text.strip()
    if not text:
        return None
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return None
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16), 255)
    except ValueError:
        return None


def _sample_average_rgba(
    image: Any, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    width, height = image.size
    x0 = max(0, min(width - 1, x))
    y0 = max(0, min(height - 1, y))
    x1 = max(x0 + 1, min(width, x + w))
    y1 = max(y0 + 1, min(height, y + h))
    crop = image.crop((x0, y0, x1, y1)).convert("RGBA")
    pixels = list(crop.getdata())
    if not pixels:
        return (255, 255, 255, 255)
    count = len(pixels)
    return (
        sum(p[0] for p in pixels) // count,
        sum(p[1] for p in pixels) // count,
        sum(p[2] for p in pixels) // count,
        255,
    )


def _resolve_font_color(
    frame_image: Any,
    font_color: str,
    text_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    parsed = _parse_hex_color(font_color)
    if parsed is not None:
        return parsed

    avg = _sample_average_rgba(frame_image, text_bbox)
    brightness = 0.299 * avg[0] + 0.587 * avg[1] + 0.114 * avg[2]
    if brightness < 120:
        return (245, 245, 245, 255)
    return (30, 30, 30, 255)


def _fit_text_font(draw: Any, text: str, max_w: int, target_h: int) -> Any:
    start_size = max(10, target_h)
    size = start_size
    while size >= 10:
        font = _find_cjk_font(size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w = max(1, right - left)
        text_h = max(1, bottom - top)
        if text_w <= max_w and text_h <= max(target_h + 6, int(target_h * 1.3)):
            return font
        size -= 1
    return _find_cjk_font(10)


def _generate_replacement_overlay(
    frame_path: str,
    logo_info: dict[str, object],
    new_text: str,
    font_color: str,
    preserve_icon: bool,
    output_path: str,
) -> dict[str, object]:
    if PIL_Image is None or PIL_ImageDraw is None:
        raise RuntimeError(f"Pillow 不可用: {_pil_import_error}")

    with PIL_Image.open(frame_path) as frame_img_raw:
        frame_image = frame_img_raw.convert("RGBA")

        logo_x, logo_y, logo_w, logo_h = cast(
            tuple[int, int, int, int], logo_info["logo_bbox"]
        )
        text_x, text_y, text_w, text_h = cast(
            tuple[int, int, int, int], logo_info["text_bbox"]
        )
        icon_x, icon_y, icon_w, icon_h = cast(
            tuple[int, int, int, int], logo_info["icon_bbox"]
        )

        overlay = PIL_Image.new("RGBA", (logo_w, logo_h), (0, 0, 0, 0))
        draw = PIL_ImageDraw.Draw(overlay)

        rel_text_x = text_x - logo_x
        rel_text_y = text_y - logo_y

        if preserve_icon and icon_w > 0 and icon_h > 0:
            icon_crop = frame_image.crop(
                (icon_x, icon_y, icon_x + icon_w, icon_y + icon_h)
            )
            overlay.paste(icon_crop, (icon_x - logo_x, icon_y - logo_y), icon_crop)

            fill_box = (
                max(0, rel_text_x - 2),
                max(0, rel_text_y - 2),
                min(logo_w, rel_text_x + text_w + 2),
                min(logo_h, rel_text_y + text_h + 2),
            )
            sampled_bg = _sample_average_rgba(
                frame_image, (text_x, text_y, text_w, text_h)
            )
            draw.rectangle(fill_box, fill=sampled_bg)

        chosen_color = _resolve_font_color(
            frame_image, font_color, (text_x, text_y, text_w, text_h)
        )
        font = _fit_text_font(
            draw, new_text, max_w=max(1, text_w), target_h=max(10, text_h)
        )
        left, top, right, bottom = draw.textbbox((0, 0), new_text, font=font)
        render_w = max(1, right - left)
        render_h = max(1, bottom - top)
        tx = rel_text_x + max(0, (text_w - render_w) // 2) - left
        ty = rel_text_y + max(0, (text_h - render_h) // 2) - top
        draw.text((tx, ty), new_text, font=font, fill=chosen_color)

        out_path = Path(output_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(out_path, format="PNG")

    return {"path": str(out_path), "width": logo_w, "height": logo_h}


def _resolve_video_path(artifacts: dict[str, object], job_dir: Path) -> Path:
    candidate_keys = [
        "video_path",
        "final_video_path",
        "output_video_path",
        "source_video_path",
    ]
    for key in candidate_keys:
        raw = artifacts.get(key)
        path_text = _safe_str(raw, "").strip()
        if not path_text:
            continue
        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = (job_dir / path).resolve()
        if path.exists() and path.is_file():
            return path

    raise FileNotFoundError("未在 artifacts 中找到可用 video_path")


def process_logo_replace(job_dir: str) -> None:
    resolved_job_dir = Path(job_dir).expanduser().resolve()
    if not resolved_job_dir.exists() or not resolved_job_dir.is_dir():
        raise FileNotFoundError(f"job_dir 不存在: {resolved_job_dir}")

    job = JobManifest(str(resolved_job_dir))
    data = cast(dict[str, object], job.load())

    production = _as_dict(data.get("production"))
    logo_config = _as_dict(production.get("logo_replace"))
    if not logo_config:
        LOGGER.info("无 logo_replace 配置, 跳过")
        return

    new_text = _safe_str(logo_config.get("new_text"), "").strip()
    if not new_text:
        LOGGER.warning("logo_replace.new_text 为空, 跳过")
        return

    auto_detect = _safe_bool(logo_config.get("auto_detect"), True)
    hint_position = _normalize_corner(_safe_str(logo_config.get("hint_position"), ""))
    font_color = _safe_str(logo_config.get("font_color"), "auto").strip() or "auto"
    preserve_icon = _safe_bool(logo_config.get("preserve_icon"), True)

    artifacts = _as_dict(data.get("artifacts"))
    metadata = _as_dict(artifacts.get("metadata"))
    video_width = _safe_int(metadata.get("width"), 0)
    video_height = _safe_int(metadata.get("height"), 0)

    video_path = _resolve_video_path(artifacts, resolved_job_dir)
    if video_width <= 0 or video_height <= 0:
        media = get_media_info(str(video_path))
        video_width = _safe_int(media.get("width"), 0)
        video_height = _safe_int(media.get("height"), 0)

    if video_width <= 0 or video_height <= 0:
        raise RuntimeError("无法确定视频分辨率")

    frame_path = (resolved_job_dir / "logo_first_frame.jpg").resolve()
    overlay_path = (resolved_job_dir / "logo_replace.png").resolve()

    try:
        _ = _extract_first_frame(str(video_path), str(frame_path))

        scan_list: list[str] | None = None
        if not auto_detect and hint_position:
            scan_list = [hint_position]

        detections = _scan_corners_for_text(
            frame_path=str(frame_path),
            video_width=video_width,
            video_height=video_height,
            corners_to_scan=scan_list,
        )
        if (
            not detections
            or not any(_as_dict(item).get("texts") for item in detections)
        ) and hint_position:
            LOGGER.warning("hint 角落未命中, 重新扫描全部角落")
            detections = _scan_corners_for_text(
                frame_path=str(frame_path),
                video_width=video_width,
                video_height=video_height,
                corners_to_scan=None,
            )

        logo_info = _determine_logo_area(
            detections=detections, hint_position=hint_position
        )
        if logo_info is None:
            LOGGER.warning("未检测到角落 logo 文字, 跳过 logo 替换")
            return

        overlay_meta = _generate_replacement_overlay(
            frame_path=str(frame_path),
            logo_info=logo_info,
            new_text=new_text,
            font_color=font_color,
            preserve_icon=preserve_icon,
            output_path=str(overlay_path),
        )

        logo_x, logo_y, _, _ = cast(tuple[int, int, int, int], logo_info["logo_bbox"])
        _ = job.update_field(
            "artifacts.logo_replace.overlay_path",
            _safe_str(overlay_meta.get("path"), ""),
        )
        _ = job.update_field("artifacts.logo_replace.x", logo_x)
        _ = job.update_field("artifacts.logo_replace.y", logo_y)
        _ = job.update_field(
            "artifacts.logo_replace.width", _safe_int(overlay_meta.get("width"), 0)
        )
        _ = job.update_field(
            "artifacts.logo_replace.height", _safe_int(overlay_meta.get("height"), 0)
        )
        _ = job.update_field(
            "artifacts.logo_replace.detected_position",
            _safe_str(logo_info.get("corner"), ""),
        )
        _ = job.update_field(
            "artifacts.logo_replace.original_text",
            _safe_str(logo_info.get("original_text"), ""),
        )

        LOGGER.info(
            "logo_replace 完成: corner=%s x=%d y=%d w=%d h=%d",
            _safe_str(logo_info.get("corner"), ""),
            logo_x,
            logo_y,
            _safe_int(overlay_meta.get("width"), 0),
            _safe_int(overlay_meta.get("height"), 0),
        )
    finally:
        frame_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory Logo Tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    process_logo_replace(cast(str, args.job_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
