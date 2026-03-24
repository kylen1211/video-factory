#!/usr/bin/env python3
"""card_renderer — 数据卡片渲染器 (Pillow)
Author: Jimi
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import argparse
import importlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from tools.common import JobManifest

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)
_pil_import_error: Exception | None = None
_pil_available = True

PIL_Image: Any
PIL_ImageDraw: Any
PIL_ImageFont: Any

try:
    PIL_Image = importlib.import_module("PIL.Image")
    PIL_ImageDraw = importlib.import_module("PIL.ImageDraw")
    PIL_ImageFont = importlib.import_module("PIL.ImageFont")
except Exception as exc:
    _pil_available = False
    _pil_import_error = exc
    PIL_Image = object()
    PIL_ImageDraw = object()
    PIL_ImageFont = object()

PillowImage = Any


class CardType:
    SINGLE_STAT = "single_stat"
    COMPARISON = "comparison"
    MINI_TABLE = "mini_table"
    KEY_INSIGHT = "key_insight"


def _require_pillow() -> None:
    if not _pil_available:
        raise RuntimeError(
            f"Pillow is required for card rendering. Import error: {_pil_import_error}"
        )


@lru_cache(maxsize=32)
def _find_cjk_font(size: int = 32) -> Any:
    """Find a CJK-compatible font. Try system fonts, fallback to default."""
    _require_pillow()
    font_candidates = (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    )
    for font_path in font_candidates:
        try:
            return PIL_ImageFont.truetype(font_path, size=size)
        except OSError:
            continue
    LOGGER.warning("No CJK font found, fallback to PIL default")
    return PIL_ImageFont.load_default()


def _new_card(
    width: int,
    height: int,
    bg_color: tuple[int, int, int, int],
    radius: int = 20,
) -> tuple[PillowImage, Any]:
    _require_pillow()
    image = PIL_Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = PIL_ImageDraw.Draw(image)
    draw.rounded_rectangle(
        [(0, 0), (width - 1, height - 1)], radius=radius, fill=bg_color
    )
    return image, draw


def _text_size(draw: Any, text: str, font: Any) -> tuple[int, int]:
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return r - l, b - t


def _fit_font(
    draw: Any, text: str, start_size: int, max_w: int, min_size: int = 12
) -> Any:
    size = start_size
    while size >= min_size:
        font = _find_cjk_font(size)
        w, _ = _text_size(draw, text, font)
        if w <= max_w:
            return font
        size -= 2
    return _find_cjk_font(min_size)


def _str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def _draw_value_unit(
    draw: Any,
    value: str,
    unit: str,
    center_x: int,
    y: int,
    value_font: Any,
    unit_font: Any,
    value_color: tuple[int, int, int, int],
    unit_color: tuple[int, int, int, int],
) -> None:
    value_w, value_h = _text_size(draw, value, value_font)
    unit_text = f" {unit}" if unit else ""
    unit_w, unit_h = _text_size(draw, unit_text, unit_font) if unit_text else (0, 0)
    start_x = center_x - (value_w + unit_w) // 2
    draw.text((start_x, y), value, font=value_font, fill=value_color)
    if unit_text:
        draw.text(
            (start_x + value_w, y + max(0, value_h - unit_h - 4)),
            unit_text,
            font=unit_font,
            fill=unit_color,
        )


def render_single_stat(
    label: str,
    value: str,
    unit: str = "",
    width: int = 400,
    height: int = 200,
    bg_color: tuple[int, int, int, int] = (0, 0, 0, 180),
    text_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    accent_color: tuple[int, int, int, int] = (0, 200, 100, 255),
) -> PillowImage:
    image, draw = _new_card(width, height, bg_color)
    pad = 20
    label_font = _fit_font(draw, label, 24, width - pad * 2)
    value_font = _fit_font(draw, value, 48, width - pad * 2)
    unit_font = _find_cjk_font(20)

    label_w, label_h = _text_size(draw, label, label_font)
    draw.text(((width - label_w) // 2, pad), label, font=label_font, fill=text_color)
    _draw_value_unit(
        draw=draw,
        value=value,
        unit=unit,
        center_x=width // 2,
        y=pad + label_h + 26,
        value_font=value_font,
        unit_font=unit_font,
        value_color=accent_color,
        unit_color=(215, 215, 215, 230),
    )
    return image


def render_comparison(
    label: str,
    value_before: str,
    value_after: str,
    unit: str = "",
    width: int = 400,
    height: int = 200,
    bg_color: tuple[int, int, int, int] = (0, 0, 0, 180),
    text_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    accent_color: tuple[int, int, int, int] = (0, 200, 100, 255),
) -> PillowImage:
    image, draw = _new_card(width, height, bg_color)
    pad = 20
    label_font = _fit_font(draw, label, 24, width - pad * 2)
    value_font = _fit_font(draw, f"{value_before}{value_after}", 40, width - pad * 2)
    arrow_font = _find_cjk_font(28)
    unit_font = _find_cjk_font(20)

    label_w, label_h = _text_size(draw, label, label_font)
    draw.text(((width - label_w) // 2, pad), label, font=label_font, fill=text_color)

    before = value_before or "-"
    after = value_after or "-"
    arrow = "->"
    unit_text = f" {unit}" if unit else ""

    bw, bh = _text_size(draw, before, value_font)
    aw, ah = _text_size(draw, after, value_font)
    rw, rh = _text_size(draw, arrow, arrow_font)
    uw, uh = _text_size(draw, unit_text, unit_font) if unit_text else (0, 0)

    y = pad + label_h + 30
    start_x = (width - (bw + 16 + rw + 16 + aw + uw)) // 2
    draw.text((start_x, y), before, font=value_font, fill=text_color)
    draw.text(
        (start_x + bw + 16, y + max(0, (bh - rh) // 2)),
        arrow,
        font=arrow_font,
        fill=text_color,
    )
    after_x = start_x + bw + 16 + rw + 16
    draw.text((after_x, y), after, font=value_font, fill=accent_color)
    if unit_text:
        draw.text(
            (after_x + aw, y + max(0, ah - uh - 4)),
            unit_text,
            font=unit_font,
            fill=(215, 215, 215, 230),
        )
    return image


def render_mini_table(
    title: str,
    rows: list[tuple[str, str]],
    width: int = 400,
    height: int = 300,
    bg_color: tuple[int, int, int, int] = (0, 0, 0, 180),
    text_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    accent_color: tuple[int, int, int, int] = (0, 200, 100, 255),
) -> PillowImage:
    image, draw = _new_card(width, height, bg_color)
    pad = 20
    title_font = _fit_font(draw, title, 24, width - pad * 2)
    label_font = _find_cjk_font(20)
    value_font = _find_cjk_font(22)

    title_w, title_h = _text_size(draw, title, title_font)
    draw.text(((width - title_w) // 2, pad), title, font=title_font, fill=text_color)

    use_rows = rows[:5] if rows else [("N/A", "-")]
    table_top = pad + title_h + 18
    row_h = max(36, (height - table_top - pad) // len(use_rows))

    for i, (label, value) in enumerate(use_rows):
        top = table_top + i * row_h
        bottom = min(height - pad, top + row_h)
        if i % 2 == 0:
            draw.rounded_rectangle(
                [(pad - 8, top), (width - pad + 8, bottom - 2)],
                radius=8,
                fill=(255, 255, 255, 28),
            )
        label_text = _str(label)
        value_text = _str(value)
        draw.text((pad, top + 6), label_text, font=label_font, fill=text_color)
        value_w, _ = _text_size(draw, value_text, value_font)
        draw.text(
            (width - pad - value_w, top + 5),
            value_text,
            font=value_font,
            fill=accent_color,
        )
    return image


def render_key_insight(
    text: str,
    indicator: str = "up",
    width: int = 450,
    height: int = 150,
    bg_color: tuple[int, int, int, int] = (0, 0, 0, 180),
    text_color: tuple[int, int, int, int] = (255, 255, 255, 255),
) -> PillowImage:
    """Render a text insight card with trend indicator."""
    image, draw = _new_card(width, height, bg_color)
    pad = 20
    key = indicator.lower().strip()
    if key == "down":
        badge_color, badge_text = (240, 80, 80, 255), "DOWN"
    elif key == "neutral":
        badge_color, badge_text = (140, 140, 140, 255), "NEUTRAL"
    else:
        badge_color, badge_text = (0, 200, 100, 255), "UP"

    bw, bh = 96, 42
    draw.rounded_rectangle(
        [(pad, pad), (pad + bw, pad + bh)], radius=10, fill=badge_color
    )
    badge_font = _find_cjk_font(18)
    tw, th = _text_size(draw, badge_text, badge_font)
    draw.text(
        (pad + (bw - tw) // 2, pad + (bh - th) // 2 - 1),
        badge_text,
        font=badge_font,
        fill=(255, 255, 255, 255),
    )

    insight_font = _fit_font(draw, text, 28, width - (pad * 2 + bw + 14))
    draw.text((pad + bw + 14, pad + 2), text, font=insight_font, fill=text_color)
    return image


def _resolve_card_image(
    point: dict[str, Any],
    card_width: int,
    card_height: int,
    table_height: int,
) -> tuple[PillowImage, int, int]:
    card_type = _str(point.get("card_type") or CardType.SINGLE_STAT)
    label = _str(point.get("label") or "数据")
    unit = _str(point.get("unit") or "")
    value = _str(point.get("value") or "")

    if card_type == CardType.COMPARISON:
        before = _str(point.get("value_before"))
        after = _str(point.get("value_after"))
        if (not before or not after) and isinstance(point.get("value"), dict):
            raw_value = point["value"]
            before = before or _str(raw_value.get("before"))
            after = after or _str(raw_value.get("after"))
        img = render_comparison(
            label=label,
            value_before=before or "-",
            value_after=after or "-",
            unit=unit,
            width=card_width,
            height=card_height,
        )
        return img, card_width, card_height

    if card_type == CardType.MINI_TABLE:
        rows: list[tuple[str, str]] = []
        raw_rows = point.get("rows")
        if isinstance(raw_rows, list):
            for row in raw_rows:
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    rows.append((_str(row[0]), _str(row[1])))
                elif isinstance(row, dict):
                    rows.append((_str(row.get("label")), _str(row.get("value"))))
        img = render_mini_table(
            title=label,
            rows=rows,
            width=card_width,
            height=table_height,
        )
        return img, card_width, table_height

    if card_type == CardType.KEY_INSIGHT:
        img = render_key_insight(
            text=_str(point.get("text") or f"{label}: {value}{unit}"),
            indicator=_str(point.get("indicator") or "up"),
            width=max(card_width, 450),
            height=max(150, card_height - 20),
        )
        w, h = img.size
        return img, int(w), int(h)

    img = render_single_stat(
        label=label,
        value=value or "-",
        unit=unit,
        width=card_width,
        height=card_height,
    )
    return img, card_width, card_height


def render_data_cards(
    data_points: list[dict[str, Any]],
    output_dir: str,
    video_width: int = 1920,
    video_height: int = 1080,
) -> list[dict[str, Any]]:
    _require_pillow()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    card_w = max(360, min(560, int(video_width * 0.26)))
    card_h = max(180, min(260, int(video_height * 0.22)))
    table_h = max(card_h + 70, min(360, int(video_height * 0.32)))
    margin = 40
    default_duration = 5.0

    overlays: list[dict[str, Any]] = []
    occupied: list[tuple[float, float]] = []
    for i, point in enumerate(data_points, start=1):
        if not isinstance(point, dict):
            LOGGER.warning("Skip non-dict data point: %s", point)
            continue
        try:
            img, w, h = _resolve_card_image(point, card_w, card_h, table_h)
        except Exception:
            LOGGER.exception("Failed to render card for data point #%d", i)
            continue

        ts = float(point.get("timestamp_s", 0.0) or 0.0)
        duration = float(point.get("duration_s", default_duration) or default_duration)
        while any(s < ts + duration and ts < e for s, e in occupied):
            ts += 0.5
        occupied.append((ts, ts + duration))

        x = max(0, video_width - w - margin)
        y = max(0, video_height - h - margin)
        card_path = out_dir / f"card_{i:03d}.png"
        img.save(card_path, format="PNG")

        overlays.append(
            {
                "card_path": str(card_path),
                "timestamp_s": round(ts, 3),
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "duration_s": round(duration, 3),
            }
        )
    LOGGER.info("Rendered %d card(s) into %s", len(overlays), out_dir)
    return overlays


def run_card_renderer(job_dir: str) -> dict[str, Any]:
    _require_pillow()
    job = JobManifest(job_dir)
    manifest = job.load()
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        artifacts = {}

    data_points = artifacts.get("data_points")
    if not isinstance(data_points, list):
        LOGGER.warning("artifacts.data_points is not a list, fallback to empty list")
        data_points = []

    metadata = artifacts.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    video_width = int(metadata.get("video_width") or metadata.get("width") or 1920)
    video_height = int(metadata.get("video_height") or metadata.get("height") or 1080)

    cards_dir = Path(job_dir) / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    overlays = render_data_cards(
        data_points=data_points,
        output_dir=str(cards_dir),
        video_width=video_width,
        video_height=video_height,
    )

    job.update_field("artifacts.card_overlays", overlays)
    result = {
        "status": "ok",
        "job_dir": str(job_dir),
        "cards_dir": str(cards_dir),
        "cards_count": len(overlays),
        "video_width": video_width,
        "video_height": video_height,
    }
    LOGGER.info("Card renderer completed: %s", json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Factory Card Renderer")
    parser.add_argument("--job-dir", required=True)
    args = parser.parse_args()
    setup_logging(job_dir=args.job_dir)
    try:
        run_card_renderer(args.job_dir)
    except Exception:
        LOGGER.exception("Card renderer failed")
        raise SystemExit(1)
