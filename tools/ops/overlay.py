"""ops.overlay — 静态图片叠加与文本水印.

Author: Jimi
"""

from __future__ import annotations

import importlib
import logging
import tempfile
from pathlib import Path
from typing import Protocol, cast

from tools.common import (
    FFMPEG_BIN,
    prepare_output_path,
    run_ffmpeg,
    to_int,
    validate_input_file,
)
from tools.core.probe import get_media_info

LOGGER = logging.getLogger(__name__)


# ── Pillow Protocol Types ──────────────────────────────────


class _PillowImageLike(Protocol):
    def save(self, fp: str | Path, format: str | None = None) -> None: ...


class _PillowImageModule(Protocol):
    def new(
        self,
        mode: str,
        size: tuple[int, int],
        color: tuple[int, int, int, int],
    ) -> _PillowImageLike: ...


class _PillowImageDraw(Protocol):
    def textbbox(
        self,
        xy: tuple[int, int],
        text: str,
        font: object,
    ) -> tuple[int, int, int, int]: ...

    def text(
        self,
        xy: tuple[int, int],
        text: str,
        font: object,
        fill: tuple[int, int, int, int],
    ) -> None: ...


class _PillowImageDrawModule(Protocol):
    def Draw(self, image: _PillowImageLike) -> _PillowImageDraw: ...


class _PillowImageFontModule(Protocol):
    def truetype(self, font: str, size: int) -> object: ...

    def load_default(self) -> object: ...


# ── 内部工具 ───────────────────────────────────────────────


def _load_watermark_font(
    font_size: int,
    image_font: _PillowImageFontModule,
) -> object:
    candidate_fonts = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for font_path in candidate_fonts:
        try:
            return image_font.truetype(font_path, size=font_size)
        except OSError:
            continue

    LOGGER.warning("未找到可用系统字体，回退到 Pillow 默认字体")
    return image_font.load_default()


# ── 公开函数 ───────────────────────────────────────────────


def overlay_image(
    video_path: str,
    image_path: str,
    output_path: str,
    x: int,
    y: int,
    start_s: float,
    end_s: float,
) -> str:
    """在视频指定时间段叠加静态图片."""
    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")

    video_input = validate_input_file(video_path)
    image_input = validate_input_file(image_path)
    out_path = prepare_output_path(output_path)

    filter_expr = (
        f"[1:v]format=rgba[wm];"
        f"[0:v][wm]overlay={x}:{y}:enable='between(t,{start_s:.6f},{end_s:.6f})'[v]"
    )
    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_input),
        "-i",
        str(image_input),
        "-filter_complex",
        filter_expr,
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-c:a",
        "copy",
        str(out_path),
    ]
    _ = run_ffmpeg(args, description="叠加静态图片")
    return str(out_path)


def add_watermark(
    video_path: str,
    output_path: str,
    text: str,
    position: str = "top-right",
    opacity: float = 0.7,
    size_pct: float = 3.0,
    margin_pct: float = 2.0,
) -> str:
    """在视频上添加全程文本水印 (动态尺寸, 基于视频分辨率)."""
    if not text.strip():
        raise ValueError("text cannot be empty")
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    if size_pct <= 0:
        raise ValueError("size_pct must be > 0")
    if margin_pct < 0:
        raise ValueError("margin_pct must be >= 0")
    if position not in {"top-right", "top-left", "bottom-right", "bottom-left"}:
        raise ValueError(
            "position must be one of: top-right, top-left, bottom-right, bottom-left"
        )

    try:
        image_module = cast(
            _PillowImageModule,
            cast(object, importlib.import_module("PIL.Image")),
        )
        image_draw_module = cast(
            _PillowImageDrawModule,
            cast(object, importlib.import_module("PIL.ImageDraw")),
        )
        image_font_module = cast(
            _PillowImageFontModule,
            cast(object, importlib.import_module("PIL.ImageFont")),
        )
    except ModuleNotFoundError as exc:
        raise ValueError("Pillow is required for add_watermark") from exc

    video_input = validate_input_file(video_path)
    out_path = prepare_output_path(output_path)
    media_info = get_media_info(str(video_input))

    video_width = to_int(media_info.get("width"), 0)
    video_height = to_int(media_info.get("height"), 0)
    if video_width <= 0 or video_height <= 0:
        raise ValueError("invalid video resolution")

    font_size = max(1, int(video_height * size_pct / 100))
    margin = max(0, int(video_width * margin_pct / 100))

    font = _load_watermark_font(font_size, image_font_module)
    dummy = image_module.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = image_draw_module.Draw(dummy)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_width = max(1, right - left)
    text_height = max(1, bottom - top)

    padding_x = max(2, font_size // 3)
    padding_y = max(2, font_size // 4)
    wm_width = text_width + padding_x * 2
    wm_height = text_height + padding_y * 2

    image = image_module.new("RGBA", (wm_width, wm_height), (0, 0, 0, 0))
    image_draw = image_draw_module.Draw(image)
    alpha = max(0, min(255, int(opacity * 255)))
    image_draw.text(
        (padding_x - left, padding_y - top),
        text,
        font=font,
        fill=(255, 255, 255, alpha),
    )

    if position == "top-right":
        x = max(0, video_width - wm_width - margin)
        y = margin
    elif position == "top-left":
        x = margin
        y = margin
    elif position == "bottom-right":
        x = max(0, video_width - wm_width - margin)
        y = max(0, video_height - wm_height - margin)
    else:
        x = margin
        y = max(0, video_height - wm_height - margin)

    with tempfile.NamedTemporaryFile(
        suffix=".png", delete=False, dir=str(out_path.parent)
    ) as temp_png:
        watermark_path = Path(temp_png.name)

    try:
        image.save(watermark_path, format="PNG")
        filter_expr = (
            f"[1:v]format=rgba[wm];"
            f"[0:v][wm]overlay={x}:{y}:enable='between(t,0.000000,99999.000000)'[v]"
        )
        args = [
            FFMPEG_BIN,
            "-y",
            "-i",
            str(video_input),
            "-i",
            str(watermark_path),
            "-filter_complex",
            filter_expr,
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-c:a",
            "copy",
            str(out_path),
        ]
        _ = run_ffmpeg(args, description="添加全程文本水印")
        return str(out_path)
    finally:
        watermark_path.unlink(missing_ok=True)
