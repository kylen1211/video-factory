"""ops.effects — 视觉效果 (模糊背景 / Ken Burns / 缩放裁切).

Author: Jimi
"""

from __future__ import annotations

import importlib
import logging
import math
import tempfile
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def _import_pillow() -> tuple[Any, Any]:
    """延迟导入 Pillow, 避免启动时硬依赖."""
    try:
        image = importlib.import_module("PIL.Image")
        image_filter = importlib.import_module("PIL.ImageFilter")
        return image, image_filter
    except ImportError as exc:
        raise ImportError("Pillow 未安装, effects 模块需要 Pillow") from exc


def _save_temp_image(image: Any, temp_files: list[Path], prefix: str) -> Path:
    """保存 PIL Image 到临时文件并记录路径."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False, prefix=prefix) as tf:
        temp_path = Path(tf.name).resolve()
    image.save(temp_path, format="PNG")
    temp_files.append(temp_path)
    return temp_path


def resize_and_crop_fill(image: Any, width: int, height: int) -> Any:
    """将图片缩放并居中裁切至目标尺寸 (cover 模式)."""
    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("背景图尺寸非法")

    scale = max(width / src_w, height / src_h)
    out_w = max(1, int(math.ceil(src_w * scale)))
    out_h = max(1, int(math.ceil(src_h * scale)))
    resized = image.resize((out_w, out_h))

    left = max(0, (out_w - width) // 2)
    top = max(0, (out_h - height) // 2)
    return resized.crop((left, top, left + width, top + height))


def make_blur_keyframe_bg(
    ImageClip: Any,
    width: int,
    height: int,
    duration_s: float,
    keyframe_path: Path,
    blur_radius: float,
    temp_files: list[Path],
    set_clip_duration_fn: Any,
) -> Any:
    """基于关键帧创建高斯模糊背景 clip.

    Args:
        ImageClip: MoviePy ImageClip 类.
        width: 目标宽度.
        height: 目标高度.
        duration_s: clip 时长.
        keyframe_path: 关键帧图片路径.
        blur_radius: 高斯模糊半径.
        temp_files: 临时文件跟踪列表.
        set_clip_duration_fn: 设置 clip 时长的函数 (兼容 v1/v2).
    """
    PIL_Image, PIL_ImageFilter = _import_pillow()
    with PIL_Image.open(str(keyframe_path)) as image:
        rgb_image = image.convert("RGB")
        blurred = rgb_image.filter(
            PIL_ImageFilter.GaussianBlur(radius=max(0.0, blur_radius))
        )
        filled = resize_and_crop_fill(blurred, width, height)

    temp_path = _save_temp_image(filled, temp_files, prefix="vf_bumper_blur_")
    clip = ImageClip(str(temp_path))
    return set_clip_duration_fn(clip, duration_s)


def make_ken_burns_bg(
    ImageClip: Any,
    width: int,
    height: int,
    duration_s: float,
    keyframe_path: Path,
    blur_radius: float,
    zoom: float,
    temp_files: list[Path],
    set_clip_duration_fn: Any,
    resize_clip_fn: Any,
) -> Any:
    """基于关键帧创建 Ken Burns (缩放平移) 动画背景 clip.

    Args:
        ImageClip: MoviePy ImageClip 类.
        width: 目标宽度.
        height: 目标高度.
        duration_s: clip 时长.
        keyframe_path: 关键帧图片路径.
        blur_radius: 高斯模糊半径.
        zoom: 最终缩放倍率.
        temp_files: 临时文件跟踪列表.
        set_clip_duration_fn: 设置 clip 时长的函数 (兼容 v1/v2).
        resize_clip_fn: 缩放 clip 的函数 (兼容 v1/v2).
    """
    base_clip = make_blur_keyframe_bg(
        ImageClip=ImageClip,
        width=width,
        height=height,
        duration_s=duration_s,
        keyframe_path=keyframe_path,
        blur_radius=blur_radius,
        temp_files=temp_files,
        set_clip_duration_fn=set_clip_duration_fn,
    )
    target_zoom = max(1.0, zoom)
    zoom_fn = lambda t: 1.0 + (target_zoom - 1.0) * (t / max(duration_s, 1e-6))
    return resize_clip_fn(base_clip, zoom_fn)
