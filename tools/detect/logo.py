"""detect.logo — Logo 区域 OCR 检测.

Author: Jimi
"""

from __future__ import annotations

import importlib
import logging
import subprocess
from functools import lru_cache
from typing import Any, cast

from tools.common import FFMPEG_BIN, to_int, to_str

LOGGER = logging.getLogger(__name__)

_cv2_import_error: Exception | None = None
_easyocr_import_error: Exception | None = None

try:
    cv2 = importlib.import_module("cv2")
except Exception as exc:
    cv2 = None
    _cv2_import_error = exc


def extract_first_frame(video_path: str, output_path: str) -> str:
    """从视频提取第一帧图像."""
    args = [
        FFMPEG_BIN,
        "-y",
        "-i",
        video_path,
        "-vframes",
        "1",
        "-q:v",
        "2",
        output_path,
    ]
    completed = subprocess.run(args, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"提取首帧失败: code={completed.returncode}, stderr={completed.stderr.strip()}"
        )
    return output_path


def bbox_to_rect(bbox: list[list[float]]) -> tuple[int, int, int, int]:
    """将 OCR bbox 点列表转换为 (x, y, w, h) 矩形."""
    xs = [int(round(point[0])) for point in bbox]
    ys = [int(round(point[1])) for point in bbox]
    x0 = min(xs)
    y0 = min(ys)
    x1 = max(xs)
    y1 = max(ys)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


@lru_cache(maxsize=1)
def get_easyocr_reader() -> Any:
    """延迟初始化 EasyOCR reader (首次运行可能下载模型)."""
    global _easyocr_import_error
    try:
        easyocr = importlib.import_module("easyocr")
    except Exception as exc:
        _easyocr_import_error = exc
        raise

    LOGGER.info("初始化 EasyOCR (首次运行可能下载模型, 约 100MB)")
    return easyocr.Reader(["ch_sim", "en"], gpu=False)


def scan_corners_for_text(
    frame_path: str,
    video_width: int,
    video_height: int,
    corners_to_scan: list[str] | None = None,
) -> list[dict[str, object]]:
    """扫描视频帧四个角落区域, 检测文字 (用于 logo 定位).

    Returns:
        按检测文字数量降序排列的角落检测结果列表.
    """
    if cv2 is None:
        LOGGER.warning("cv2 不可用, 跳过 logo OCR 检测: %s", _cv2_import_error)
        return []

    try:
        reader = get_easyocr_reader()
    except Exception:
        LOGGER.warning("easyocr 不可用, 跳过 logo OCR 检测: %s", _easyocr_import_error)
        return []

    frame = cv2.imread(frame_path)
    if frame is None:
        LOGGER.warning("无法读取首帧图像: %s", frame_path)
        return []

    frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
    width = video_width if video_width > 0 else frame_w
    height = video_height if video_height > 0 else frame_h
    width = min(width, frame_w)
    height = min(height, frame_h)

    corners = {
        "top-left": (0, 0, int(width * 0.20), int(height * 0.25)),
        "top-right": (int(width * 0.80), 0, width, int(height * 0.25)),
        "bottom-left": (0, int(height * 0.75), int(width * 0.20), height),
        "bottom-right": (int(width * 0.80), int(height * 0.75), width, height),
    }

    ordered_corners = [
        corner
        for corner in (corners_to_scan or list(corners.keys()))
        if corner in corners
    ]
    detections: list[dict[str, object]] = []

    for corner in ordered_corners:
        x0, y0, x1, y1 = corners[corner]
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            continue

        raw_results = cast(list[tuple[object, object, object]], reader.readtext(crop))
        texts: list[dict[str, object]] = []

        for item in raw_results:
            if len(item) != 3:
                continue
            bbox_raw, text_raw, conf_raw = item
            text = to_str(text_raw).strip()
            confidence = float(conf_raw) if isinstance(conf_raw, int | float) else 0.0
            if not text:
                continue

            try:
                bbox_local = cast(list[list[float]], bbox_raw)
                local_x, local_y, bw, bh = bbox_to_rect(bbox_local)
            except Exception:
                LOGGER.debug("bbox parse failed, skipping OCR result", exc_info=True)
                continue

            if bh < 10:
                continue

            abs_bbox = [
                [float(pt[0]) + x0, float(pt[1]) + y0]
                for pt in cast(list[list[float]], bbox_raw)
            ]
            texts.append(
                {
                    "text": text,
                    "bbox": abs_bbox,
                    "confidence": confidence,
                    "rect": (x0 + local_x, y0 + local_y, bw, bh),
                }
            )

        texts.sort(
            key=lambda item: (
                to_int(cast(tuple[int, int, int, int], item.get("rect"))[1]),
                to_int(cast(tuple[int, int, int, int], item.get("rect"))[0]),
            )
        )
        detections.append(
            {
                "corner": corner,
                "texts": texts,
                "region": (x0, y0, x1, y1),
                "score": len(texts),
            }
        )

    detections.sort(key=lambda item: to_int(item.get("score"), 0), reverse=True)
    return detections


def determine_logo_area(
    detections: list[dict[str, object]],
    hint_position: str | None,
) -> dict[str, object] | None:
    """根据 OCR 检测结果确定 logo 区域 (含文字区域 + 图标区域).

    Args:
        detections: scan_corners_for_text 的返回结果.
        hint_position: 用户提示的角落位置 (可选).

    Returns:
        包含 corner, text_bbox, logo_bbox, icon_bbox, original_text 的字典,
        若未检测到有效 logo 则返回 None.
    """
    if not detections:
        return None

    by_corner: dict[str, dict[str, object]] = {}
    for item in detections:
        corner = to_str(item.get("corner"), "")
        if corner:
            by_corner[corner] = item

    preferred = _normalize_corner(hint_position or "") if hint_position else ""
    chosen: dict[str, object] | None = None
    if preferred:
        candidate = by_corner.get(preferred)
        if (
            candidate
            and isinstance(candidate.get("texts"), list)
            and candidate["texts"]
        ):
            chosen = candidate
        elif candidate:
            LOGGER.warning("hint_position=%s 未检测到文字, 自动回退其它角", preferred)

    if chosen is None:
        for item in detections:
            texts = item.get("texts")
            if isinstance(texts, list) and texts:
                chosen = item
                break

    if chosen is None:
        return None

    texts_raw = cast(list[dict[str, object]], chosen.get("texts", []))
    text_rects = [
        cast(tuple[int, int, int, int], entry["rect"])
        for entry in texts_raw
        if isinstance(entry.get("rect"), tuple)
    ]
    if not text_rects:
        return None

    xs = [rect[0] for rect in text_rects]
    ys = [rect[1] for rect in text_rects]
    x2s = [rect[0] + rect[2] for rect in text_rects]
    y2s = [rect[1] + rect[3] for rect in text_rects]

    text_x = min(xs)
    text_y = min(ys)
    text_w = max(x2s) - text_x
    text_h = max(y2s) - text_y

    region = cast(tuple[int, int, int, int], chosen["region"])
    rx0, ry0, rx1, ry1 = region
    pad = max(2, int(max(text_w, text_h) * 0.10))

    logo_x = max(rx0, text_x - int(text_w * 0.20) - pad)
    logo_y = max(ry0, text_y - int(text_h * 1.5) - pad)
    logo_x2 = min(rx1, text_x + text_w + int(text_w * 0.20) + pad)
    logo_y2 = min(ry1, text_y + text_h + pad)
    logo_w = max(1, logo_x2 - logo_x)
    logo_h = max(1, logo_y2 - logo_y)

    icon_x = max(logo_x, text_x - int(text_w * 0.15))
    icon_y = logo_y
    icon_x2 = min(logo_x2, text_x + text_w + int(text_w * 0.15))
    icon_y2 = max(icon_y + 1, text_y - pad)
    if icon_y2 <= icon_y:
        icon_y2 = icon_y + max(1, logo_h // 2)
    icon_w = max(1, icon_x2 - icon_x)
    icon_h = max(1, icon_y2 - icon_y)

    original_text = " ".join(
        to_str(entry.get("text"), "").strip() for entry in texts_raw
    )
    original_text = " ".join(original_text.split())

    return {
        "corner": to_str(chosen.get("corner"), ""),
        "text_bbox": (text_x, text_y, text_w, text_h),
        "logo_bbox": (logo_x, logo_y, logo_w, logo_h),
        "icon_bbox": (icon_x, icon_y, icon_w, icon_h),
        "original_text": original_text,
    }


def _normalize_corner(value: str) -> str:
    """标准化角落名称."""
    allowed = {"top-left", "top-right", "bottom-left", "bottom-right"}
    normalized = value.strip().lower()
    if normalized in allowed:
        return normalized
    return ""
