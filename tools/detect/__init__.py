"""detect — 检测层 (logo OCR 检测等).

Author: Jimi
"""

from tools.detect.logo import (
    bbox_to_rect,
    determine_logo_area,
    extract_first_frame,
    get_easyocr_reader,
    scan_corners_for_text,
)

__all__ = [
    "bbox_to_rect",
    "determine_logo_area",
    "extract_first_frame",
    "get_easyocr_reader",
    "scan_corners_for_text",
]
