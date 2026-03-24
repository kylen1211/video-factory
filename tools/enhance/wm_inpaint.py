"""wm_inpaint — LaMa keyframe-clustered inpainting for watermark removal

Uses LaMa (Large Mask Inpainting) model with keyframe clustering
to efficiently remove watermarks from video while maintaining quality.

Algorithm:
  1. Extract all frames via ffmpeg
  2. Cluster frames by watermark region similarity (MSE threshold)
  3. Run LaMa on one representative keyframe per cluster
  4. Apply inpainted crops to all frames with alpha-blended mask
  5. Inject subtle texture noise to match surrounding grain
  6. Reassemble video with original audio

Validated quality: 9/10 on anime test (1080p, 25fps, fixed watermark).
Performance: ~0.38s per keyframe on CPU, ~45s for 10s test video.

Author: Jimi
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.common import FFMPEG_BIN, FFmpegError

LOGGER = logging.getLogger(__name__)

# ── Inpainting parameters (validated: 9/10 quality) ──────────
_MASK_PAD = 15  # padding around watermark for mask
_CTX_PAD = 40  # extra context padding for LaMa input
_CLUSTER_MSE_THRESHOLD = 50.0  # MSE threshold for frame clustering
_NOISE_STRENGTH = 0.3  # texture noise injection strength
_GAUSSIAN_KERNEL = (21, 21)  # mask feathering kernel
_GAUSSIAN_SIGMA = 7  # mask feathering sigma
_SOLID_CORE_MARGIN = 10  # margin for solid mask core


def is_lama_available() -> bool:
    """Check if LaMa inpainting model is installed"""
    try:
        from simple_lama_inpainting import SimpleLama  # noqa: F401

        return True
    except ImportError:
        return False


def _compute_regions(
    region: dict[str, int],
) -> dict[str, int]:
    """Compute mask and crop regions from detected watermark bbox

    Returns dict with mask_x/y/w/h, crop_x/y/w/h, mask_ox/oy (offset in crop).
    """
    x, y, w, h = region["x"], region["y"], region["width"], region["height"]

    mask_x = max(0, x - _MASK_PAD)
    mask_y = max(0, y - _MASK_PAD)
    mask_w = w + 2 * _MASK_PAD
    mask_h = h + 2 * _MASK_PAD

    crop_x = max(0, x - _MASK_PAD - _CTX_PAD)
    crop_y = max(0, y - _MASK_PAD - _CTX_PAD)
    crop_w = w + 2 * (_MASK_PAD + _CTX_PAD)
    crop_h = h + 2 * (_MASK_PAD + _CTX_PAD)

    return {
        "mask_x": mask_x,
        "mask_y": mask_y,
        "mask_w": mask_w,
        "mask_h": mask_h,
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "mask_ox": mask_x - crop_x,
        "mask_oy": mask_y - crop_y,
    }


def _create_feathered_mask(
    crop_w: int,
    crop_h: int,
    mask_ox: int,
    mask_oy: int,
    mask_w: int,
    mask_h: int,
) -> np.ndarray:
    """Create feathered binary mask for inpainting

    Returns uint8 array (crop_h, crop_w) with 255 in mask region,
    Gaussian-feathered edges, and solid core.
    """
    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    mask[mask_oy : mask_oy + mask_h, mask_ox : mask_ox + mask_w] = 255
    mask = cv2.GaussianBlur(mask, _GAUSSIAN_KERNEL, _GAUSSIAN_SIGMA)
    m = _SOLID_CORE_MARGIN
    mask[mask_oy + m : mask_oy + mask_h - m, mask_ox + m : mask_ox + mask_w - m] = 255
    return mask


def _cluster_frames(
    frames_dir: str,
    frame_files: list[str],
    mask_x: int,
    mask_y: int,
    mask_w: int,
    mask_h: int,
) -> list[tuple[int, int]]:
    """Cluster frames by watermark region MSE similarity

    Consecutive frames with similar watermark region are grouped.
    Returns list of (start_idx, end_idx) tuples.
    """
    clusters: list[tuple[int, int]] = []
    prev_crop: np.ndarray | None = None
    cluster_start = 0

    for i, fname in enumerate(frame_files):
        img = Image.open(Path(frames_dir) / fname)
        crop = np.array(
            img.crop((mask_x, mask_y, mask_x + mask_w, mask_y + mask_h)),
            dtype=np.float32,
        )

        if prev_crop is not None:
            mse = float(np.mean((crop - prev_crop) ** 2))
            if mse > _CLUSTER_MSE_THRESHOLD:
                clusters.append((cluster_start, i - 1))
                cluster_start = i
        prev_crop = crop

    clusters.append((cluster_start, len(frame_files) - 1))
    return clusters


def _sample_texture_noise(
    frame_arr: np.ndarray,
    mask_y: int,
    mask_h: int,
    mask_x: int,
    mask_w: int,
) -> np.ndarray:
    """Sample high-frequency noise from region below the watermark

    Extracts noise pattern by subtracting Gaussian-blurred version.
    Returns float32 array (mask_h, mask_w, 3).
    """
    sy = min(mask_y + mask_h + 10, frame_arr.shape[0] - mask_h - 1)
    region = frame_arr[sy : sy + mask_h, mask_x : mask_x + mask_w].astype(np.float32)
    blurred = cv2.GaussianBlur(region, (5, 5), 1.5)
    noise = region - blurred

    if noise.shape[0] != mask_h or noise.shape[1] != mask_w:
        noise = cv2.resize(noise, (mask_w, mask_h))
    return noise


def inpaint_watermark(
    input_video: str,
    output_video: str,
    region: dict[str, int],
) -> str:
    """LaMa keyframe-clustered watermark inpainting

    Args:
        input_video: path to input video with watermark
        output_video: path for output video (watermark removed)
        region: detected watermark region {x, y, width, height}

    Returns:
        output_video path

    Raises:
        ImportError: if simple_lama_inpainting is not installed
        FFmpegError: if frame extraction or reassembly fails
    """
    from simple_lama_inpainting import SimpleLama

    regions = _compute_regions(region)
    mask_x = regions["mask_x"]
    mask_y = regions["mask_y"]
    mask_w = regions["mask_w"]
    mask_h = regions["mask_h"]
    crop_x = regions["crop_x"]
    crop_y = regions["crop_y"]
    crop_w = regions["crop_w"]
    crop_h = regions["crop_h"]
    mask_ox = regions["mask_ox"]
    mask_oy = regions["mask_oy"]

    LOGGER.info(
        "[watermark_removal] inpaint: mask=(%d,%d,%dx%d) crop=(%d,%d,%dx%d)",
        mask_x,
        mask_y,
        mask_w,
        mask_h,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
    )

    work_dir = tempfile.mkdtemp(prefix="wm_inpaint_")
    frames_dir = str(Path(work_dir) / "frames")
    out_frames_dir = str(Path(work_dir) / "out_frames")
    Path(frames_dir).mkdir()
    Path(out_frames_dir).mkdir()

    try:
        # Step 1: Extract frames
        LOGGER.info("[watermark_removal] inpaint: extracting frames")
        cp = subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-i",
                input_video,
                "-q:v",
                "2",
                str(Path(frames_dir) / "frame_%04d.jpg"),
            ],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise FFmpegError("ffmpeg frame extraction", cp.returncode, cp.stderr)

        frame_files = sorted(
            f for f in Path(frames_dir).iterdir() if f.suffix == ".jpg"
        )
        frame_names = [f.name for f in frame_files]
        LOGGER.info(
            "[watermark_removal] inpaint: %d frames extracted", len(frame_names)
        )

        # Step 2: Cluster frames
        clusters = _cluster_frames(
            frames_dir, frame_names, mask_x, mask_y, mask_w, mask_h
        )
        LOGGER.info("[watermark_removal] inpaint: %d clusters", len(clusters))

        # Step 3: Create mask
        mask_full = _create_feathered_mask(
            crop_w, crop_h, mask_ox, mask_oy, mask_w, mask_h
        )
        mask_pil = Image.fromarray(mask_full).convert("L")

        # Step 4: Run LaMa on keyframes
        LOGGER.info("[watermark_removal] inpaint: running LaMa on keyframes")
        lama = SimpleLama()
        target_size = (crop_w, crop_h)
        keyframe_results: dict[int, Image.Image] = {}

        for ci, (s, e) in enumerate(clusters):
            mid = (s + e) // 2
            img = Image.open(Path(frames_dir) / frame_names[mid])
            crop_img = img.crop(
                (crop_x, crop_y, crop_x + crop_w, crop_y + crop_h)
            ).convert("RGB")

            result = lama(crop_img, mask_pil)
            # LaMa pads to multiple of 8; resize back to exact input size
            if result.size != target_size:
                result = result.resize(target_size, Image.Resampling.LANCZOS)
            keyframe_results[ci] = result

            if ci % 50 == 0 or ci == len(clusters) - 1:
                LOGGER.debug(
                    "[watermark_removal] inpaint: LaMa %d/%d", ci, len(clusters) - 1
                )

        LOGGER.info(
            "[watermark_removal] inpaint: LaMa done, %d keyframes processed",
            len(clusters),
        )

        # Step 5: Apply inpainted crops + texture noise to all frames
        alpha = mask_full.astype(np.float32) / 255.0
        alpha_3ch = np.stack([alpha] * 3, axis=-1)

        for ci, (s, e) in enumerate(clusters):
            crop_arr = np.array(keyframe_results[ci]).astype(np.float32)

            for fi in range(s, e + 1):
                img_arr = np.array(Image.open(Path(frames_dir) / frame_names[fi]))

                # Texture noise from this specific frame
                noise = _sample_texture_noise(img_arr, mask_y, mask_h, mask_x, mask_w)
                noisy_crop = crop_arr.copy()
                noisy_crop[mask_oy : mask_oy + mask_h, mask_ox : mask_ox + mask_w] += (
                    noise * _NOISE_STRENGTH
                )
                noisy_crop = np.clip(noisy_crop, 0, 255)

                # Alpha blend
                orig_crop = img_arr[
                    crop_y : crop_y + crop_h, crop_x : crop_x + crop_w
                ].astype(np.float32)
                blended = orig_crop * (1 - alpha_3ch) + noisy_crop * alpha_3ch
                img_arr[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w] = np.clip(
                    blended, 0, 255
                ).astype(np.uint8)

                Image.fromarray(img_arr).save(
                    Path(out_frames_dir) / frame_names[fi], quality=95
                )

        LOGGER.info(
            "[watermark_removal] inpaint: applied to %d frames", len(frame_names)
        )

        # Step 6: Reassemble video with audio
        Path(output_video).parent.mkdir(parents=True, exist_ok=True)

        # Get fps from input video
        probe_cp = subprocess.run(
            [
                "ffprobe",
                "-v",
                "0",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "csv=p=0",
                input_video,
            ],
            capture_output=True,
            text=True,
        )
        fps_str = probe_cp.stdout.strip() or "25/1"

        cp = subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-framerate",
                fps_str,
                "-i",
                str(Path(out_frames_dir) / "frame_%04d.jpg"),
                "-i",
                input_video,
                "-map",
                "0:v",
                "-map",
                "1:a?",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-c:a",
                "copy",
                "-pix_fmt",
                "yuv420p",
                output_video,
            ],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise FFmpegError("ffmpeg reassembly", cp.returncode, cp.stderr)

        LOGGER.info("[watermark_removal] inpaint: output saved to %s", output_video)
        return output_video

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
