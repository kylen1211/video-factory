"""vf_narrative_planner - segment assembly ordering.
Author: Jimi
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from tools.common import JobManifest, TimelineManifest, load_config
from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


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


def _as_dict(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value  # type: ignore[return-value]
    return {}


def plan_assembly(job_dir: str) -> dict[str, Any]:
    """Plan final assembly order by sorting segments chronologically.

    Reads timeline_manifest.json, sorts all segments by video_clip.start_s,
    writes the sorted order back as assembly_order.

    Args:
        job_dir: Path to job directory containing timeline_manifest.json.

    Returns:
        Dict with assembly_order list and total_segments count.
    """
    resolved = Path(job_dir).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"job_dir does not exist: {resolved}")

    tm = TimelineManifest(str(resolved))
    manifest = tm.load()

    segments = manifest.get("segments", [])
    if not isinstance(segments, list):
        segments = []

    # Sort by video_clip.start_s (chronological order)
    def _sort_key(seg: dict[str, Any]) -> float:
        clip = _as_dict(seg.get("video_clip"))
        return _safe_float(clip.get("start_s"), 0.0)

    sorted_segments = sorted(
        [s for s in segments if isinstance(s, dict)],
        key=_sort_key,
    )

    assembly_order = [
        str(s.get("segment_id", "")) for s in sorted_segments if s.get("segment_id")
    ]

    # Write back to manifest via atomic write
    manifest["assembly_order"] = assembly_order
    tm._atomic_write(manifest)

    LOGGER.info(
        "Assembly order planned: %d segments, order=%s",
        len(assembly_order),
        assembly_order,
    )

    return {
        "assembly_order": assembly_order,
        "total_segments": len(assembly_order),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Narrative planner - segment assembly ordering"
    )
    _ = parser.add_argument("--job-dir", required=True)
    _ = parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    result = plan_assembly(str(args.job_dir))
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
