from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)

from tools.common import load_config
from tools.scoring.strategies import (
    FallbackStrategy,
    KeywordStrategy,
    LLMStrategy,
    ScoringStrategy,
)

LOGGER = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config_path() -> Path:
    return _project_root() / "config.json"


def _load_default_model() -> str:
    config = load_config(str(_default_config_path()))
    scene_map = config.get("scene_map") if isinstance(config, dict) else {}
    if isinstance(scene_map, dict):
        model = scene_map.get("llm_model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return "gpt-4o-mini"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_segments(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, segment in enumerate(raw, start=1):
        if not isinstance(segment, dict):
            continue
        scene_id = str(
            segment.get("id") or segment.get("scene_id") or f"S{idx:03d}"
        ).strip()
        text = str(segment.get("text") or segment.get("transcript") or "").strip()
        start_s = _safe_float(segment.get("start_s"))
        end_s = _safe_float(segment.get("end_s"))
        duration_s = _safe_float(segment.get("duration_s"))
        if duration_s <= 0 and end_s > start_s:
            duration_s = round(end_s - start_s, 3)
        normalized.append(
            {
                "id": scene_id,
                "text": text,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": duration_s,
            }
        )
    return normalized


def _load_segments_from_job(job_dir: Path) -> list[dict[str, Any]]:
    manifest_path = job_dir / "job.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"job manifest not found: {manifest_path}")

    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError(f"invalid job manifest root: {manifest_path}")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("job.json missing artifacts")

    raw_segments = artifacts.get("scene_segments")
    if isinstance(raw_segments, list) and raw_segments:
        return _normalize_segments(raw_segments)

    split_path_raw = artifacts.get("scene_split_path")
    split_path = Path(str(split_path_raw)).expanduser() if split_path_raw else None
    if split_path is not None:
        if not split_path.is_absolute():
            split_path = (job_dir / split_path).resolve()
        if split_path.exists():
            split_json = _read_json(split_path)
            if isinstance(split_json, dict):
                scene_segments = split_json.get("scene_segments")
                if isinstance(scene_segments, list) and scene_segments:
                    return _normalize_segments(scene_segments)

    raise ValueError("no scene segments found in job.json artifacts")


def _load_segments_from_file(path: Path) -> list[dict[str, Any]]:
    data = _read_json(path)
    if isinstance(data, dict):
        source = (
            data.get("scene_segments") or data.get("segments") or data.get("scenes")
        )
    else:
        source = data

    if not isinstance(source, list):
        raise ValueError(f"segments file root must be array/object with array: {path}")

    segments = _normalize_segments([item for item in source if isinstance(item, dict)])
    if not segments:
        raise ValueError(f"no valid segments found: {path}")
    return segments


def _build_strategy(
    strategy_name: str,
    model: str,
    batch_size: int,
    max_retries: int,
    timeout: int,
) -> ScoringStrategy:
    keyword_strategy = KeywordStrategy()
    if strategy_name == "keywords":
        return keyword_strategy

    llm_strategy = LLMStrategy(
        model=model,
        batch_size=batch_size,
        max_retries=max_retries,
        timeout=timeout,
    )
    if strategy_name == "llm":
        return llm_strategy
    return FallbackStrategy(
        llm_strategy=llm_strategy, keyword_strategy=keyword_strategy
    )


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone LLM scoring CLI for scene segments"
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    _ = source_group.add_argument(
        "--job-dir", type=str, help="Job directory containing job.json"
    )
    _ = source_group.add_argument(
        "--segments-file", type=str, help="Standalone segments JSON file"
    )

    _ = parser.add_argument("--output", type=str, help="Output score file path")
    _ = parser.add_argument(
        "--strategy",
        choices=["llm", "keywords", "fallback"],
        default="fallback",
        help="Scoring strategy",
    )
    _ = parser.add_argument("--model", type=str, default=None, help="LLM model name")
    _ = parser.add_argument("--batch-size", type=int, default=25, help="LLM batch size")
    _ = parser.add_argument(
        "--max-retries", type=int, default=2, help="Retries for invalid LLM output"
    )
    _ = parser.add_argument(
        "--timeout", type=int, default=120, help="LLM request timeout (seconds)"
    )
    _ = parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and write keyword-based mock scores without calling any LLM",
    )
    _ = parser.add_argument(
        "--stats", action="store_true", help="Print scoring statistics"
    )
    _ = parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging"
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    start_ts = time.monotonic()
    model = (args.model or _load_default_model()).strip()

    if args.segments_file:
        segments_path = Path(args.segments_file).expanduser().resolve()
        output_path = Path(args.output).expanduser().resolve() if args.output else None
        if output_path is None:
            raise ValueError("--output is required when using --segments-file")
        segments = _load_segments_from_file(segments_path)
    else:
        job_dir = Path(args.job_dir).expanduser().resolve()
        output_path = (
            Path(args.output).expanduser().resolve()
            if args.output
            else (job_dir / "llm_scores.json").resolve()
        )
        segments = _load_segments_from_job(job_dir)

    if args.dry_run:
        dry_strategy = KeywordStrategy()
        score_results = dry_strategy.score(segments)
        scored_by_llm = 0
        scored_by_keywords = len(score_results)
    else:
        strategy = _build_strategy(
            strategy_name=args.strategy,
            model=model,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            timeout=args.timeout,
        )
        score_results = strategy.score(segments)
        scored_by_llm = int(getattr(strategy, "last_scored_by_llm", 0))
        scored_by_keywords = int(getattr(strategy, "last_scored_by_keywords", 0))

    payload = {
        "metadata": {
            "strategy": args.strategy,
            "model": model,
            "total_segments": len(segments),
            "scored_by_llm": scored_by_llm,
            "scored_by_keywords": scored_by_keywords,
            "duration_s": round(time.monotonic() - start_ts, 3),
            "dry_run": bool(args.dry_run),
        },
        "scores": [score.to_dict() for score in score_results],
    }
    _write_json(output_path, payload)

    if args.stats:
        print(json.dumps(payload["metadata"], ensure_ascii=False, indent=2))
    else:
        LOGGER.info("wrote %d scores to %s", len(score_results), output_path)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        LOGGER.error("scoring cli failed: %s", exc)
        raise SystemExit(1)
