from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SCORE_DIMENSIONS = (
    "narrative_tension",
    "info_density",
    "visual_impact",
    "independence",
)

VALID_MOODS = frozenset(
    {
        "neutral",
        "tense",
        "calm",
        "exciting",
        "dramatic",
        "informative",
    }
)


def _clamp_score(value: int | float | str) -> int:
    try:
        return max(1, min(5, int(value)))
    except (TypeError, ValueError):
        return 1


@dataclass(frozen=True)
class ScoreResult:
    id: str
    scores: dict[str, int] = field(default_factory=dict)
    importance: int = 1
    summary: str = ""
    mood: str = "neutral"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scores": dict(self.scores),
            "importance": self.importance,
            "summary": self.summary,
            "mood": self.mood,
        }


def _parse_one(raw: dict[str, Any]) -> ScoreResult | None:
    sid = raw.get("id") or raw.get("scene_id")
    if not sid or not isinstance(sid, str):
        return None

    raw_scores = raw.get("scores")
    if not isinstance(raw_scores, dict):
        return None

    scores: dict[str, int] = {}
    for dim in SCORE_DIMENSIONS:
        raw_val = raw_scores.get(dim, 1)
        scores[dim] = _clamp_score(
            int(raw_val) if isinstance(raw_val, (int, float)) else 1
        )

    raw_imp = raw.get("importance", 1)
    importance = _clamp_score(int(raw_imp) if isinstance(raw_imp, (int, float)) else 1)
    summary = str(raw.get("summary", "")).strip()[:200]
    mood = str(raw.get("mood", "neutral")).strip().lower()
    if mood not in VALID_MOODS:
        mood = "neutral"

    return ScoreResult(
        id=str(sid).strip(),
        scores=scores,
        importance=importance,
        summary=summary,
        mood=mood,
    )


def validate_scores(raw_list: list[dict[str, Any]]) -> list[ScoreResult]:
    results: list[ScoreResult] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            LOGGER.warning("scores[%d] is not a dict, skipping", idx)
            continue
        parsed = _parse_one(item)
        if parsed is None:
            LOGGER.warning("scores[%d] invalid (id=%s), skipping", idx, item.get("id"))
            continue
        results.append(parsed)
    return results


def load_scores_file(path: str) -> list[ScoreResult] | None:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        LOGGER.warning("scores file not found: %s", resolved)
        return None

    try:
        text = resolved.read_text(encoding="utf-8")
        data = json.loads(text)
    except Exception as exc:
        LOGGER.warning("scores file parse error: %s — %s", resolved, exc)
        return None

    if isinstance(data, dict):
        data = data.get("scores", data.get("results", []))
    if not isinstance(data, list):
        LOGGER.warning("scores file root is not a list: %s", resolved)
        return None

    results = validate_scores(data)
    if not results:
        LOGGER.warning("scores file has no valid entries: %s", resolved)
        return None

    LOGGER.info("loaded %d scores from %s", len(results), resolved)
    return results
