from __future__ import annotations

import re
import statistics
from typing import Any

from tools.scoring.schema import SCORE_DIMENSIONS, ScoreResult

_TENSION_KEYWORDS = (
    "urgent",
    "warning",
    "breaking",
    "suddenly",
    "dramatic",
    "critical",
    "突然",
    "警告",
    "关键",
    "震撼",
    "爆发",
    "紧急",
    "危险",
    "惊人",
    "意外",
    "冲突",
    "对抗",
    "激烈",
    "紧张",
    "悬念",
    "反转",
    "颠覆",
    "揭秘",
    "真相",
    "曝光",
    "独家",
    "重磅",
    "最新",
    "首次",
    "重大",
    "惊爆",
    "崩溃",
    "失控",
    "逆转",
    "转折",
)

_VISUAL_KEYWORDS = (
    "reveal",
    "visual",
    "impact",
    "explosion",
    "shocking",
    "highlight",
    "展示",
    "画面",
    "冲击",
    "镜头",
    "特写",
    "壮观",
    "震撼",
    "惊艳",
    "精彩",
    "高清",
    "慢动作",
    "航拍",
    "俯瞰",
    "全景",
    "对比",
    "变化",
    "转变",
    "效果",
    "场面",
    "视觉",
)


def _clamp_score(value: float) -> int:
    return max(1, min(5, int(round(value))))


def _score_narrative_tension(text: str) -> int:
    punct_hits = text.count("!") + text.count("?") + text.count("！") + text.count("？")
    lowered = text.lower()
    keyword_hits = sum(
        1 for word in _TENSION_KEYWORDS if word in lowered or word in text
    )
    emphasis = 1 if re.search(r"\b[A-Z]{3,}\b", text) else 0
    raw_score = 1 + min(4, punct_hits // 2 + keyword_hits + emphasis)
    return _clamp_score(float(raw_score))


def _score_info_density(text: str) -> int:
    char_count = len(text)
    numeric_tokens = len(re.findall(r"\d+(?:\.\d+)?", text))
    token_count = len(re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text))

    raw_score = 1.0
    raw_score += min(2.0, char_count / 90.0)
    raw_score += min(1.5, numeric_tokens * 0.6)
    raw_score += min(1.0, token_count / 60.0)
    return _clamp_score(raw_score)


def _score_visual_impact(text: str, duration_s: float) -> int:
    lowered = text.lower()
    keyword_hits = sum(
        1 for word in _VISUAL_KEYWORDS if word in lowered or word in text
    )

    duration_bonus = 0.0
    if 2.0 <= duration_s <= 8.0:
        duration_bonus = 2.0
    elif 8.0 < duration_s <= 18.0:
        duration_bonus = 1.2
    elif duration_s > 18.0:
        duration_bonus = 0.6

    raw_score = 1.0 + duration_bonus + min(2.0, keyword_hits)
    return _clamp_score(raw_score)


def _score_independence(duration_s: float, median_duration_s: float) -> int:
    if median_duration_s <= 0:
        return 3

    diff_ratio = abs(duration_s - median_duration_s) / median_duration_s
    if diff_ratio <= 0.15:
        return 5
    if diff_ratio <= 0.35:
        return 4
    if diff_ratio <= 0.60:
        return 3
    if diff_ratio <= 0.90:
        return 2
    return 1


def score_by_keywords(segments: list[dict[str, Any]]) -> list[ScoreResult]:
    durations = [
        max(
            0.0,
            float(s.get("duration_s") or 0)
            or (float(s.get("end_s") or 0) - float(s.get("start_s") or 0)),
        )
        for s in segments
    ]
    median_dur = statistics.median(durations) if durations else 0.0

    results: list[ScoreResult] = []
    for idx, seg in enumerate(segments):
        text = str(seg.get("text") or seg.get("transcript") or "").strip()
        duration_s = durations[idx] if idx < len(durations) else 0.0
        scene_id = str(
            seg.get("scene_id") or seg.get("id") or f"S{idx + 1:03d}"
        ).strip()

        nt = _score_narrative_tension(text)
        info = _score_info_density(text)
        vi = _score_visual_impact(text, duration_s)
        ind = _score_independence(duration_s, median_dur)
        importance = _clamp_score((nt + info + vi + ind) / 4.0)

        results.append(
            ScoreResult(
                id=scene_id,
                scores={
                    "narrative_tension": nt,
                    "info_density": info,
                    "visual_impact": vi,
                    "independence": ind,
                },
                importance=importance,
                summary=text[:120].strip() + ("..." if len(text) > 120 else ""),
                mood="neutral",
            )
        )

    return results
