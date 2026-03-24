from __future__ import annotations

from .schema import ScoreResult, load_scores_file, validate_scores
from .keywords import score_by_keywords

__all__ = [
    "FallbackStrategy",
    "KeywordStrategy",
    "LLMScorer",
    "LLMStrategy",
    "ScoringStrategy",
    "ScoreResult",
    "load_scores_file",
    "score_by_keywords",
    "validate_scores",
]


def __getattr__(name: str):
    if name == "LLMScorer":
        module = __import__("tools.scoring.llm_scorer", fromlist=["LLMScorer"])
        return module.LLMScorer
    if name in {
        "ScoringStrategy",
        "KeywordStrategy",
        "LLMStrategy",
        "FallbackStrategy",
    }:
        module = __import__("tools.scoring.strategies", fromlist=[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
