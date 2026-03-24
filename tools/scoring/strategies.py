from __future__ import annotations

"""Scoring strategy protocol and implementations."""

from typing import Any, Protocol, runtime_checkable

from .schema import ScoreResult


@runtime_checkable
class ScoringStrategy(Protocol):
    def score(self, segments: list[dict[str, Any]]) -> list[ScoreResult]: ...

    @property
    def name(self) -> str: ...


class KeywordStrategy:
    def __init__(self) -> None:
        self.last_scored_by_llm = 0
        self.last_scored_by_keywords = 0

    @property
    def name(self) -> str:
        return "keywords"

    def score(self, segments: list[dict[str, Any]]) -> list[ScoreResult]:
        from .keywords import score_by_keywords

        results = score_by_keywords(segments)
        self.last_scored_by_llm = 0
        self.last_scored_by_keywords = len(results)
        return results


class LLMStrategy:
    def __init__(
        self,
        model: str,
        batch_size: int = 25,
        max_retries: int = 2,
        timeout: int = 120,
    ) -> None:
        llm_module = __import__("tools.scoring.llm_scorer", fromlist=["LLMScorer"])
        LLMScorer = llm_module.LLMScorer

        self.batch_size = max(1, int(batch_size))
        self.scorer = LLMScorer(
            model=model,
            batch_size=self.batch_size,
            max_retries=max_retries,
            timeout=timeout,
        )
        self.last_scored_by_llm = 0
        self.last_scored_by_keywords = 0

    @property
    def name(self) -> str:
        return "llm"

    def score(self, segments: list[dict[str, Any]]) -> list[ScoreResult]:
        results = self.scorer.score_all(segments)
        self.last_scored_by_llm = len(results)
        self.last_scored_by_keywords = 0
        return results


class FallbackStrategy:
    def __init__(
        self,
        llm_strategy: LLMStrategy,
        keyword_strategy: KeywordStrategy,
    ) -> None:
        self.llm_strategy = llm_strategy
        self.keyword_strategy = keyword_strategy
        self.last_scored_by_llm = 0
        self.last_scored_by_keywords = 0

    @property
    def name(self) -> str:
        return "fallback"

    def score(self, segments: list[dict[str, Any]]) -> list[ScoreResult]:
        if not segments:
            self.last_scored_by_llm = 0
            self.last_scored_by_keywords = 0
            return []

        results: list[ScoreResult] = []
        llm_count = 0
        keyword_count = 0
        batch_size = self.llm_strategy.batch_size

        for offset in range(0, len(segments), batch_size):
            batch = segments[offset : offset + batch_size]
            try:
                batch_scores = self.llm_strategy.scorer.score_batch(batch)
                results.extend(batch_scores)
                llm_count += len(batch_scores)
            except Exception:
                batch_scores = self.keyword_strategy.score(batch)
                results.extend(batch_scores)
                keyword_count += len(batch_scores)

        self.last_scored_by_llm = llm_count
        self.last_scored_by_keywords = keyword_count
        return results
