from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .schema import ScoreResult, validate_scores


class LLMScoringError(RuntimeError):
    pass


class LLMScorer:
    def __init__(
        self,
        model: str,
        batch_size: int = 25,
        max_retries: int = 2,
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max(0, int(max_retries))
        self.timeout = max(1, int(timeout))
        self._system_prompt, self._user_prompt_template = self._load_prompt_template()

    def score_batch(self, segments: list[dict[str, Any]]) -> list[ScoreResult]:
        normalized_segments = self._normalize_segments(segments)
        if not normalized_segments:
            return []

        expected_ids = [str(item["id"]) for item in normalized_segments]
        base_user_prompt = self._user_prompt_template.replace(
            "{{scenes_json}}",
            json.dumps(normalized_segments, ensure_ascii=False, indent=2),
        )

        error_context = ""
        for _ in range(self.max_retries + 1):
            user_prompt = base_user_prompt
            if error_context:
                user_prompt = (
                    f"{base_user_prompt}\n\n"
                    "上一次输出解析失败。仅输出严格 JSON 数组，不要 markdown。\n"
                    f"错误信息: {error_context}"
                )

            try:
                payload = self._call_llm(user_prompt)
                parsed = self._parse_response_json(payload)
                validated = validate_scores(parsed)
                self._validate_batch_alignment(validated, expected_ids)
                return validated
            except Exception as exc:
                error_context = str(exc)

        raise LLMScoringError(f"llm scoring failed after retries: {error_context}")

    def score_all(self, segments: list[dict[str, Any]]) -> list[ScoreResult]:
        if not segments:
            return []

        all_results: list[ScoreResult] = []
        for offset in range(0, len(segments), self.batch_size):
            batch = segments[offset : offset + self.batch_size]
            batch_results = self.score_batch(batch)
            all_results.extend(batch_results)
        return all_results

    def _call_llm(self, user_prompt: str) -> str:
        try:
            litellm = __import__("litellm")
            completion = litellm.completion
        except ModuleNotFoundError as exc:
            raise LLMScoringError("litellm is required for llm strategy") from exc

        response = completion(
            model=self.model,
            timeout=self.timeout,
            temperature=0,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMScoringError("llm returned empty choices")

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", "") if message is not None else ""
        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text_parts.append(str(item.get("text") or ""))
                else:
                    text_parts.append(str(item))
            content = "".join(text_parts)

        if not isinstance(content, str) or not content.strip():
            raise LLMScoringError("llm returned empty content")
        return content.strip()

    def _load_prompt_template(self) -> tuple[str, str]:
        prompt_path = Path(__file__).resolve().parent / "prompts" / "scene_scoring.md"
        if not prompt_path.exists():
            raise FileNotFoundError(f"prompt template not found: {prompt_path}")

        text = prompt_path.read_text(encoding="utf-8")
        blocks = re.findall(r"```\n(.*?)\n```", text, flags=re.DOTALL)
        if len(blocks) < 2:
            raise ValueError(
                "scene_scoring.md must contain system and user prompt blocks"
            )
        return blocks[0].strip(), blocks[1].strip()

    def _normalize_segments(
        self, segments: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for idx, segment in enumerate(segments):
            scene_id = str(
                segment.get("id") or segment.get("scene_id") or f"S{idx + 1:03d}"
            ).strip()
            text = str(segment.get("text") or segment.get("transcript") or "").strip()
            start_s = self._safe_float(segment.get("start_s"))
            end_s = self._safe_float(segment.get("end_s"))
            duration_raw = segment.get("duration_s")
            duration_s = self._safe_float(duration_raw)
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

    def _parse_response_json(self, content: str) -> list[dict[str, Any]]:
        candidate = content.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL)
        if fenced:
            candidate = fenced.group(1).strip()

        if not candidate.startswith("["):
            start_idx = candidate.find("[")
            end_idx = candidate.rfind("]")
            if start_idx >= 0 and end_idx > start_idx:
                candidate = candidate[start_idx : end_idx + 1].strip()

        data = json.loads(candidate)
        if not isinstance(data, list):
            raise LLMScoringError("llm output root must be a JSON array")
        return data

    def _validate_batch_alignment(
        self,
        validated: list[ScoreResult],
        expected_ids: list[str],
    ) -> None:
        if len(validated) != len(expected_ids):
            raise LLMScoringError(
                f"validated results count mismatch: expected={len(expected_ids)}, got={len(validated)}"
            )

        expected_set = set(expected_ids)
        got_set = {item.id for item in validated}
        if got_set != expected_set:
            missing = sorted(expected_set - got_set)
            extra = sorted(got_set - expected_set)
            raise LLMScoringError(
                f"result ids mismatch: missing={missing}, extra={extra}"
            )

    @staticmethod
    def _safe_float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
