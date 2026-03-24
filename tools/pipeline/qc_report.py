"""vf_qc_report - aggregate gate results into structured quality report.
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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.common import JobManifest, load_config
from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)

REPORT_FILE = "qc_report.json"


def _as_dict(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value  # type: ignore[return-value]
    return {}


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


def _count_gate_entries(gates: dict[str, Any], key: str) -> int:
    entries = gates.get(key, [])
    return len(entries) if isinstance(entries, list) else 0


def _build_alignment_section(
    metrics: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    gate_cfg = _as_dict(_as_dict(config.get("gates")).get("gate_alignment"))
    p95 = _safe_float(metrics.get("p95"))
    mean = _safe_float(metrics.get("mean"))
    p95_max = _safe_float(gate_cfg.get("p95_max_s"), 0.30)
    mean_max = _safe_float(gate_cfg.get("mean_max_s"), 0.15)

    verdict = "pass"
    if p95 > p95_max or mean > mean_max:
        verdict = "warn"

    return {
        "p95": p95,
        "mean": mean,
        "p90": _safe_float(metrics.get("p90")),
        "sample_count": int(_safe_float(metrics.get("sample_count"))),
        "verdict": verdict,
    }


def _build_consistency_section(
    metrics: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    gate_cfg = _as_dict(_as_dict(config.get("gates")).get("gate_consistency"))
    mean_score = _safe_float(metrics.get("mean"))
    min_score = _safe_float(gate_cfg.get("min_score"), 0.82)

    verdict = "pass" if mean_score >= min_score else "warn"

    return {
        "score": mean_score,
        "p90": _safe_float(metrics.get("p90")),
        "p95": _safe_float(metrics.get("p95")),
        "verdict": verdict,
    }


def _build_preflight_section(job_dir: Path) -> dict[str, Any]:
    report_path = job_dir / "preflight_report.json"
    if not report_path.exists():
        return {"overall": "not_run", "warnings": []}

    try:
        with report_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "overall": str(data.get("overall", "unknown")),
            "warnings": data.get("warnings", [])
            if isinstance(data.get("warnings"), list)
            else [],
        }
    except Exception:
        return {"overall": "error", "warnings": ["Failed to read preflight report"]}


def _collect_risk_items(
    alignment: dict[str, Any],
    consistency: dict[str, Any],
    preflight: dict[str, Any],
    gates: dict[str, Any],
) -> list[str]:
    risks: list[str] = []
    if alignment.get("verdict") == "warn":
        risks.append(f"Alignment P95={alignment.get('p95')} exceeds threshold")
    if consistency.get("verdict") == "warn":
        risks.append(f"Consistency score={consistency.get('score')} below minimum")
    if preflight.get("overall") == "fail":
        risks.append("Preflight check failed")
    if _count_gate_entries(gates, "failed") > 0:
        risks.append(f"{_count_gate_entries(gates, 'failed')} gate check(s) failed")
    return risks


def _collect_recommendations(
    alignment: dict[str, Any],
    consistency: dict[str, Any],
    preflight: dict[str, Any],
) -> list[str]:
    recs: list[str] = []
    if alignment.get("verdict") == "warn":
        recs.append("Consider re-running subtitle alignment or adjusting P95 threshold")
    if consistency.get("verdict") == "warn":
        recs.append("Review script-subtitle match; consider manual subtitle editing")
    for w in preflight.get("warnings", []):
        recs.append(f"Preflight: {w}")
    return recs


def generate_qc_report(job_dir: str) -> dict[str, Any]:
    resolved = Path(job_dir).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"job_dir does not exist: {resolved}")

    job = JobManifest(str(resolved))
    manifest = job.load()
    config = load_config()

    gates = _as_dict(manifest.get("gates"))
    metrics = _as_dict(gates.get("metrics"))

    gates_summary = {
        "passed": _count_gate_entries(gates, "passed"),
        "failed": _count_gate_entries(gates, "failed"),
        "warnings": _count_gate_entries(gates, "warnings"),
    }

    alignment_metrics = _as_dict(metrics.get("gate_alignment"))
    consistency_metrics = _as_dict(metrics.get("gate_consistency"))

    alignment = (
        _build_alignment_section(alignment_metrics, config)
        if alignment_metrics
        else {"p95": 0.0, "mean": 0.0, "verdict": "not_run"}
    )
    consistency = (
        _build_consistency_section(consistency_metrics, config)
        if consistency_metrics
        else {"score": 0.0, "verdict": "not_run"}
    )
    preflight = _build_preflight_section(resolved)

    risk_items = _collect_risk_items(alignment, consistency, preflight, gates)
    recommendations = _collect_recommendations(alignment, consistency, preflight)

    overall = "pass"
    if risk_items:
        overall = "warn"
    if gates_summary["failed"] > 0:
        overall = "fail"

    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "job_id": str(manifest.get("job_id", "")),
        "overall_verdict": overall,
        "gates_summary": gates_summary,
        "alignment": alignment,
        "consistency": consistency,
        "preflight": preflight,
        "risk_items": risk_items,
        "recommendations": recommendations,
    }

    report_path = resolved / REPORT_FILE
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    LOGGER.info("QC report generated: %s (verdict=%s)", report_path, overall)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="QC report - aggregate gate results")
    _ = parser.add_argument("--job-dir", required=True)
    _ = parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    result = generate_qc_report(str(args.job_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
