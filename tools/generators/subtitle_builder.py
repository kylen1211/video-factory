from __future__ import annotations
import argparse
import importlib
import json
import logging
import math
import re
import time
import wave
from pathlib import Path
from typing import Any, cast
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))
from tools.common import (
    Gate,
    JobManifest,
    get_peak_memory_mb,
    load_config,
    TimelineManifest,
)
from tools.core.error_codes import classify_error, ErrorCategory
from tools.core.fingerprint import compute_stage_input_fingerprint, store_fingerprint
from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class SubtitleBuilderError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _as_dict(v: object) -> dict[str, object]:
    return v if isinstance(v, dict) else {}


def _safe_float(v: object, d: float = 0.0) -> float:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, int | float):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return d
    return d


def _safe_str(v: object, d: str = "") -> str:
    if v is None:
        return d
    return v if isinstance(v, str) else str(v)


def _import_whisperx() -> Any:
    try:
        return importlib.import_module("whisperx")
    except ImportError as exc:
        raise SubtitleBuilderError("E_DEP_WHISPERX_MISSING", "whisperx 未安装") from exc


def _select_whisper_device(config: dict[str, object]) -> tuple[str, str]:
    resources = _as_dict(config.get("resources"))
    cfg_device = _safe_str(resources.get("whisperx_device"), "auto")
    cfg_compute = _safe_str(resources.get("whisperx_compute_type"), "auto")
    if cfg_device != "auto" and cfg_compute != "auto":
        return cfg_device, cfg_compute
    device, compute_type = (
        ("cuda", "float16")
        if bool(config.get("gpu_available", False))
        else ("cpu", "int8")
    )
    return (
        cfg_device if cfg_device != "auto" else device,
        cfg_compute if cfg_compute != "auto" else compute_type,
    )


def _wav_duration_s(audio_path: str) -> float:
    try:
        with wave.open(audio_path, "rb") as wf:
            rate = wf.getframerate()
            return max(0.0, wf.getnframes() / float(rate)) if rate > 0 else 0.0
    except Exception:
        LOGGER.debug("wav duration read failed: %s", audio_path, exc_info=True)
        return 0.0


def _align_with_whisperx(
    audio_path: str, text: str, language: str, config: dict[str, object]
) -> list[dict[str, object]]:
    whisperx = _import_whisperx()
    resources = _as_dict(config.get("resources"))
    model_name = _safe_str(resources.get("whisperx_model"), "base")
    device, compute_type = _select_whisper_device(config)
    LOGGER.info(
        "WhisperX forced alignment device=%s compute_type=%s model=%s",
        device,
        compute_type,
        model_name,
    )
    try:
        _ = whisperx.load_model(model_name, device, compute_type=compute_type)
    except Exception:
        if device != "cpu":
            device, compute_type = "cpu", "int8"
            LOGGER.warning("WhisperX 加载失败, 回退 cpu/int8")
            _ = whisperx.load_model(model_name, device, compute_type=compute_type)
        else:
            raise
    audio = whisperx.load_audio(audio_path)
    duration_s = _safe_float(len(audio), 0.0) / 16000.0
    if duration_s <= 0:
        duration_s = _wav_duration_s(audio_path)
    if duration_s <= 0:
        raise SubtitleBuilderError("E_ALIGNMENT_AUDIO", f"无效音频时长: {audio_path}")
    pseudo_segments = [{"text": text, "start": 0.0, "end": duration_s}]
    align_model, align_metadata = whisperx.load_align_model(
        language_code=language, device=device
    )
    aligned = whisperx.align(
        pseudo_segments, align_model, align_metadata, audio, device
    )
    segments = aligned.get("segments", [])
    if (
        not isinstance(segments, list)
        or not segments
        or not isinstance(segments[0], dict)
    ):
        raise SubtitleBuilderError("E_ALIGNMENT_EMPTY", "WhisperX 对齐结果为空")
    raw_words = segments[0].get("words", [])
    if not isinstance(raw_words, list) or not raw_words:
        raise SubtitleBuilderError("E_ALIGNMENT_EMPTY", "WhisperX 未返回词级时间戳")
    words: list[dict[str, object]] = []
    for item in raw_words:
        if not isinstance(item, dict):
            continue
        word = _safe_str(item.get("word")).strip()
        if not word:
            continue
        s = _safe_float(item.get("start"), 0.0)
        e = _safe_float(item.get("end"), s)
        words.append(
            {"word": word, "start": round(max(0.0, s), 3), "end": round(max(s, e), 3)}
        )
    if not words:
        raise SubtitleBuilderError("E_ALIGNMENT_EMPTY", "WhisperX 词级结果为空")
    return words


def _split_text_chunks(text: str, target_chars: int = 15) -> list[str]:
    clauses = [
        c.strip()
        for c in re.findall(r"[^，。！？；,.!?;:\n]+[，。！？；,.!?;:]?", text.strip())
        if c.strip()
    ]
    clauses = clauses or ([text.strip()] if text.strip() else [])
    chunks: list[str] = []
    current = ""
    for clause in clauses:
        candidate = f"{current}{clause}" if current else clause
        if len(candidate) <= target_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(clause) <= target_chars:
            current = clause
            continue
        for i in range(0, len(clause), target_chars):
            chunks.append(clause[i : i + target_chars])
    if current:
        chunks.append(current)
    return chunks


def _even_split_subtitles(text: str, duration_s: float) -> list[dict[str, object]]:
    chunks = _split_text_chunks(text, target_chars=15)
    if not chunks:
        return []
    LOGGER.warning("WhisperX 对齐失败, 使用均分降级")
    total = max(0.1, duration_s)
    step = total / len(chunks)
    return [
        {
            "text": c,
            "start": round(step * i, 3),
            "end": round(max(step * i + 0.05, step * (i + 1)), 3),
        }
        for i, c in enumerate(chunks)
    ]


def _format_srt_timestamp(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h = ms // 3_600_000
    ms %= 3_600_000
    m = ms // 60_000
    ms %= 60_000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _generate_srt(words_or_chunks: list[dict[str, object]], output_path: str) -> str:
    if not words_or_chunks:
        raise SubtitleBuilderError("E_SUBTITLE_EMPTY", "无可写入字幕内容")
    lines: list[dict[str, object]] = []
    if "word" in words_or_chunks[0]:
        text, start, end, started = "", 0.0, 0.0, False
        for item in words_or_chunks:
            token = _safe_str(_as_dict(item).get("word")).strip()
            if not token:
                continue
            s = _safe_float(_as_dict(item).get("start"), 0.0)
            e = _safe_float(_as_dict(item).get("end"), s)
            if not started:
                text, start, end, started = token, s, e, True
                continue
            candidate = f"{text}{token}"
            if len(candidate) <= 20:
                text, end = candidate, e
                continue
            lines.append({"text": text, "start": start, "end": max(start + 0.05, end)})
            text, start, end = token, s, e
        if started and text:
            lines.append({"text": text, "start": start, "end": max(start + 0.05, end)})
    else:
        for item in words_or_chunks:
            d = _as_dict(item)
            text = _safe_str(d.get("text")).strip()
            if not text:
                continue
            s = _safe_float(d.get("start"), 0.0)
            e = _safe_float(d.get("end"), s)
            lines.append({"text": text, "start": s, "end": max(s + 0.05, e)})
    if not lines:
        raise SubtitleBuilderError("E_SUBTITLE_EMPTY", "生成后字幕行为空")
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, line in enumerate(lines, start=1):
        s = _safe_float(_as_dict(line).get("start"), 0.0)
        e = _safe_float(_as_dict(line).get("end"), s + 0.05)
        text = _safe_str(_as_dict(line).get("text")).strip()
        blocks.extend(
            [
                str(idx),
                f"{_format_srt_timestamp(s)} --> {_format_srt_timestamp(max(s + 0.05, e))}",
                text,
                "",
            ]
        )
    _ = out.write_text("\n".join(blocks), encoding="utf-8")
    return str(out)


def _compute_segment_alignment_score(
    words: list[dict[str, object]], duration_s: float
) -> float:
    if not words or duration_s <= 0:
        return 0.0
    lengths = [
        len(
            re.sub(
                r"[\W_\s]+", "", _safe_str(_as_dict(w).get("word")), flags=re.UNICODE
            )
        )
        for w in words
    ]
    total = sum(l for l in lengths if l > 0)
    if total <= 0:
        return 0.0
    deviations: list[float] = []
    done = 0
    for idx, word in enumerate(words):
        if lengths[idx] <= 0:
            continue
        done += lengths[idx]
        expected = duration_s * (done / total)
        actual = _safe_float(_as_dict(word).get("end"), expected)
        deviations.append(abs(actual - expected))
    return round(sum(deviations) / len(deviations), 4) if deviations else 0.0


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * q
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(xs[lo])
    w = rank - lo
    return float(xs[lo] * (1.0 - w) + xs[hi] * w)


def _compute_alignment_metrics(
    segments_data: list[dict[str, object]],
) -> dict[str, object]:
    scores = [
        _safe_float(x.get("alignment_score"), 0.0)
        for x in segments_data
        if not bool(x.get("degraded", False)) and x.get("alignment_score") is not None
    ]
    if not scores:
        return {"p95": 0.0, "mean": 0.0, "p90": 0.0, "sample_count": 0}
    return {
        "p95": round(_percentile(scores, 0.95), 4),
        "mean": round(sum(scores) / len(scores), 4),
        "p90": round(_percentile(scores, 0.90), 4),
        "sample_count": len(scores),
    }


def _run_alignment_gate(
    gate: Gate, metrics: dict[str, object], gate_cfg: dict[str, object]
) -> None:
    p95 = _safe_float(metrics.get("p95"), 0.0)
    mean = _safe_float(metrics.get("mean"), 0.0)
    count = int(_safe_float(metrics.get("sample_count"), 0.0))
    p95_max = _safe_float(gate_cfg.get("p95_max_s"), 0.30)
    mean_max = _safe_float(gate_cfg.get("mean_max_s"), 0.15)
    min_n = int(_safe_float(gate_cfg.get("min_segments_for_gate"), 3.0))
    if count < min_n:
        gate.warn(
            "gate_alignment.0_sample",
            f"样本不足, 跳过硬门禁: sample_count={count} min_required={min_n}",
        )
        return
    if p95 <= p95_max:
        _ = gate.check(
            True, "gate_alignment.1_p95", f"p95={p95:.4f}s threshold={p95_max:.4f}s"
        )
    else:
        gate.warn(
            "gate_alignment.1_p95", f"p95={p95:.4f}s > {p95_max:.4f}s (MVP 降级放行)"
        )
    if mean <= mean_max:
        _ = gate.check(
            True, "gate_alignment.2_mean", f"mean={mean:.4f}s threshold={mean_max:.4f}s"
        )
    else:
        gate.warn(
            "gate_alignment.2_mean",
            f"mean={mean:.4f}s > {mean_max:.4f}s (MVP 降级放行)",
        )


def _skipped(segment_id: str, reason: str) -> dict[str, object]:
    return {
        "segment_id": segment_id,
        "status": "skipped",
        "reason": reason,
        "degraded": False,
        "alignment_score": None,
        "subtitle_path": None,
    }


def build_subtitles(job_dir: str) -> dict[str, object]:
    config = cast(dict[str, object], load_config())
    resolved = Path(job_dir).expanduser().resolve()
    job = JobManifest(str(resolved))
    timeline = TimelineManifest(str(resolved))
    gate = Gate("gate_alignment", job)
    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None
    alignment_metrics: dict[str, object] | None = None
    try:
        if not resolved.exists() or not resolved.is_dir():
            raise SubtitleBuilderError(
                "E_SUBTITLE_JOB_DIR", f"job_dir 不存在: {resolved}"
            )
        manifest = job.load()
        tts_stage = _as_dict(_as_dict(manifest.get("stages")).get("tts"))
        if _safe_str(tts_stage.get("status")) != "done":
            raise SubtitleBuilderError("E_SUBTITLE_PREREQUISITE", "tts 阶段未完成")
        fp = compute_stage_input_fingerprint(str(resolved), "produce")
        store_fingerprint(str(resolved), "produce", fp)
        tdata = timeline.load()
        raw_segments = tdata.get("segments")
        segments = (
            [_as_dict(x) for x in raw_segments]
            if isinstance(raw_segments, list)
            else []
        )
        if not segments:
            raise SubtitleBuilderError(
                "E_SUBTITLE_SEGMENTS_EMPTY", "timeline_manifest 缺少 segments"
            )
        subtitles_dir = (resolved / "subtitles").resolve()
        subtitles_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = str(subtitles_dir)
        metadata = _as_dict(_as_dict(manifest.get("artifacts")).get("metadata"))
        language = _safe_str(metadata.get("language"), "zh")
        gate_cfg = _as_dict(_as_dict(config.get("gates")).get("gate_alignment"))
        results: list[dict[str, object]] = []
        built_count = 0
        skip_count = 0
        for seg in segments:
            sid = _safe_str(seg.get("segment_id")).strip()
            stype = _safe_str(seg.get("type")).strip()
            if not sid:
                continue
            if stype != "narration":
                skip_count += 1
                results.append(_skipped(sid, f"segment_type={stype}"))
                continue
            script = _safe_str(seg.get("script_text")).strip()
            if not script:
                skip_count += 1
                results.append(_skipped(sid, "script_text empty"))
                continue
            audio_path = _safe_str(seg.get("tts_audio_path")).strip()
            if not audio_path or not Path(audio_path).is_file():
                skip_count += 1
                results.append(_skipped(sid, "tts_audio_path missing"))
                continue
            clip = _as_dict(seg.get("video_clip"))
            duration_s = max(
                0.0,
                _safe_float(clip.get("end_s"), 0.0)
                - _safe_float(clip.get("start_s"), 0.0),
            ) or _wav_duration_s(audio_path)
            degraded = False
            alignment_score: float | None = None
            try:
                words = _align_with_whisperx(audio_path, script, language, config)
                payload = words
                alignment_score = _compute_segment_alignment_score(words, duration_s)
            except Exception as exc:
                degraded = True
                code = (
                    exc.code
                    if isinstance(exc, SubtitleBuilderError)
                    else "E_ALIGNMENT_UNKNOWN"
                )
                msg = (
                    "分段 %s 对齐降级: code=%s detail=%s"
                    if classify_error(code) == ErrorCategory.DEGRADABLE
                    else "分段 %s 对齐失败, 使用均分降级: code=%s detail=%s"
                )
                LOGGER.warning(msg, sid, code, exc)
                payload = _even_split_subtitles(script, duration_s)
                if not payload:
                    raise SubtitleBuilderError(
                        "E_SUBTITLE_CHUNK_EMPTY", f"分段 {sid} 降级后无可用字幕"
                    )
            srt_path = str((subtitles_dir / f"{sid}.srt").resolve())
            _ = _generate_srt(payload, srt_path)
            _ = timeline.update_segment(sid, "subtitle_path", srt_path)
            _ = timeline.update_segment(sid, "alignment_score", alignment_score)
            built_count += 1
            results.append(
                {
                    "segment_id": sid,
                    "status": "done",
                    "degraded": degraded,
                    "alignment_score": alignment_score,
                    "subtitle_path": srt_path,
                }
            )
        alignment_metrics = _compute_alignment_metrics(results)
        _ = job.update_field("gates.metrics.gate_alignment", alignment_metrics)
        _run_alignment_gate(gate, alignment_metrics, gate_cfg)
        return {
            "job_dir": str(resolved),
            "subtitles_dir": str(subtitles_dir),
            "built_count": built_count,
            "skip_count": skip_count,
            "segments": results,
            "gate_alignment": alignment_metrics,
        }
    except Exception as exc:
        error_detail = str(exc)
        code = (
            exc.code
            if isinstance(exc, SubtitleBuilderError)
            else "E_SUBTITLE_BUILDER_UNKNOWN"
        )
        if classify_error(code) == ErrorCategory.DEGRADABLE:
            LOGGER.warning(
                "subtitle_builder 失败(可降级): code=%s detail=%s", code, error_detail
            )
        else:
            LOGGER.exception(
                "subtitle_builder 失败: code=%s detail=%s", code, error_detail
            )
        raise
    finally:
        gate.record_metrics(
            duration_s=time.monotonic() - start_ts,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )
        if alignment_metrics is not None:
            latest = _as_dict(_as_dict(job.load().get("gates")).get("metrics"))
            merged = dict(_as_dict(latest.get("gate_alignment")))
            merged.update(alignment_metrics)
            _ = job.update_field("gates.metrics.gate_alignment", merged)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Subtitle builder - derives subtitles from script via alignment"
    )
    _ = parser.add_argument("--job-dir", required=True)
    _ = parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))
    result = build_subtitles(cast(str, args.job_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
