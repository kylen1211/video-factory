from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import argparse
import asyncio
import importlib
import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from tools.common import Gate, JobManifest, get_peak_memory_mb, load_config
from tools.core.audio import concat_audio_files
from tools.core.probe import detect_silence, get_media_info

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)


class EdgeCommunicate(Protocol):
    async def save(self, output_path: str) -> None: ...


class EdgeTTSModule(Protocol):
    Communicate: Callable[[str, str], EdgeCommunicate]


class TTSError(Exception):
    code: str

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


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


def _safe_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    parts: list[str] = []
    clauses_raw = cast(list[str], re.findall(r"[^，、]+[，、]?", sentence))
    clauses = [clause for clause in clauses_raw if clause]
    if not clauses:
        clauses = [sentence]

    current = ""
    for clause in clauses:
        candidate = f"{current}{clause}" if current else clause
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            parts.append(current)
            current = ""

        if len(clause) <= max_chars:
            current = clause
            continue

        start = 0
        while start < len(clause):
            end = min(start + max_chars, len(clause))
            parts.append(clause[start:end])
            start = end

    if current:
        parts.append(current)
    return parts


def split_text(text: str, max_chars: int = 2000) -> list[str]:
    """Split Chinese text at sentence boundaries, each chunk <= max_chars.
    Sentence delimiters: 。！？；\n
    If a single sentence > max_chars, split at clause boundaries (，、).
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    sentence_raw = cast(
        list[str], re.findall(r"[^。！？；\n]+[。！？；\n]?", normalized)
    )
    sentences = [sentence.strip() for sentence in sentence_raw if sentence.strip()]
    if not sentences:
        sentences = [normalized]

    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence_units = _split_long_sentence(sentence, max_chars)
        for unit in sentence_units:
            candidate = f"{current}{unit}" if current else unit
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = unit

    if current:
        chunks.append(current)
    return chunks


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        result: dict[str, object] = {}
        for key, item in raw.items():
            if isinstance(key, str):
                result[key] = item
        return result
    return {}


def _import_edge_tts() -> EdgeTTSModule:
    try:
        module = importlib.import_module("edge_tts")
        return cast(EdgeTTSModule, cast(object, module))
    except ImportError as exc:
        raise TTSError("E_DEP_EDGE_TTS_MISSING", "edge-tts 未安装") from exc


async def _synthesize_chunk(
    edge_tts_module: EdgeTTSModule,
    text: str,
    voice: str,
    output_path: str,
    retries: int = 2,
) -> str:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            communicate = edge_tts_module.Communicate(text, voice)
            await communicate.save(output_path)
            return output_path
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            wait_s = 0.5 * (attempt + 1)
            LOGGER.warning(
                "chunk 合成失败，准备重试: path=%s attempt=%d/%d error=%s",
                output_path,
                attempt + 1,
                retries + 1,
                exc,
            )
            await asyncio.sleep(wait_s)

    raise TTSError("E_TTS_CHUNK_FAILED", f"分片合成失败: {output_path} {last_error}")


async def _synthesize_all(
    edge_tts_module: EdgeTTSModule,
    chunks: list[str],
    voice: str,
    output_dir: str,
    max_concurrent: int = 3,
) -> list[str]:
    semaphore = asyncio.Semaphore(max(1, max_concurrent))

    async def _limited(i: int, chunk: str) -> str:
        async with semaphore:
            path = os.path.join(output_dir, f"chunk_{i:03d}.mp3")
            return await _synthesize_chunk(edge_tts_module, chunk, voice, path)

    tasks = [_limited(i, c) for i, c in enumerate(chunks, start=1)]
    return await asyncio.gather(*tasks)


def synthesize(job_dir: str) -> str:
    config = load_config()
    resolved_job_dir = str(Path(job_dir).expanduser().resolve())
    job = JobManifest(resolved_job_dir)
    gate = Gate("gate_3", job)

    start_ts = time.monotonic()
    error_detail: str | None = None
    artifact_path: str | None = None

    try:
        _ = job.update_stage("tts", "running")

        data = job.load()
        artifacts = _as_dict(data.get("artifacts"))
        cn_script = str(artifacts.get("cn_script", "")).strip()
        if not cn_script:
            raise TTSError("E_TTS_SCRIPT_EMPTY", "缺少 artifacts.cn_script")

        tts_cfg = _as_dict(config.get("tts"))
        resources_cfg = _as_dict(config.get("resources"))
        gate3_cfg = _as_dict(_as_dict(config.get("gates")).get("gate_3"))

        max_chunk_chars = _safe_int(tts_cfg.get("max_chunk_chars"), 2000)
        voice = str(tts_cfg.get("voice") or "zh-CN-YunxiNeural")
        max_concurrent = _safe_int(resources_cfg.get("edge_tts_max_concurrent"), 3)
        sync_threshold_pct = _safe_float(gate3_cfg.get("sync_threshold_pct"), 8.0)
        max_silence_s = _safe_float(gate3_cfg.get("max_silence_s"), 3.0)

        chunks = split_text(cn_script, max_chars=max_chunk_chars)
        if not chunks:
            raise TTSError("E_TTS_CHUNK_EMPTY", "文本切分后为空")

        chunks_dir = Path(resolved_job_dir) / "tts_chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        edge_tts_module = _import_edge_tts()
        chunk_paths = asyncio.run(
            _synthesize_all(
                edge_tts_module=edge_tts_module,
                chunks=chunks,
                voice=voice,
                output_dir=str(chunks_dir),
                max_concurrent=max_concurrent,
            )
        )

        final_audio_path = str((Path(resolved_job_dir) / "tts_audio.wav").resolve())
        artifact_path = final_audio_path
        _ = concat_audio_files(chunk_paths, final_audio_path)

        tts_info = get_media_info(final_audio_path)
        tts_duration_s = _safe_float(tts_info.get("duration_s"), 0.0)

        metadata = _as_dict(artifacts.get("metadata"))
        video_duration_s = _safe_float(metadata.get("duration_s"), 0.0)
        if video_duration_s <= 0:
            raise TTSError(
                "E_TTS_VIDEO_DURATION_INVALID", "缺少 artifacts.metadata.duration_s"
            )

        diff_pct = abs(tts_duration_s - video_duration_s) / video_duration_s
        no_adjust_pct = (
            _safe_float(gate3_cfg.get("no_adjust_threshold_pct"), 3.0) / 100.0
        )
        sync_threshold = sync_threshold_pct / 100.0

        if diff_pct <= no_adjust_pct:
            sync_method = "none"
            atempo_factor = 1.0
            _ = gate.check(
                True,
                "gate_3.1_sync",
                f"tts={tts_duration_s:.3f}s video={video_duration_s:.3f}s diff_pct={diff_pct:.4f} (<=3%, 无需调整)",
            )
        elif diff_pct <= sync_threshold:
            sync_method = "atempo"
            atempo_factor = video_duration_s / tts_duration_s
            gate.warn(
                "gate_3.1_sync",
                f"tts={tts_duration_s:.3f}s video={video_duration_s:.3f}s diff_pct={diff_pct:.4f} atempo={atempo_factor:.4f} (3%-8%, 需 atempo 调整)",
            )
        else:
            sync_method = "rewrite"
            atempo_factor = 1.0
            _ = gate.check(
                False,
                "gate_3.1_sync",
                f"tts={tts_duration_s:.3f}s video={video_duration_s:.3f}s diff_pct={diff_pct:.4f} (>8%, 需 LLM 重写)",
            )
            raise TTSError(
                "E_GATE3_SYNC",
                "Gate 3.1 未通过：TTS 与视频时长偏差过大，需 LLM 重写解说词",
            )

        _ = job.update_field("production.sync_strategy.method", sync_method)
        _ = job.update_field("production.sync_strategy.factor", round(atempo_factor, 6))

        silence_segments = detect_silence(final_audio_path, threshold_s=max_silence_s)
        if silence_segments:
            max_silence_found = max(
                (seg.get("duration", 0.0) for seg in silence_segments), default=0.0
            )
            gate.warn(
                "gate_3.2_silence",
                f"发现长静音: count={len(silence_segments)} max_silence_s={max_silence_found:.3f} threshold={max_silence_s:.3f}",
            )
        else:
            _ = gate.check(True, "gate_3.2_silence", "未检测到超阈值静音")

        metrics_payload = {
            "tts_duration_s": round(tts_duration_s, 3),
            "video_duration_s": round(video_duration_s, 3),
            "sync_diff_pct": round(diff_pct, 6),
            "sync_threshold_pct": round(sync_threshold_pct, 3),
            "silence_threshold_s": round(max_silence_s, 3),
            "silence_count": len(silence_segments),
        }
        _ = job.update_field("gates.metrics.gate_3_validation", metrics_payload)

        _ = job.update_field("artifacts.tts_audio_path", final_audio_path)
        _ = job.update_field("artifacts.tts_duration_s", round(tts_duration_s, 3))
        _ = job.update_field("artifacts.tts_chunks", chunk_paths)

        _ = job.update_stage("tts", "done")
        return final_audio_path

    except Exception as exc:
        error_detail = str(exc)
        error_code = exc.code if isinstance(exc, TTSError) else "E_TTS_UNKNOWN"
        LOGGER.exception("tts 失败: %s", error_detail)
        try:
            _ = job.update_stage("tts", "failed", error_code=error_code)
        except Exception:
            LOGGER.exception("写入 tts failed 状态失败")
        raise
    finally:
        duration = time.monotonic() - start_ts
        gate.record_metrics(
            duration_s=duration,
            peak_memory_mb=get_peak_memory_mb(),
            error_detail=error_detail,
            artifact_path=artifact_path,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Video Factory TTS tool")
    _ = parser.add_argument("--job-dir", required=True, help="job 目录路径")
    _ = parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()
    job_dir = cast(str, args.job_dir)
    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

    _ = synthesize(job_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
