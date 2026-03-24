from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
from typing import Callable, Protocol, cast


class _JobManifestProtocol(Protocol):
    def __init__(self, job_dir: str) -> None: ...

    def load(self) -> dict[str, object]: ...

    def update_field(self, path: str, value: object) -> dict[str, object]: ...


_COMMON = importlib.import_module("common")
JobManifest = cast(type[_JobManifestProtocol], getattr(_COMMON, "JobManifest"))
as_dict = cast(Callable[[object], dict[str, object]], getattr(_COMMON, "as_dict"))
as_list = cast(Callable[[object], list[object]], getattr(_COMMON, "as_list"))
to_str = cast(Callable[[object, str], str], getattr(_COMMON, "to_str"))

LOGGER = logging.getLogger(__name__)

_CHUNK_SIZE = 64 * 1024
_LARGE_FILE_THRESHOLD = 1_048_576


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_fingerprint(value: object) -> str:
    try:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        payload = ""
    return _sha256_text(payload)


def _combine_hashes(hashes: list[str]) -> str:
    if not hashes:
        return _sha256_text("")

    combined = hashes[0]
    for item in hashes[1:]:
        combined = _sha256_text(combined + item)
    return combined


def _get_stage_inputs(data: dict[str, object], stage: str) -> list[str]:
    artifacts = as_dict(data.get("artifacts"))
    config = as_dict(data.get("config"))

    if stage == "ingest":
        url = to_str(data.get("url"), "").strip()
        metadata = as_dict(artifacts.get("metadata"))
        local_path = to_str(metadata.get("local_path"), "").strip()
        if url.startswith("local://"):
            candidate = url[len("local://") :].strip()
            source = candidate or local_path
        else:
            source = local_path or url
        return [_sha256_text(source)]

    if stage == "analysis":
        subtitle_segments_hash = _json_fingerprint(
            artifacts.get("subtitle_segments", [])
        )
        metadata_hash = _json_fingerprint(artifacts.get("metadata", {}))
        return [subtitle_segments_hash, metadata_hash]

    if stage == "tts":
        cn_script_hash = _sha256_text(to_str(artifacts.get("cn_script"), ""))
        tts_config_hash = _json_fingerprint(config.get("tts", {}))
        return [cn_script_hash, tts_config_hash]

    if stage == "produce":
        tts_paths_raw = as_list(artifacts.get("tts_audio_paths"))
        tts_paths: list[str] = []
        tts_paths.extend(
            to_str(item, "").strip()
            for item in tts_paths_raw
            if to_str(item, "").strip()
        )

        tts_audio_path = to_str(artifacts.get("tts_audio_path"), "").strip()
        if tts_audio_path:
            tts_paths.append(tts_audio_path)

        tts_file_hashes = [
            compute_file_fingerprint(path) for path in sorted(set(tts_paths))
        ]
        tts_audio_hash = _combine_hashes(tts_file_hashes)

        source_video_path = (
            to_str(artifacts.get("source_video_path"), "").strip()
            or to_str(artifacts.get("video_path"), "").strip()
        )
        source_video_hash = compute_file_fingerprint(source_video_path)
        production_config_hash = _json_fingerprint(data.get("production", {}))
        return [tts_audio_hash, source_video_hash, production_config_hash]

    return [_sha256_text("")]


def compute_file_fingerprint(path: str) -> str:
    """SHA256 of file content. Large files hash first 1MB plus size and mtime."""
    file_path = Path(path).expanduser()
    if not file_path.exists() or not file_path.is_file():
        return _sha256_text("")

    hasher = hashlib.sha256()
    file_size = os.path.getsize(file_path)

    with file_path.open("rb") as fh:
        if file_size > _LARGE_FILE_THRESHOLD:
            remaining = _LARGE_FILE_THRESHOLD
            while remaining > 0:
                chunk = fh.read(min(_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                hasher.update(chunk)
                remaining -= len(chunk)

            hasher.update(str(file_size).encode("utf-8"))
            hasher.update(str(os.path.getmtime(file_path)).encode("utf-8"))
        else:
            while True:
                chunk = fh.read(_CHUNK_SIZE)
                if not chunk:
                    break
                hasher.update(chunk)

    return hasher.hexdigest()


def compute_content_fingerprint(content: str) -> str:
    """SHA256 of string content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_stage_input_fingerprint(job_dir: str, stage: str) -> str:
    """Compute deterministic stage input fingerprint from job manifest inputs."""
    data = JobManifest(job_dir).load()
    stage_hashes = _get_stage_inputs(data, stage)
    return _combine_hashes(stage_hashes)


def store_fingerprint(job_dir: str, stage: str, fingerprint: str) -> None:
    """Store stage input fingerprint in job.json."""
    _ = JobManifest(job_dir).update_field(
        f"stages.{stage}.input_fingerprint", fingerprint
    )


def check_fingerprint(job_dir: str, stage: str) -> tuple[bool, str, str]:
    """Compare stored stage fingerprint with current computed fingerprint."""
    data = JobManifest(job_dir).load()
    stages = as_dict(data.get("stages"))
    stage_data = as_dict(stages.get(stage))
    stored = to_str(stage_data.get("input_fingerprint"), "")
    current = compute_stage_input_fingerprint(job_dir, stage)
    return stored == current, stored, current


__all__ = [
    "check_fingerprint",
    "compute_content_fingerprint",
    "compute_file_fingerprint",
    "compute_stage_input_fingerprint",
    "store_fingerprint",
]
