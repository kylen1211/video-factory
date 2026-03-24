from __future__ import annotations

import json
import importlib
import logging
import os
import shutil
import subprocess
import fcntl
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

psutil = importlib.import_module("psutil")
jsonschema = importlib.import_module("jsonschema")
Draft202012Validator = jsonschema.Draft202012Validator
SchemaError = jsonschema.exceptions.SchemaError


LOGGER = logging.getLogger(__name__)

# ── FFmpeg 基础设施 ─────────────────────────────────────────
FFMPEG_BIN = os.environ.get("FFMPEG_BIN", "/opt/homebrew/bin/ffmpeg")
FFPROBE_BIN = os.environ.get("FFPROBE_BIN", "/opt/homebrew/bin/ffprobe")


class FFmpegError(Exception):
    """FFmpeg / FFprobe 执行失败时抛出"""

    def __init__(self, command: str, returncode: int, stderr: str):
        self.command: str = command
        self.returncode: int = returncode
        self.stderr: str = stderr
        message = (
            f"FFmpeg command failed (code={returncode}): {command}\n"
            f"stderr: {stderr.strip()}"
        )
        super().__init__(message)


# ── 文件路径工具 ────────────────────────────────────────────
def validate_input_file(filepath: str) -> Path:
    """校验输入文件存在且为普通文件, 返回解析后的绝对路径"""
    path = Path(filepath).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {filepath}")
    if not path.is_file():
        raise FileNotFoundError(f"Input path is not a file: {filepath}")
    return path


def prepare_output_path(output_path: str) -> Path:
    """确保输出文件父目录存在, 返回解析后的绝对路径"""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ── FFprobe JSON 解析工具 ──────────────────────────────────
def float_fraction(value: str) -> float:
    """解析 '30000/1001' 或 '29.97' 形式的帧率字符串"""
    if "/" in value:
        num_s, den_s = value.split("/", 1)
        num = float(num_s)
        den = float(den_s)
        if den == 0:
            return 0.0
        return num / den
    return float(value)


def to_int(value: object, default: int = 0) -> int:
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


def to_float(value: object, default: float = 0.0) -> float:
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


def to_str(value: object, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        raw = cast(dict[object, object], value)
        result: dict[str, object] = {}
        for key, item in raw.items():
            if isinstance(key, str):
                result[key] = item
        return result
    return {}


def as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return cast(list[object], value)
    return []


# ── FFmpeg / FFprobe runner ────────────────────────────────
def run_ffmpeg(
    args: list[str], description: str = ""
) -> subprocess.CompletedProcess[str]:
    """Central ffmpeg runner with logging and error handling."""
    if not args:
        raise ValueError("args cannot be empty")

    command = " ".join(args)
    if description:
        LOGGER.info("[ffmpeg] %s", description)
    LOGGER.debug("[ffmpeg] cmd=%s", command)

    completed = subprocess.run(args, capture_output=True, text=True)
    if completed.returncode != 0:
        LOGGER.error("[ffmpeg] failed code=%s cmd=%s", completed.returncode, command)
        raise FFmpegError(command, completed.returncode, completed.stderr)

    if completed.stderr.strip():
        LOGGER.debug("[ffmpeg] stderr=%s", completed.stderr.strip())
    return completed


def run_ffprobe(
    args: list[str], description: str = ""
) -> subprocess.CompletedProcess[str]:
    if not args:
        raise ValueError("args cannot be empty")

    command = " ".join(args)
    if description:
        LOGGER.info("[ffprobe] %s", description)
    LOGGER.debug("[ffprobe] cmd=%s", command)

    completed = subprocess.run(args, capture_output=True, text=True)
    if completed.returncode != 0:
        LOGGER.error("[ffprobe] failed code=%s cmd=%s", completed.returncode, command)
        raise FFmpegError(command, completed.returncode, completed.stderr)

    if completed.stderr.strip():
        LOGGER.debug("[ffprobe] stderr=%s", completed.stderr.strip())
    return completed


# ── Job Manifest ───────────────────────────────────────────
MANIFEST_FILE_NAME = "job.json"
DEFAULT_CONFIG_PATH = "/Users/good/video-factory/config.json"

JOB_STATUS_VALUES = {
    "pending",
    "ingesting",
    "analyzing",
    "tts",
    "producing",
    "done",
    "failed",
}

BASE_STAGES = ("ingest", "analysis", "tts", "produce")
OPTIONAL_STAGES = (
    "scene_detect",
    "enhance",
    "scene_split",
    "scene_map",
    "scene_assemble",
    "watermark_removal",
)
STAGE_KEYS = BASE_STAGES + OPTIONAL_STAGES
STAGE_STATUSES = ("pending", "running", "done", "failed", "skipped")
STAGE_STATUS_VALUES = set(STAGE_STATUSES)
PRODUCTION_MODES = ("factory", "creative", "enhance", "scene", "combined")
SEGMENT_TYPES = ("narration", "playback", "montage")
SEGMENT_STATUSES = ("pending", "processing", "done", "locked")
TIMELINE_MANIFEST_FILE = "timeline_manifest.json"


def normalize_production_mode(mode: object) -> str:
    normalized = to_str(mode, "factory").strip().lower()
    if normalized in PRODUCTION_MODES:
        return normalized
    return "factory"


def get_active_stages(
    mode: str,
    enhance_enabled: list[str] | None = None,
) -> tuple[str, ...]:
    normalized_mode = normalize_production_mode(mode)
    if normalized_mode == "enhance":
        stages = BASE_STAGES + ("enhance",)
    elif normalized_mode == "scene":
        stages = BASE_STAGES + (
            "scene_detect",
            "scene_split",
            "scene_map",
            "scene_assemble",
        )
    elif normalized_mode == "combined":
        stages = BASE_STAGES + OPTIONAL_STAGES
    else:
        stages = BASE_STAGES

    if (
        enhance_enabled
        and "watermark_removal" in enhance_enabled
        and "watermark_removal" not in stages
    ):
        stages = stages + ("watermark_removal",)

    return stages


STAGE_TO_JOB_STATUS = {
    "ingest": "ingesting",
    "analysis": "analyzing",
    "tts": "tts",
    "produce": "producing",
    "scene_detect": "producing",
    "enhance": "producing",
    "scene_split": "producing",
    "scene_map": "producing",
    "scene_assemble": "producing",
    "watermark_removal": "producing",
    "skipped": "pending",
}

JOB_JSON_SCHEMA_V4: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "schema_version",
        "job_id",
        "url",
        "created_at",
        "status",
        "stages",
        "gates",
        "artifacts",
        "production",
        "enhancement",
        "scene_map",
        "config",
    ],
    "properties": {
        "schema_version": {"const": "4.0"},
        "job_id": {"type": "string", "format": "uuid"},
        "url": {"type": "string", "minLength": 1},
        "created_at": {"type": "string", "format": "date-time"},
        "status": {"type": "string", "enum": sorted(JOB_STATUS_VALUES)},
        "stages": {
            "type": "object",
            "required": list(STAGE_KEYS),
            "properties": {
                stage: {
                    "type": "object",
                    "required": [
                        "status",
                        "attempt",
                        "error_code",
                        "started_at",
                        "finished_at",
                    ],
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": sorted(STAGE_STATUS_VALUES),
                        },
                        "attempt": {"type": "integer", "minimum": 0},
                        "error_code": {"type": ["string", "null"]},
                        "started_at": {
                            "anyOf": [
                                {"type": "string", "format": "date-time"},
                                {"type": "null"},
                            ]
                        },
                        "finished_at": {
                            "anyOf": [
                                {"type": "string", "format": "date-time"},
                                {"type": "null"},
                            ]
                        },
                    },
                    "additionalProperties": False,
                }
                for stage in STAGE_KEYS
            },
            "additionalProperties": False,
        },
        "gates": {
            "type": "object",
            "required": ["passed", "failed", "warnings", "metrics"],
            "properties": {
                "passed": {"type": "array"},
                "failed": {"type": "array"},
                "warnings": {"type": "array"},
                "metrics": {"type": "object"},
            },
            "additionalProperties": True,
        },
        "artifacts": {"type": "object"},
        "production": {"type": "object"},
        "enhancement": {"type": "object"},
        "scene_map": {"type": "object"},
        "config": {"type": "object"},
    },
    "additionalProperties": True,
}

JOB_JSON_SCHEMA_V3 = JOB_JSON_SCHEMA_V4

TIMELINE_MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "version",
        "job_id",
        "source_video_fingerprint",
        "segments",
        "assembly_order",
        "human_confirmed",
        "confirmed_at",
    ],
    "properties": {
        "version": {"const": "1.0"},
        "job_id": {"type": "string", "format": "uuid"},
        "source_video_fingerprint": {"type": "string"},
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "segment_id",
                    "type",
                    "script_text",
                    "video_clip",
                    "tts_audio_path",
                    "subtitle_path",
                    "alignment_score",
                    "status",
                    "input_fingerprint",
                    "locked",
                    "locked_at",
                ],
                "properties": {
                    "segment_id": {
                        "type": "string",
                        "pattern": r"^SEG_[0-9]{3}$",
                    },
                    "type": {"type": "string", "enum": list(SEGMENT_TYPES)},
                    "script_text": {"type": "string"},
                    "video_clip": {
                        "type": "object",
                        "required": ["start_s", "end_s"],
                        "properties": {
                            "start_s": {"type": "number", "minimum": 0},
                            "end_s": {"type": "number", "minimum": 0},
                        },
                        "additionalProperties": False,
                    },
                    "tts_audio_path": {"type": ["string", "null"]},
                    "subtitle_path": {"type": ["string", "null"]},
                    "alignment_score": {"type": ["number", "null"]},
                    "status": {"type": "string", "enum": list(SEGMENT_STATUSES)},
                    "input_fingerprint": {"type": "string"},
                    "locked": {"type": "boolean"},
                    "locked_at": {
                        "anyOf": [
                            {"type": "string", "format": "date-time"},
                            {"type": "null"},
                        ]
                    },
                },
                "additionalProperties": False,
            },
        },
        "assembly_order": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^SEG_[0-9]{3}$"},
        },
        "human_confirmed": {"type": "boolean"},
        "confirmed_at": {
            "anyOf": [
                {"type": "string", "format": "date-time"},
                {"type": "null"},
            ]
        },
    },
    "additionalProperties": False,
}

_peak_memory_mb = 0.0


def _now_iso8601() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _parse_iso8601(value: str) -> datetime | None:
    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed
    except (ValueError, TypeError):
        return None


def _new_stage_payload(status: str = "pending") -> dict[str, Any]:
    return {
        "status": status,
        "attempt": 0,
        "error_code": None,
        "started_at": None,
        "finished_at": None,
    }


def _ensure_mapping(root: dict[str, Any], key: str) -> dict[str, Any]:
    value = root.get(key)
    if not isinstance(value, dict):
        value = {}
        root[key] = value
    return value


def _ensure_list(root: dict[str, Any], key: str) -> list[Any]:
    value = root.get(key)
    if not isinstance(value, list):
        value = []
        root[key] = value
    return value


def _ensure_stage_schema(data: dict[str, Any], mode: str) -> None:
    stages = _ensure_mapping(data, "stages")
    config = data.get("config")
    enhance_list = (
        as_list(config.get("enhance_enabled")) if isinstance(config, dict) else []
    )
    enhance_enabled = [str(x) for x in enhance_list if isinstance(x, str)] or None
    active_stages = set(get_active_stages(mode, enhance_enabled))
    for stage in STAGE_KEYS:
        stage_data = stages.get(stage)
        if not isinstance(stage_data, dict):
            default_status = "pending" if stage in active_stages else "skipped"
            stage_data = _new_stage_payload(default_status)
            stages[stage] = stage_data

        current_status = to_str(stage_data.get("status"), "pending")
        if stage in active_stages and current_status == "skipped":
            stage_data["status"] = "pending"
        elif stage not in active_stages and current_status == "pending":
            stage_data["status"] = "skipped"
        elif current_status not in STAGE_STATUS_VALUES:
            stage_data["status"] = "pending" if stage in active_stages else "skipped"

        stage_data["attempt"] = to_int(stage_data.get("attempt"), 0)
        stage_data["error_code"] = stage_data.get("error_code")
        if "started_at" not in stage_data:
            stage_data["started_at"] = None
        if "finished_at" not in stage_data:
            stage_data["finished_at"] = None
        if stage_data.get("started_at") is not None and not isinstance(
            stage_data.get("started_at"), str
        ):
            stage_data["started_at"] = None
        if stage_data.get("finished_at") is not None and not isinstance(
            stage_data.get("finished_at"), str
        ):
            stage_data["finished_at"] = None


def _default_production(mode: str, loudness_profile: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "loudness_profile": loudness_profile,
        "sync_strategy": {},
        "sync_applied": False,
        "vocal_separate": {
            "model": "htdemucs",
            "stems": ["vocals", "accompaniment"],
            "quality": "balanced",
        },
    }


def _default_enhancement() -> dict[str, Any]:
    return {
        "normalize_loudness": {"target_lufs": -14.0, "peak_limit": -1.0},
        "smart_crop": {
            "target_ratio": "9:16",
            "track_subject": True,
            "smooth_window": 5,
        },
        "audio_ducking": {
            "threshold_db": -20.0,
            "attenuation_db": -12.0,
            "attack_ms": 50,
            "release_ms": 250,
        },
        "lama_inpaint": {
            "detect_logo": True,
            "mask_bbox": [],
            "model": "lama",
        },
        "subtitle_fx": {
            "style": "modern",
            "font": "Source Han Sans SC",
            "size": 44,
            "color": "#FFFFFF",
        },
        "vocal_separate": {"model": "htdemucs", "stems": ["vocals", "accompaniment"]},
    }


def _default_scene_map() -> dict[str, Any]:
    return {
        "mode": "auto",
        "auto_config": {
            "target_duration_s": 0,
            "min_importance": 2.0,
            "keep_ratio": 0.35,
        },
        "scenes": [],
    }


def _ensure_manifest_defaults(data: dict[str, Any]) -> None:
    config = _ensure_mapping(data, "config")
    config.setdefault("loudness_profile", "youtube")
    if not isinstance(config.get("enhance_enabled"), list):
        config["enhance_enabled"] = []
    if not isinstance(config.get("gpu_available"), bool):
        config["gpu_available"] = False

    loudness_profile = to_str(config.get("loudness_profile"), "youtube") or "youtube"

    production = _ensure_mapping(data, "production")
    if not production:
        production.update(_default_production("factory", loudness_profile))
    production_mode = normalize_production_mode(production.get("mode"))
    production["mode"] = production_mode
    production.setdefault("loudness_profile", loudness_profile)
    production.setdefault("sync_strategy", {})
    production.setdefault("sync_applied", False)
    if not isinstance(production.get("vocal_separate"), dict):
        production["vocal_separate"] = _default_production(
            production_mode, loudness_profile
        )["vocal_separate"]

    enhancement = _ensure_mapping(data, "enhancement")
    if not enhancement:
        enhancement.update(_default_enhancement())
    else:
        default_enhancement = _default_enhancement()
        for key, value in default_enhancement.items():
            enhancement.setdefault(key, value)

    scene_map = _ensure_mapping(data, "scene_map")
    if not scene_map:
        scene_map.update(_default_scene_map())
    else:
        default_scene_map = _default_scene_map()
        for key, value in default_scene_map.items():
            scene_map.setdefault(key, value)

    artifacts = _ensure_mapping(data, "artifacts")
    enhance_artifacts = _ensure_mapping(artifacts, "enhance")
    enhance_artifacts.setdefault("normalized_video", "")
    enhance_artifacts.setdefault("cropped_video", "")
    enhance_artifacts.setdefault("inpainted_video", "")
    enhance_artifacts.setdefault("ducked_audio", "")
    enhance_artifacts.setdefault("subtitled_video", "")
    enhance_artifacts.setdefault("vocal_track", "")
    enhance_artifacts.setdefault("bgm_track", "")
    artifacts.setdefault("scene_map_path", "")
    _ensure_list(artifacts, "scene_segments")

    wm_artifacts = _ensure_mapping(artifacts, "watermark_removal")
    wm_artifacts.setdefault("output_video", "")
    wm_artifacts.setdefault("detection_mask_path", "")
    wm_artifacts.setdefault("alpha_map_path", "")
    wm_artifacts.setdefault("template_image_path", "")

    wm_config = _ensure_mapping(data, "watermark_removal")
    wm_config.setdefault("strategy", "auto")
    wm_config.setdefault("detected_region", None)
    wm_config.setdefault("detection_confidence", 0.0)
    wm_config.setdefault("has_watermark", False)
    wm_config.setdefault("executed_strategy", None)
    wm_config.setdefault("fallback_reason", None)
    wm_config.setdefault(
        "subtract_params",
        {
            "sample_frames": 100,
            "alpha_smooth_sigma": 3.0,
            "strength": 1.0,
            "n_dark_frames": 20,
            "guided_filter_radius": 8,
            "guided_filter_eps": 0.01,
        },
    )

    gates = _ensure_mapping(data, "gates")
    _ensure_list(gates, "passed")
    _ensure_list(gates, "failed")
    _ensure_list(gates, "warnings")
    metrics = _ensure_mapping(gates, "metrics")
    _ensure_mapping(metrics, "g5a_enhance_hard")
    _ensure_mapping(metrics, "g6_scene")
    _ensure_mapping(metrics, "g7_watermark_removal")

    _ensure_stage_schema(data, production_mode)


def _upgrade_manifest_to_v4(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    original = json.dumps(data, sort_keys=True, ensure_ascii=False)
    data["schema_version"] = "4.0"
    _ensure_manifest_defaults(data)
    data["status"] = JobManifest._recompute_job_status(data)
    upgraded = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return data, upgraded != original


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Config root must be a JSON object")
    return data


def validate_llm_output(
    data: dict[str, Any], schema: dict[str, Any]
) -> tuple[bool, list[str]]:
    try:
        validator = Draft202012Validator(schema)
    except SchemaError as exc:
        return False, [f"Invalid schema: {exc.message}"]

    errors: list[str] = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
        location = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"{location}: {err.message}")
    return len(errors) == 0, errors


def get_peak_memory_mb() -> float:
    global _peak_memory_mb
    process = psutil.Process(os.getpid())
    current_mb = process.memory_info().rss / (1024 * 1024)
    _peak_memory_mb = max(_peak_memory_mb, current_mb)
    return round(_peak_memory_mb, 3)


class JobManifest:
    def __init__(self, job_dir: str):
        self.job_dir = Path(job_dir)
        self.manifest_path = self.job_dir / MANIFEST_FILE_NAME

    def create(self, url: str) -> dict[str, Any]:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        config = load_config()
        config_loudness_profile = (
            to_str(config.get("loudness_profile"), "youtube") or "youtube"
        )
        if not isinstance(config.get("enhance_enabled"), list):
            config["enhance_enabled"] = []
        if not isinstance(config.get("gpu_available"), bool):
            config["gpu_available"] = False
        config["loudness_profile"] = config_loudness_profile

        production_mode = normalize_production_mode(config.get("production_mode"))
        manifest = {
            "schema_version": "4.0",
            "job_id": str(uuid.uuid4()),
            "url": url,
            "created_at": _now_iso8601(),
            "status": "pending",
            "stages": {},
            "gates": {
                "passed": [],
                "failed": [],
                "warnings": [],
                "metrics": {
                    "g5a_enhance_hard": {},
                    "g6_scene": {},
                },
            },
            "artifacts": {
                "enhance": {
                    "normalized_video": "",
                    "cropped_video": "",
                    "inpainted_video": "",
                    "ducked_audio": "",
                    "subtitled_video": "",
                    "vocal_track": "",
                    "bgm_track": "",
                },
                "scene_map_path": "",
                "scene_segments": [],
            },
            "production": _default_production(production_mode, config_loudness_profile),
            "enhancement": _default_enhancement(),
            "scene_map": _default_scene_map(),
            "config": config,
        }
        _ensure_manifest_defaults(manifest)
        self._atomic_write(manifest)
        return manifest

    def load(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        with self.manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid manifest format: {self.manifest_path}")
        data, changed = _upgrade_manifest_to_v4(data)
        if changed:
            self._atomic_write(data)
        return data

    def update_stage(
        self, stage: str, status: str, error_code: str | None = None
    ) -> dict[str, Any]:
        if stage not in STAGE_KEYS:
            raise ValueError(f"Unknown stage: {stage}")
        if status not in STAGE_STATUS_VALUES:
            raise ValueError(f"Invalid stage status: {status}")

        data = self.load()
        stage_data = data.setdefault("stages", {}).setdefault(stage, {})
        now = _now_iso8601()

        if status == "running":
            config = data.get("config")
            ee_raw = (
                as_list(config.get("enhance_enabled"))
                if isinstance(config, dict)
                else []
            )
            ee_list = [str(x) for x in ee_raw if isinstance(x, str)] or None
            active_stages = set(
                get_active_stages(
                    normalize_production_mode(
                        as_dict(data.get("production")).get("mode", "factory")
                    ),
                    ee_list,
                )
            )
            if stage not in active_stages:
                raise ValueError(f"Cannot run inactive optional stage: {stage}")
            if stage_data.get("status") != "running":
                stage_data["attempt"] = int(stage_data.get("attempt", 0)) + 1
            stage_data["started_at"] = stage_data.get("started_at") or now
            stage_data["finished_at"] = None
            stage_data["error_code"] = None
        elif status == "done":
            stage_data["started_at"] = stage_data.get("started_at") or now
            stage_data["finished_at"] = now
            stage_data["error_code"] = None
        elif status == "failed":
            stage_data["started_at"] = stage_data.get("started_at") or now
            stage_data["finished_at"] = now
            stage_data["error_code"] = error_code
        elif status == "skipped":
            stage_data["started_at"] = None
            stage_data["finished_at"] = now
            stage_data["error_code"] = None
        else:
            stage_data["started_at"] = None
            stage_data["finished_at"] = None
            stage_data["error_code"] = None

        stage_data["status"] = status
        data["status"] = self._recompute_job_status(data)
        self._atomic_write(data)
        return data

    def update_field(self, path: str, value: Any) -> dict[str, Any]:
        if not path:
            raise ValueError("path cannot be empty")
        keys = [k for k in path.split(".") if k]
        if not keys:
            raise ValueError("path cannot be empty")

        data = self.load()
        current: Any = data
        for key in keys[:-1]:
            node = current.get(key)
            if not isinstance(node, dict):
                node = {}
                current[key] = node
            current = node
        current[keys[-1]] = value

        if keys[0] == "stages" or path == "status":
            data["status"] = self._recompute_job_status(data)

        self._atomic_write(data)
        return data

    def invalidate_downstream(self, stage: str) -> list[str]:
        if stage not in BASE_STAGES:
            raise ValueError(f"Unknown stage: {stage}")

        stage_index = BASE_STAGES.index(stage)
        downstream_stages = list(BASE_STAGES[stage_index + 1 :])
        if not downstream_stages:
            return []

        timeline_manifest_path = self.job_dir / TIMELINE_MANIFEST_FILE
        if timeline_manifest_path.exists():
            timeline_data = TimelineManifest(str(self.job_dir)).load()
            segments = as_list(timeline_data.get("segments"))
            if any(bool(as_dict(segment).get("locked", False)) for segment in segments):
                raise ValueError(
                    "Cannot invalidate: locked segments exist in timeline_manifest"
                )

        data = self.load()
        stages = _ensure_mapping(data, "stages")
        reset_stages: list[str] = []
        for downstream_stage in downstream_stages:
            stage_data = _ensure_mapping(stages, downstream_stage)
            stage_data["status"] = "pending"
            stage_data["input_fingerprint"] = ""
            stage_data["started_at"] = None
            stage_data["finished_at"] = None
            stage_data["error_code"] = None
            reset_stages.append(downstream_stage)

        data["status"] = self._recompute_job_status(data)
        self._atomic_write(data)
        return reset_stages

    def check_and_invalidate(self, stage: str) -> bool:
        fingerprint_module = importlib.import_module("core.fingerprint")
        compute_stage_input_fingerprint = cast(
            Any, getattr(fingerprint_module, "compute_stage_input_fingerprint")
        )
        current_fingerprint = compute_stage_input_fingerprint(str(self.job_dir), stage)
        data = self.load()
        stages = as_dict(data.get("stages"))
        stage_data = as_dict(stages.get(stage))
        stored_fingerprint = to_str(stage_data.get("input_fingerprint"), "")

        if stored_fingerprint != current_fingerprint:
            self.invalidate_downstream(stage)
            return True
        return False

    def _atomic_write(self, data: dict[str, Any]) -> None:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        lock_path = self.manifest_path.with_suffix(".lock")
        payload = json.dumps(data, ensure_ascii=False, indent=2)

        with lock_path.open("w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                with tmp_path.open("w", encoding="utf-8") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                os.rename(tmp_path, self.manifest_path)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _recompute_job_status(data: dict[str, Any]) -> str:
        stages = data.get("stages", {}) if isinstance(data.get("stages"), dict) else {}
        production = as_dict(data.get("production"))
        config = data.get("config")
        enhance_list = (
            as_list(config.get("enhance_enabled")) if isinstance(config, dict) else []
        )
        enhance_enabled_list = [
            str(x) for x in enhance_list if isinstance(x, str)
        ] or None
        active_stages = get_active_stages(
            normalize_production_mode(production.get("mode", "factory")),
            enhance_enabled_list,
        )
        active_stage_set = set(active_stages)
        stage_statuses = {
            key: value.get("status")
            for key, value in stages.items()
            if isinstance(value, dict) and key in STAGE_KEYS
        }

        if any(
            stage_statuses.get(stage) == "failed"
            for stage in STAGE_KEYS
            if stage in active_stage_set or stage in BASE_STAGES
        ):
            return "failed"

        if all(stage_statuses.get(stage) == "done" for stage in BASE_STAGES) and all(
            stage_statuses.get(stage) == "done" for stage in active_stages
        ):
            return "done"

        for stage in BASE_STAGES:
            if stage_statuses.get(stage) == "running":
                return STAGE_TO_JOB_STATUS[stage]

        for stage in active_stages:
            if stage in BASE_STAGES:
                continue
            if stage_statuses.get(stage) == "running":
                return STAGE_TO_JOB_STATUS[stage]
        return "pending"


class Gate:
    def __init__(self, gate_name: str, job: JobManifest):
        self.gate_name = gate_name
        self.job = job

    def check(self, condition: bool, gate_id: str, message: str) -> bool:
        data = self.job.load()
        gates = data.setdefault("gates", {})
        key = "passed" if condition else "failed"
        entries = gates.setdefault(key, [])
        if not isinstance(entries, list):
            entries = []
            gates[key] = entries
        entries.append(
            {
                "gate": self.gate_name,
                "gate_id": gate_id,
                "message": message,
                "at": _now_iso8601(),
            }
        )
        self.job._atomic_write(data)
        return condition

    def warn(self, gate_id: str, message: str) -> None:
        data = self.job.load()
        gates = data.setdefault("gates", {})
        warnings = gates.setdefault("warnings", [])
        if not isinstance(warnings, list):
            warnings = []
            gates["warnings"] = warnings
        warnings.append(
            {
                "gate": self.gate_name,
                "gate_id": gate_id,
                "message": message,
                "at": _now_iso8601(),
            }
        )
        self.job._atomic_write(data)

    def record_metrics(
        self,
        duration_s: float,
        peak_memory_mb: float,
        error_detail: str | None = None,
        artifact_path: str | None = None,
    ) -> None:
        data = self.job.load()
        gates = data.setdefault("gates", {})
        metrics = gates.setdefault("metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
            gates["metrics"] = metrics

        payload: dict[str, Any] = {
            "duration_s": round(float(duration_s), 3),
            "peak_memory_mb": round(float(peak_memory_mb), 3),
            "recorded_at": _now_iso8601(),
        }
        if error_detail:
            payload["error_detail"] = error_detail
        if artifact_path:
            payload["artifact_path"] = artifact_path

        metrics[self.gate_name] = payload
        self.job._atomic_write(data)

    def all_passed(self) -> bool:
        data = self.job.load()
        gates = data.get("gates", {})
        failed = gates.get("failed", []) if isinstance(gates, dict) else []
        if not isinstance(failed, list):
            return False

        return all(
            not isinstance(item, dict) or item.get("gate") != self.gate_name
            for item in failed
        )


def cleanup_old_jobs(workspace_dir: str, retention_days: int = 7) -> None:
    workspace = Path(workspace_dir)
    if not workspace.exists() or not workspace.is_dir():
        LOGGER.warning("Workspace not found or not a directory: %s", workspace_dir)
        return

    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    deleted_count = 0

    for job_path in workspace.iterdir():
        if not job_path.is_dir():
            continue

        manifest_path = job_path / MANIFEST_FILE_NAME
        if not manifest_path.exists():
            continue

        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("Skip broken manifest %s: %s", manifest_path, exc)
            continue

        status = manifest.get("status")
        if status not in {"done", "failed"}:
            continue

        ref_time = _pick_job_reference_time(job_path, manifest)
        if ref_time is None or ref_time >= cutoff:
            continue

        try:
            shutil.rmtree(job_path)
            deleted_count += 1
            LOGGER.info("Deleted old job directory: %s", job_path)
        except OSError as exc:
            LOGGER.warning("Failed to delete %s: %s", job_path, exc)

    LOGGER.info("Cleanup finished, removed %d old jobs", deleted_count)


def maybe_cleanup(workspace_dir: str) -> None:
    try:
        cfg = load_config()
        cleanup_cfg = cfg.get("cleanup", {})
        if not cleanup_cfg.get("auto_cleanup", False):
            return
        retention_days = cleanup_cfg.get("retention_days", 7)
        cleanup_old_jobs(workspace_dir, retention_days=retention_days)
    except Exception:
        LOGGER.warning("Auto-cleanup skipped due to error", exc_info=True)


def _pick_job_reference_time(
    job_path: Path, manifest: dict[str, Any]
) -> datetime | None:
    stages = manifest.get("stages")
    if isinstance(stages, dict):
        finished_times: list[datetime] = []
        for stage_data in stages.values():
            if not isinstance(stage_data, dict):
                continue
            finished_at = stage_data.get("finished_at")
            if isinstance(finished_at, str):
                parsed = _parse_iso8601(finished_at)
                if parsed is not None:
                    finished_times.append(parsed)
        if finished_times:
            return max(finished_times)

    created_at = manifest.get("created_at")
    if isinstance(created_at, str):
        parsed_created = _parse_iso8601(created_at)
        if parsed_created is not None:
            return parsed_created

    try:
        return datetime.fromtimestamp(job_path.stat().st_mtime, tz=UTC)
    except OSError:
        return None


class TimelineManifest:
    def __init__(self, job_dir: str):
        self.job_dir = Path(job_dir)
        self.manifest_path = self.job_dir / TIMELINE_MANIFEST_FILE

    def create(self, segments: list[dict[str, Any]]) -> dict[str, Any]:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        normalized_segments = [
            {
                "segment_id": to_str(segment.get("segment_id"), ""),
                "type": to_str(segment.get("type"), "narration"),
                "script_text": to_str(segment.get("script_text"), ""),
                "video_clip": {
                    "start_s": to_float(
                        as_dict(segment.get("video_clip")).get("start_s"), 0.0
                    ),
                    "end_s": to_float(
                        as_dict(segment.get("video_clip")).get("end_s"), 0.0
                    ),
                },
                "tts_audio_path": None,
                "subtitle_path": None,
                "alignment_score": None,
                "status": "pending",
                "input_fingerprint": "",
                "locked": False,
                "locked_at": None,
            }
            for segment in segments
        ]
        manifest: dict[str, Any] = {
            "version": "1.0",
            "job_id": str(uuid.uuid4()),
            "source_video_fingerprint": "",
            "segments": normalized_segments,
            "assembly_order": [
                segment["segment_id"] for segment in normalized_segments
            ],
            "human_confirmed": False,
            "confirmed_at": None,
        }
        self._validate_manifest(manifest)
        self._atomic_write(manifest)
        return manifest

    def load(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        with self.manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid manifest format: {self.manifest_path}")
        self._validate_manifest(data)
        return data

    def update_segment(self, segment_id: str, field: str, value: Any) -> dict[str, Any]:
        if not field:
            raise ValueError("field cannot be empty")

        data = self.load()
        segment = self._find_segment(data, segment_id)
        protected_fields = {"script_text", "video_clip", "type"}
        if bool(segment.get("locked", False)) and field in protected_fields:
            raise ValueError(
                f"Segment {segment_id} is locked; cannot modify protected field: {field}"
            )

        if field == "status" and to_str(value, "") not in SEGMENT_STATUSES:
            raise ValueError(f"Invalid segment status: {value}")
        if field == "type" and to_str(value, "") not in SEGMENT_TYPES:
            raise ValueError(f"Invalid segment type: {value}")
        if field == "video_clip":
            clip = as_dict(value)
            start_s = to_float(clip.get("start_s"), 0.0)
            end_s = to_float(clip.get("end_s"), 0.0)
            if end_s < start_s:
                raise ValueError(
                    "video_clip.end_s must be greater than or equal to start_s"
                )
            value = {"start_s": start_s, "end_s": end_s}

        segment[field] = value
        self._validate_manifest(data)
        self._atomic_write(data)
        return data

    def lock_segment(self, segment_id: str) -> dict[str, Any]:
        data = self.load()
        segment = self._find_segment(data, segment_id)
        segment["locked"] = True
        segment["locked_at"] = _now_iso8601()
        segment["status"] = "locked"
        self._validate_manifest(data)
        self._atomic_write(data)
        return data

    def get_pending_segments(self) -> list[dict[str, Any]]:
        data = self.load()
        segments = (
            data.get("segments", []) if isinstance(data.get("segments"), list) else []
        )
        return [
            segment
            for segment in segments
            if isinstance(segment, dict)
            and to_str(segment.get("status"), "pending") not in {"done", "locked"}
        ]

    def get_assembly_order(self) -> list[str]:
        data = self.load()
        order = data.get("assembly_order", [])
        if not isinstance(order, list):
            return []
        return [to_str(item, "") for item in order]

    def _atomic_write(self, data: dict[str, Any]) -> None:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        lock_path = self.manifest_path.with_suffix(".lock")
        payload = json.dumps(data, ensure_ascii=False, indent=2)

        with lock_path.open("w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                with tmp_path.open("w", encoding="utf-8") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                os.rename(tmp_path, self.manifest_path)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def _find_segment(self, data: dict[str, Any], segment_id: str) -> dict[str, Any]:
        segments = (
            data.get("segments", []) if isinstance(data.get("segments"), list) else []
        )
        for segment in segments:
            if isinstance(segment, dict) and segment.get("segment_id") == segment_id:
                return segment
        raise ValueError(f"Segment not found: {segment_id}")

    @staticmethod
    def _validate_manifest(data: dict[str, Any]) -> None:
        valid, errors = validate_llm_output(data, TIMELINE_MANIFEST_SCHEMA)
        if not valid:
            raise ValueError(f"Timeline manifest validation failed: {errors[0]}")


__all__ = [
    # FFmpeg 基础设施
    "FFMPEG_BIN",
    "FFPROBE_BIN",
    "FFmpegError",
    "validate_input_file",
    "prepare_output_path",
    "float_fraction",
    "to_int",
    "to_float",
    "to_str",
    "as_dict",
    "as_list",
    "run_ffmpeg",
    "run_ffprobe",
    # Job 管理
    "JOB_JSON_SCHEMA_V3",
    "TIMELINE_MANIFEST_SCHEMA",
    "Gate",
    "JobManifest",
    "TimelineManifest",
    "SEGMENT_TYPES",
    "SEGMENT_STATUSES",
    "TIMELINE_MANIFEST_FILE",
    "cleanup_old_jobs",
    "maybe_cleanup",
    "get_peak_memory_mb",
    "load_config",
    "validate_llm_output",
]
