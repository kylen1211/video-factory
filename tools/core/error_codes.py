"""Failure classification taxonomy for pipeline error codes. — Jimi"""

from __future__ import annotations

from enum import Enum


class ErrorCategory(Enum):
    RETRYABLE = "retryable"
    NON_RETRYABLE = "non_retryable"
    DEGRADABLE = "degradable"


ERROR_REGISTRY: dict[str, ErrorCategory] = {
    # Ingest
    "E_GATE1_DURATION": ErrorCategory.NON_RETRYABLE,
    "E_GATE1_RESOLUTION": ErrorCategory.NON_RETRYABLE,
    "E_YTDLP_DOWNLOAD": ErrorCategory.RETRYABLE,
    "E_YTDLP_INFO": ErrorCategory.RETRYABLE,
    "E_WHISPERX_EMPTY": ErrorCategory.DEGRADABLE,
    "E_WHISPERX_FAILED": ErrorCategory.RETRYABLE,
    "E_DEP_YTDLP_MISSING": ErrorCategory.NON_RETRYABLE,
    "E_DEP_WHISPERX_MISSING": ErrorCategory.NON_RETRYABLE,
    # Analysis
    "E_ANALYSIS_SCRIPT_EMPTY": ErrorCategory.NON_RETRYABLE,
    "E_ANALYSIS_NO_SUBTITLES": ErrorCategory.NON_RETRYABLE,
    "E_GATE2_SCHEMA": ErrorCategory.NON_RETRYABLE,
    "E_GATE2_COVERAGE": ErrorCategory.DEGRADABLE,
    "E_GATE2_SUBTITLE_COUNT": ErrorCategory.NON_RETRYABLE,
    "E_GATE2_SCRIPT_LENGTH": ErrorCategory.DEGRADABLE,
    "E_GATE2_DATA_POINTS": ErrorCategory.DEGRADABLE,
    # TTS
    "E_TTS_CHUNK_FAILED": ErrorCategory.RETRYABLE,
    "E_TTS_VOICE_UNAVAILABLE": ErrorCategory.RETRYABLE,
    "E_GATE3_SYNC": ErrorCategory.NON_RETRYABLE,
    # Produce
    "E_GATE4_OUTPUT_EMPTY": ErrorCategory.NON_RETRYABLE,
    "E_GATE4_CLIPPING": ErrorCategory.DEGRADABLE,
    "E_GATE4_DURATION": ErrorCategory.NON_RETRYABLE,
    "E_PRODUCE_FFMPEG": ErrorCategory.RETRYABLE,
    # D3 extensions
    "E_ALIGNMENT_P95": ErrorCategory.DEGRADABLE,
    "E_CONSISTENCY_LOW": ErrorCategory.DEGRADABLE,
    "E_FINGERPRINT_MISMATCH": ErrorCategory.NON_RETRYABLE,
    "E_SEGMENT_LOCKED": ErrorCategory.NON_RETRYABLE,
    "E_MANIFEST_INVALID": ErrorCategory.NON_RETRYABLE,
    "E_PREFLIGHT_FFMPEG": ErrorCategory.NON_RETRYABLE,
    "E_PREFLIGHT_DISK": ErrorCategory.NON_RETRYABLE,
}

_DEFAULT_CATEGORY = ErrorCategory.NON_RETRYABLE

_MAX_RETRIES: dict[ErrorCategory, int] = {
    ErrorCategory.RETRYABLE: 2,
    ErrorCategory.DEGRADABLE: 1,
    ErrorCategory.NON_RETRYABLE: 0,
}


def classify_error(error_code: str) -> ErrorCategory:
    """Return the category of an error code. Unknown codes default to NON_RETRYABLE."""
    return ERROR_REGISTRY.get(error_code, _DEFAULT_CATEGORY)


def is_retryable(error_code: str) -> bool:
    """Check if an error code is retryable."""
    return classify_error(error_code) == ErrorCategory.RETRYABLE


def max_retries(error_code: str) -> int:
    """Return maximum retry count for an error code."""
    return _MAX_RETRIES[classify_error(error_code)]
