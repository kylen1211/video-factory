"""Centralized logging setup for video-factory.

Replace ``logging.basicConfig(...)`` in every module's ``main()`` with::

    from tools.core.log_setup import setup_logging
    setup_logging(log_level=args.log_level, job_dir=getattr(args, "job_dir", None))

Handlers created:

1. **StreamHandler** -> stderr (level = *log_level*)
2. **RotatingFileHandler** -> ``<project>/logs/error.log`` (WARNING+ only, 10 MB x 5)
3. **FileHandler** -> ``<job_dir>/pipeline.log`` (DEBUG, when *job_dir* provided)

Author: Jimi
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Canonical format shared by every handler
LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s %(message)s"

# Global error log relative to project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_GLOBAL_LOG_DIR = _PROJECT_ROOT / "logs"
_GLOBAL_ERROR_LOG = _GLOBAL_LOG_DIR / "error.log"

# RotatingFileHandler size limits
_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
_BACKUP_COUNT = 5

_setup_done = False


def setup_logging(
    log_level: str = "INFO",
    job_dir: str | os.PathLike[str] | None = None,
) -> None:
    """Configure the root logger once with console + file handlers.

    Safe to call multiple times -- handlers are attached only on the first
    invocation.

    Args:
        log_level: Logging level name (``DEBUG``, ``INFO``, ``WARNING``, ...).
        job_dir: Optional job directory.  When provided a per-job
            ``pipeline.log`` capturing *all* levels is created inside it.
    """
    global _setup_done  # noqa: PLW0603
    if _setup_done:
        return
    _setup_done = True

    level = getattr(logging, str(log_level or "INFO").upper(), logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # root accepts everything; handlers filter

    # -- 1. Console (stderr) ---------------------------------------------------
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # -- 2. Global error log (WARNING+) ----------------------------------------
    try:
        _GLOBAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_handler = RotatingFileHandler(
            str(_GLOBAL_ERROR_LOG),
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        err_handler.setLevel(logging.WARNING)
        err_handler.setFormatter(formatter)
        root.addHandler(err_handler)
    except OSError:
        logging.warning("Cannot create global error log at %s", _GLOBAL_ERROR_LOG)

    # -- 3. Per-job log (optional, DEBUG level) --------------------------------
    if job_dir is not None:
        job_path = Path(str(job_dir)).resolve()
        if job_path.is_dir():
            try:
                job_handler = logging.FileHandler(
                    str(job_path / "pipeline.log"),
                    encoding="utf-8",
                )
                job_handler.setLevel(logging.DEBUG)
                job_handler.setFormatter(formatter)
                root.addHandler(job_handler)
            except OSError:
                logging.warning("Cannot create job log in %s", job_path)
