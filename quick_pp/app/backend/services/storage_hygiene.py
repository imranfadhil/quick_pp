"""Production Background Storage Hygiene & Stale-File Sweeper.

Prevents unbounded disk growth on long-running server/lab deployments by
periodically pruning expired temporary artifacts while never touching active
jobs or persisted user reports (unless explicitly opted in via ``QPP_REPORT_TTL_DAYS``):

- Expired async job directories & artifacts (``/tmp/quick_pp_async_jobs``)
- Expired batch evaluation previews (``/tmp/quick_pp_batch_previews``)
- Stale inter-worker merged-DF cache pickles/stamps (``/tmp/qpp_well_cache_sync``)
- Stale staged LAS/Parquet uploads (``uploads/import_staging``, ``uploads/las_db``,
  ``uploads/las``, ``uploads/parquet``) beyond TTL or capacity cap
- Stale legacy report job status JSON files (``static/reports/_jobs/*.json``)
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_INTERVAL_SECONDS = 900  # 15 minutes
DEFAULT_CACHE_FILE_TTL_SECONDS = 7200  # 2 hours (4x the 30-min cache TTL)
DEFAULT_UPLOAD_TTL_SECONDS = 86400  # 24 hours
DEFAULT_UPLOAD_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_REPORT_JOB_JSON_TTL_SECONDS = 86400  # 24 hours


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if raw.isdigit():
        return max(minimum, int(raw))
    return default


def _prune_old_files_in_dir(
    directory: Path,
    *,
    now: float,
    ttl_seconds: int,
    max_bytes: Optional[int] = None,
    suffixes: Optional[Tuple[str, ...]] = None,
) -> int:
    """Remove files (or empty subdirs) older than ``ttl_seconds`` and enforce optional byte cap."""
    if not directory.is_dir():
        return 0
    removed = 0
    survivors: List[Tuple[float, Path, int]] = []
    total_bytes = 0

    for entry in list(directory.iterdir()):
        try:
            if entry.is_dir():
                mtime = entry.stat().st_mtime
                if (now - mtime) > ttl_seconds:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
                continue
            if not entry.is_file():
                continue
            if suffixes and not entry.name.endswith(suffixes):
                continue
            st = entry.stat()
            if (now - st.st_mtime) > ttl_seconds:
                entry.unlink(missing_ok=True)
                removed += 1
            else:
                survivors.append((st.st_mtime, entry, st.st_size))
                total_bytes += st.st_size
        except OSError:
            continue

    if max_bytes is not None and total_bytes > max_bytes:
        survivors.sort(key=lambda item: item[0])
        while survivors and total_bytes > max_bytes:
            _, oldest_path, oldest_size = survivors.pop(0)
            try:
                oldest_path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
            total_bytes = max(0, total_bytes - oldest_size)

    return removed


def run_storage_cleanup(
    *,
    now: Optional[float] = None,
    upload_dirs: Optional[List[Path]] = None,
    shared_cache_dir: Optional[Path] = None,
    report_jobs_dir: Optional[Path] = None,
    reports_root_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """Execute one bounded, non-destructive sweep of stale backend temporary files."""
    ts = time.time() if now is None else float(now)
    summary: Dict[str, int] = {
        "async_jobs_removed": 0,
        "batch_previews_removed": 0,
        "well_cache_files_removed": 0,
        "upload_files_removed": 0,
        "report_job_files_removed": 0,
        "expired_reports_removed": 0,
    }

    # 1. Expired async jobs & artifacts
    try:
        from quick_pp.app.backend.services.job_manager import get_job_manager

        summary["async_jobs_removed"] = get_job_manager().cleanup_expired()
    except Exception as exc:
        logger.debug("Storage hygiene: async jobs cleanup skipped: %s", exc)

    # 2. Expired multi-well batch evaluation previews
    try:
        from quick_pp.app.backend.services.batch_preview_store import (
            batch_preview_store,
        )

        summary["batch_previews_removed"] = batch_preview_store.cleanup_expired()
    except Exception as exc:
        logger.debug("Storage hygiene: batch previews cleanup skipped: %s", exc)

    # 3. Stale inter-worker well cache pickles/stamps (/tmp/qpp_well_cache_sync)
    cache_ttl = _env_int(
        "QPP_CACHE_FILE_TTL_SECONDS", DEFAULT_CACHE_FILE_TTL_SECONDS, minimum=300
    )
    cache_dir = (
        shared_cache_dir
        if shared_cache_dir is not None
        else Path(tempfile.gettempdir()) / "qpp_well_cache_sync"
    )
    summary["well_cache_files_removed"] = _prune_old_files_in_dir(
        cache_dir,
        now=ts,
        ttl_seconds=cache_ttl,
        suffixes=(".pkl", ".stamp", ".tmp"),
    )

    # 4. Stale staged/temporary LAS/Parquet uploads
    upload_ttl = _env_int(
        "QPP_UPLOAD_TTL_SECONDS", DEFAULT_UPLOAD_TTL_SECONDS, minimum=300
    )
    upload_cap = _env_int(
        "QPP_UPLOAD_MAX_BYTES", DEFAULT_UPLOAD_MAX_BYTES, minimum=64 * 1024 * 1024
    )
    targets = (
        upload_dirs
        if upload_dirs is not None
        else [
            Path("uploads/import_staging"),
            Path("uploads/las_db"),
            Path("uploads/las"),
            Path("uploads/parquet"),
        ]
    )
    per_dir_cap = max(64 * 1024 * 1024, upload_cap // max(1, len(targets)))
    for udir in targets:
        summary["upload_files_removed"] += _prune_old_files_in_dir(
            udir,
            now=ts,
            ttl_seconds=upload_ttl,
            max_bytes=per_dir_cap,
        )

    # 5. Stale legacy report job status JSON files (never touches actual reports unless opted in)
    rjobs_ttl = _env_int(
        "QPP_REPORT_JOB_JSON_TTL_SECONDS",
        DEFAULT_REPORT_JOB_JSON_TTL_SECONDS,
        minimum=300,
    )
    rjobs_dir = (
        report_jobs_dir
        if report_jobs_dir is not None
        else Path("quick_pp/app/backend/static/reports/_jobs")
    )
    summary["report_job_files_removed"] = _prune_old_files_in_dir(
        rjobs_dir,
        now=ts,
        ttl_seconds=rjobs_ttl,
        suffixes=(".json", ".tmp"),
    )

    # 6. Optional opt-in TTL for generated report folders (disabled by default: QPP_REPORT_TTL_DAYS=0)
    report_ttl_days = _env_int("QPP_REPORT_TTL_DAYS", 0, minimum=0)
    if report_ttl_days > 0:
        r_root = (
            reports_root_dir
            if reports_root_dir is not None
            else Path("quick_pp/app/backend/static/reports")
        )
        if r_root.is_dir():
            cutoff_sec = report_ttl_days * 86400
            for child in list(r_root.iterdir()):
                if child.name.startswith("_") or not child.is_dir():
                    continue
                try:
                    if (ts - child.stat().st_mtime) > cutoff_sec:
                        shutil.rmtree(child, ignore_errors=True)
                        summary["expired_reports_removed"] += 1
                except OSError:
                    continue

    total_removed = sum(summary.values())
    if total_removed > 0:
        logger.info(
            "Storage hygiene sweep removed %d stale artifact(s): %s",
            total_removed,
            summary,
        )
    return summary


async def production_storage_cleanup_loop() -> None:
    """Periodic asyncio loop running :func:`run_storage_cleanup` in non-demo deployments."""
    interval = _env_int(
        "QPP_CLEANUP_INTERVAL_SECONDS", DEFAULT_SWEEP_INTERVAL_SECONDS, minimum=60
    )
    while True:
        await asyncio.sleep(interval)
        try:
            await asyncio.to_thread(run_storage_cleanup)
        except Exception as exc:
            logger.warning("Periodic storage hygiene sweep failed: %s", exc)


__all__ = [
    "production_storage_cleanup_loop",
    "run_storage_cleanup",
]
