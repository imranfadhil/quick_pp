"""Dedicated Background Heavy-Job Worker Process for ``quick_pp``.

Pulls JSON task envelopes from Redis (``QPP_REDIS_URL``) via ``BLPOP``, executes
registered subsurface workloads (deliverables/project archive export, pre-flight
checks, handover import, multi-well SHF/FWL/ML compute, FDP/CPI report generation)
under a strict global concurrency cap, and periodically sweeps stale temporary
backend files.

Run via:
    ``quick_pp worker`` (or ``python -m quick_pp.app.backend.worker``)
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from quick_pp.app.backend.services.job_manager import AsyncJobManager, get_job_manager
from quick_pp.app.backend.services.storage_hygiene import (
    DEFAULT_SWEEP_INTERVAL_SECONDS,
    run_storage_cleanup,
)

logger = logging.getLogger("quick_pp.worker")


def _default_worker_concurrency() -> int:
    raw = os.environ.get("QPP_WORKER_CONCURRENCY", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return min(8, int(raw))
    cpus = os.cpu_count() or 1
    return 1 if cpus <= 2 else min(2, cpus // 2)


def _default_cleanup_interval() -> int:
    raw = os.environ.get("QPP_CLEANUP_INTERVAL_SECONDS", "").strip()
    if raw.isdigit() and int(raw) >= 60:
        return int(raw)
    return DEFAULT_SWEEP_INTERVAL_SECONDS


def run_worker_once(
    manager: AsyncJobManager,
    *,
    timeout_seconds: int = 1,
) -> bool:
    """Pop and synchronously execute at most one job from Redis (returns True if one ran)."""
    item = manager.pop_next_job(timeout_seconds=timeout_seconds)
    if item is None:
        return False
    project_id, job_id = item
    manager.execute_job(project_id, job_id)
    return True


def run_worker_loop(
    *,
    concurrency: Optional[int] = None,
    manager: Optional[AsyncJobManager] = None,
    poll_timeout_seconds: int = 5,
    max_jobs: Optional[int] = None,
) -> None:
    """Run the long-lived Redis heavy-job worker loop with graceful shutdown & periodic cleanup."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s | %(name)s | %(message)s",
    )

    mgr = manager or get_job_manager()
    if not mgr.uses_redis:
        logger.error(
            "QPP_REDIS_URL is not configured; `quick_pp worker` requires Redis "
            "(e.g. QPP_REDIS_URL=redis://redis:6379/0)."
        )
        sys.exit(1)

    # Ensure DB engine and schema are initialized before accepting jobs
    try:
        from quick_pp.app.backend.main import get_db_connector

        get_db_connector()
    except Exception as exc:
        logger.exception("Failed to initialize database connector in worker: %s", exc)
        sys.exit(1)

    # Wait briefly for Redis readiness on container cold boot
    rcli = mgr.get_redis_client()
    for attempt in range(1, 16):
        try:
            rcli.ping()
            break
        except Exception as exc:
            if attempt == 15:
                logger.error("Redis unreachable after 15 attempts: %s", exc)
                sys.exit(1)
            logger.warning("Waiting for Redis (%d/15): %s", attempt, exc)
            time.sleep(1.0)

    workers = max(
        1,
        int(concurrency if concurrency is not None else _default_worker_concurrency()),
    )
    cleanup_interval = _default_cleanup_interval()
    stop_event = threading.Event()
    slots = threading.Semaphore(workers)

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info(
            "Received signal %s; draining in-flight jobs before exit...", signum
        )
        stop_event.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_signal)

    logger.info(
        "quick_pp worker started (concurrency=%d, queue=%s, jobs_dir=%s, cleanup_every=%ds)",
        workers,
        mgr.queue_key,
        mgr.root_dir,
        cleanup_interval,
    )

    # Initial storage hygiene sweep on worker startup
    try:
        run_storage_cleanup()
    except Exception as exc:
        logger.warning("Initial storage hygiene sweep failed: %s", exc)
    last_cleanup = time.monotonic()

    dispatched = 0
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="qpp-worker-slot"
    ) as pool:
        while not stop_event.is_set():
            if max_jobs is not None and dispatched >= max_jobs:
                break

            now_mono = time.monotonic()
            if (now_mono - last_cleanup) >= cleanup_interval:
                last_cleanup = now_mono
                try:
                    run_storage_cleanup()
                except Exception as exc:
                    logger.warning("Periodic storage hygiene sweep failed: %s", exc)

            # Never pop a job from Redis unless a worker slot is free
            if not slots.acquire(timeout=1.0):
                continue

            if stop_event.is_set():
                slots.release()
                break

            try:
                item = mgr.pop_next_job(timeout_seconds=poll_timeout_seconds)
            except Exception as exc:
                slots.release()
                logger.warning("Redis BLPOP error (retrying in 2s): %s", exc)
                stop_event.wait(2.0)
                continue

            if item is None:
                slots.release()
                continue

            project_id, job_id = item
            dispatched += 1
            logger.info("Executing job %s (project=%s)", job_id, project_id)

            def _run_and_release(pid: int = project_id, jid: str = job_id) -> None:
                try:
                    mgr.execute_job(pid, jid)
                finally:
                    slots.release()

            pool.submit(_run_and_release)

    logger.info("quick_pp worker exited cleanly (processed %d job(s)).", dispatched)


if __name__ == "__main__":
    run_worker_loop()
