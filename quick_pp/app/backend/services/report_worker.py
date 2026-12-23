"""Isolated ``ProcessPoolExecutor`` Worker Pool for Heavy Report & Matplotlib Rendering.

Offloads CPU-bound Matplotlib figure generation and PDF compilation out of the
FastAPI asyncio event loop and away from Matplotlib's non-thread-safe global
state using a bounded ``spawn`` process pool.
"""

from __future__ import annotations

import asyncio
import atexit
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

_POOL_LOCK = threading.Lock()
_REPORT_EXECUTOR: Optional[ProcessPoolExecutor] = None


def _default_worker_count() -> int:
    env_val = os.environ.get("QPP_REPORT_WORKERS", "").strip()
    if env_val.isdigit() and int(env_val) >= 1:
        return int(env_val)
    return max(1, min(2, os.cpu_count() or 1))


def get_report_executor() -> ProcessPoolExecutor:
    """Return the lazily initialized singleton ``ProcessPoolExecutor``."""
    global _REPORT_EXECUTOR
    with _POOL_LOCK:
        if _REPORT_EXECUTOR is None:
            ctx = multiprocessing.get_context("spawn")
            _REPORT_EXECUTOR = ProcessPoolExecutor(
                max_workers=_default_worker_count(),
                mp_context=ctx,
            )
            atexit.register(shutdown_report_pool)
        return _REPORT_EXECUTOR


def shutdown_report_pool(*, wait: bool = False) -> None:
    """Gracefully terminate the isolated report worker pool on server shutdown."""
    global _REPORT_EXECUTOR
    with _POOL_LOCK:
        if _REPORT_EXECUTOR is not None:
            try:
                _REPORT_EXECUTOR.shutdown(wait=wait, cancel_futures=True)
            except Exception:
                pass
            _REPORT_EXECUTOR = None


def run_in_report_pool(
    fn: Callable[..., T],
    *args: Any,
    timeout_s: float = 120.0,
) -> T:
    """Synchronously submit a top-level picklable rendering function to the isolated pool."""
    executor = get_report_executor()
    future = executor.submit(fn, *args)
    return future.result(timeout=timeout_s)


async def async_run_in_report_pool(
    fn: Callable[..., T],
    *args: Any,
    timeout_s: float = 120.0,
) -> T:
    """Asynchronously offload a picklable report/Matplotlib job without blocking FastAPI."""
    loop = asyncio.get_running_loop()
    executor = get_report_executor()
    coro = loop.run_in_executor(executor, fn, *args)
    return await asyncio.wait_for(coro, timeout=timeout_s)


def _render_matplotlib_png_worker(
    title: str,
    x_values: list[float],
    y_values: list[float],
    dpi: int = 120,
) -> bytes:
    """Top-level picklable Matplotlib Agg renderer used by report offload workers & tests."""
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5, 3), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(x_values, y_values, linewidth=1.5)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


__all__ = [
    "async_run_in_report_pool",
    "get_report_executor",
    "run_in_report_pool",
    "shutdown_report_pool",
    "_render_matplotlib_png_worker",
]
