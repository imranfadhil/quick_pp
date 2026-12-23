"""Durable disk-backed preview store for multi-well batch evaluations.

Stores preview manifests as JSON and per-(well, zone) computed/baseline tables
as Parquet files under a dedicated cache directory so previews survive process
restarts and do not pin hundreds of megabytes in Python heap memory.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

PREVIEW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
DEFAULT_TTL_SECONDS = 1800
DEFAULT_MAX_PREVIEWS = 128
DEFAULT_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_ACTIVE_PREVIEW_STATUSES = frozenset({"running", "queued"})

_store_lock = threading.RLock()


def _default_max_previews() -> int:
    raw = os.environ.get("QPP_BATCH_PREVIEW_MAX_COUNT", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    return DEFAULT_MAX_PREVIEWS


def _default_max_bytes() -> int:
    raw = os.environ.get("QPP_BATCH_PREVIEW_MAX_BYTES", "").strip()
    if raw.isdigit() and int(raw) >= 1024 * 1024:
        return int(raw)
    return DEFAULT_MAX_BYTES


def _safe_segment(value: str) -> str:
    """Convert an arbitrary well or zone name into a safe filename token."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not cleaned:
        cleaned = "item"
    return cleaned[:64]


def _default_root_dir() -> Path:
    env_dir = os.environ.get("QUICK_PP_BATCH_PREVIEW_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "quick_pp_batch_previews"


class DurableBatchPreviewStore:
    """Filesystem-backed TTL store for multi-well batch evaluation previews."""

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        max_previews: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else _default_root_dir()
        self.ttl_seconds = ttl_seconds
        self.max_previews = (
            int(max_previews) if max_previews is not None else _default_max_previews()
        )
        self.max_bytes = (
            int(max_bytes) if max_bytes is not None else _default_max_bytes()
        )

    def _validate_preview_id(self, preview_id: str) -> str:
        if not PREVIEW_ID_RE.match(preview_id or ""):
            raise ValueError("Invalid batch preview identifier")
        return preview_id

    def _preview_dir(self, preview_id: str) -> Path:
        safe_id = self._validate_preview_id(preview_id)
        target = (self.root_dir / safe_id).resolve()
        root_resolved = self.root_dir.resolve()
        if target.parent != root_resolved:
            raise ValueError("Invalid batch preview path")
        return target

    def _manifest_path(self, preview_id: str) -> Path:
        return self._preview_dir(preview_id) / "manifest.json"

    def _pair_paths(
        self, preview_id: str, well_name: str, zone: str, pair_idx: int
    ) -> Tuple[Path, Path]:
        base = self._preview_dir(preview_id)
        stem = f"{pair_idx:04d}_{_safe_segment(well_name)}_{_safe_segment(zone)}"
        return base / f"{stem}_computed.parquet", base / f"{stem}_baseline.parquet"

    def _dir_size_bytes(self, directory: Path) -> int:
        total = 0
        if not directory.exists():
            return 0
        for child in directory.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    continue
        return total

    def cleanup_expired(self) -> int:
        """Delete expired or corrupted preview directories."""
        removed = 0
        now = time.time()
        with _store_lock:
            if not self.root_dir.exists():
                return 0
            for child in list(self.root_dir.iterdir()):
                if not child.is_dir():
                    continue
                manifest_file = child / "manifest.json"
                expired = False
                if not manifest_file.exists():
                    try:
                        expired = (now - child.stat().st_mtime) > self.ttl_seconds
                    except OSError:
                        expired = True
                else:
                    try:
                        data = json.loads(manifest_file.read_text(encoding="utf-8"))
                        expired = float(data.get("expires_at", 0.0)) <= now
                    except (OSError, ValueError, TypeError):
                        expired = True
                if expired:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
        return removed

    def _enforce_capacity(self, incoming_bytes: int = 0) -> None:
        if not self.root_dir.exists():
            return
        evictable: List[Tuple[float, Path, int]] = []
        active_count = 0
        total_bytes = 0
        for child in self.root_dir.iterdir():
            if not child.is_dir():
                continue
            size = self._dir_size_bytes(child)
            total_bytes += size
            manifest_file = child / "manifest.json"
            created_at = 0.0
            status = ""
            if manifest_file.exists():
                try:
                    data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    created_at = float(data.get("created_at", 0.0))
                    status = str(data.get("status") or "").strip().lower()
                except (OSError, ValueError, TypeError):
                    created_at = 0.0
                    status = ""
            # Never delete an in-flight student preview directory under concurrent load.
            if status in _ACTIVE_PREVIEW_STATUSES:
                active_count += 1
                continue
            evictable.append((created_at, child, size))
        evictable.sort(key=lambda item: item[0])
        while evictable and (
            (active_count + len(evictable)) >= self.max_previews
            or (total_bytes + incoming_bytes) > self.max_bytes
        ):
            _, oldest_dir, oldest_size = evictable.pop(0)
            shutil.rmtree(oldest_dir, ignore_errors=True)
            total_bytes = max(0, total_bytes - oldest_size)

    def create(
        self,
        preview_id: str,
        project_id: int,
        request_payload: Dict[str, Any],
        total: int,
        status: str = "running",
    ) -> Dict[str, Any]:
        """Initialize a new preview directory and manifest."""
        now = time.time()
        manifest: Dict[str, Any] = {
            "preview_id": self._validate_preview_id(preview_id),
            "project_id": int(project_id),
            "status": status,
            "created_at": now,
            "expires_at": now + self.ttl_seconds,
            "total": int(total),
            "completed": 0,
            "current_well": None,
            "current_zone": None,
            "cancel_requested": False,
            "error": None,
            "request": request_payload,
            "results": [],
            "items": {},
            "warnings": [],
        }
        with _store_lock:
            self.cleanup_expired()
            self._enforce_capacity()
            pdir = self._preview_dir(preview_id)
            pdir.mkdir(parents=True, exist_ok=True)
            self._write_manifest_unlocked(preview_id, manifest)
        return manifest

    def _write_manifest_unlocked(
        self, preview_id: str, manifest: Dict[str, Any]
    ) -> None:
        mpath = self._manifest_path(preview_id)
        tmp_name = f".{mpath.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
        tmp_path = mpath.with_name(tmp_name)
        tmp_path.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
        tmp_path.replace(mpath)

    def read_manifest(
        self, project_id: int, preview_id: str
    ) -> Optional[Dict[str, Any]]:
        """Read a live manifest if owned by ``project_id`` and not expired."""
        with _store_lock:
            try:
                mpath = self._manifest_path(preview_id)
            except ValueError:
                return None
            if not mpath.exists():
                return None
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if float(manifest.get("expires_at", 0.0)) <= time.time():
                shutil.rmtree(mpath.parent, ignore_errors=True)
                return None
            if int(manifest.get("project_id", -1)) != int(project_id):
                return None
            return manifest

    def update_manifest(
        self,
        project_id: int,
        preview_id: str,
        **updates: Any,
    ) -> Optional[Dict[str, Any]]:
        """Update top-level manifest fields atomically."""
        with _store_lock:
            manifest = self.read_manifest(project_id, preview_id)
            if manifest is None:
                return None
            manifest.update(updates)
            self._write_manifest_unlocked(preview_id, manifest)
            return manifest

    def save_pair(
        self,
        project_id: int,
        preview_id: str,
        well_name: str,
        zone: str,
        fingerprint: str,
        computed: pd.DataFrame,
        baseline: pd.DataFrame,
        result_entry: Dict[str, Any],
        pair_idx: int,
        warnings: Optional[List[str]] = None,
    ) -> None:
        """Persist one computed/baseline pair as Parquet and record it in manifest."""
        computed_path, baseline_path = self._pair_paths(
            preview_id, well_name, zone, pair_idx
        )
        computed_path.parent.mkdir(parents=True, exist_ok=True)
        computed.to_parquet(computed_path, index=False)
        baseline.to_parquet(baseline_path, index=False)

        item_key = f"{well_name}\x1f{zone}"
        with _store_lock:
            manifest = self.read_manifest(project_id, preview_id)
            if manifest is None:
                return
            manifest["items"][item_key] = {
                "well_name": well_name,
                "zone": zone,
                "fingerprint": fingerprint,
                "computed_file": computed_path.name,
                "baseline_file": baseline_path.name,
                "saved": False,
            }
            manifest["results"].append(result_entry)
            manifest["completed"] = len(manifest["results"])
            if warnings:
                manifest.setdefault("warnings", []).extend(warnings)
            self._write_manifest_unlocked(preview_id, manifest)

    def record_pair_error(
        self,
        project_id: int,
        preview_id: str,
        result_entry: Dict[str, Any],
    ) -> None:
        """Append a failed well/zone entry and increment progress count."""
        with _store_lock:
            manifest = self.read_manifest(project_id, preview_id)
            if manifest is None:
                return
            manifest["results"].append(result_entry)
            manifest["completed"] = len(manifest["results"])
            self._write_manifest_unlocked(preview_id, manifest)

    def load_pair(
        self, project_id: int, preview_id: str, well_name: str, zone: str
    ) -> Optional[Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]]:
        """Load item metadata plus computed and baseline DataFrames for one pair."""
        manifest = self.read_manifest(project_id, preview_id)
        if manifest is None:
            return None
        item_key = f"{well_name}\x1f{zone}"
        meta = manifest.get("items", {}).get(item_key)
        if not meta:
            return None
        pdir = self._preview_dir(preview_id)
        computed_path = pdir / str(meta["computed_file"])
        baseline_path = pdir / str(meta["baseline_file"])
        if not computed_path.exists() or not baseline_path.exists():
            return None
        return meta, pd.read_parquet(computed_path), pd.read_parquet(baseline_path)

    def mark_pair_saved(
        self, project_id: int, preview_id: str, well_name: str, zone: str
    ) -> None:
        """Mark one previewed well/zone item as saved inside the manifest."""
        item_key = f"{well_name}\x1f{zone}"
        with _store_lock:
            manifest = self.read_manifest(project_id, preview_id)
            if manifest is None:
                return
            if item_key in manifest.get("items", {}):
                manifest["items"][item_key]["saved"] = True
                for res in manifest.get("results", []):
                    if res.get("well_name") == well_name and res.get("zone") == zone:
                        res["status"] = "saved"
                self._write_manifest_unlocked(preview_id, manifest)

    def request_cancel(self, project_id: int, preview_id: str) -> bool:
        """Flag an active preview job for graceful cancellation."""
        with _store_lock:
            manifest = self.read_manifest(project_id, preview_id)
            if manifest is None:
                return False
            manifest["cancel_requested"] = True
            if manifest.get("status") == "running":
                manifest["status"] = "cancelled"
            self._write_manifest_unlocked(preview_id, manifest)
            return True

    def is_cancelled(self, project_id: int, preview_id: str) -> bool:
        """Return True if cancellation was requested or the preview was deleted."""
        manifest = self.read_manifest(project_id, preview_id)
        if manifest is None:
            return True
        return bool(manifest.get("cancel_requested", False))

    def delete(self, project_id: int, preview_id: str) -> bool:
        """Delete a preview directory if owned by ``project_id``."""
        with _store_lock:
            manifest = self.read_manifest(project_id, preview_id)
            if manifest is None:
                return False
            shutil.rmtree(self._preview_dir(preview_id), ignore_errors=True)
            return True


batch_preview_store = DurableBatchPreviewStore()

__all__ = [
    "DurableBatchPreviewStore",
    "PREVIEW_ID_RE",
    "batch_preview_store",
]
