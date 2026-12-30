"""MkDocs build hook that syncs tutorial notebooks from `notebooks/` into `docs/tutorials/`.

This avoids duplicating `.ipynb` files in the repository while allowing `mkdocs-jupyter`
to render the numbered tutorial series in `notebooks/` directly as visual tutorials.
"""

import shutil
from pathlib import Path

# `0X_[0-9]_*` picks up the numbered tutorials (01.1, 02.3, 05.2, ...).
TUTORIAL_PATTERNS = (
    "01_[0-9]_*.ipynb",
    "02_[0-9]_*.ipynb",
    "03_*.ipynb",
    "04_*.ipynb",
    "05_[0-9]_*.ipynb",
)


def on_pre_build(config, **kwargs) -> None:
    repo_root = Path(config["config_file_path"]).resolve().parent
    notebooks_dir = repo_root / "notebooks"
    target_dir = Path(config["docs_dir"]) / "tutorials"
    target_dir.mkdir(parents=True, exist_ok=True)

    synced_names: set[str] = set()
    for pattern in TUTORIAL_PATTERNS:
        for nb_path in sorted(notebooks_dir.glob(pattern)):
            synced_names.add(nb_path.name)
            dest = target_dir / nb_path.name
            if not dest.exists() or nb_path.stat().st_mtime > dest.stat().st_mtime:
                shutil.copy2(nb_path, dest)

    # Remove stale notebooks from docs/tutorials/ that were deleted or renamed in notebooks/
    for existing in target_dir.glob("*.ipynb"):
        if existing.name not in synced_names:
            existing.unlink()

