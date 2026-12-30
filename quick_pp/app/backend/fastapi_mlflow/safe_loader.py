"""Safe MLflow Model Artifact & URI Validator.

Restricts MLflow model loading to allowlisted server-managed directories / trusted
registry URIs and blocks arbitrary pickle/cloudpickle/joblib deserialization (RCE)
in favor of safe serialization formats (ONNX, skops, XGBoost/LightGBM JSON/UBJ).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence
from urllib.parse import urlparse
from urllib.request import url2pathname


class UnsafeModelArtifactError(ValueError):
    """Raised when an MLflow model URI or artifact violates security allowlist policy."""


ALLOWED_SAFE_FLAVORS = frozenset({"onnx", "skops", "xgboost", "lightgbm"})
ALLOWED_SAFE_EXTENSIONS = frozenset(
    {".onnx", ".skops", ".json", ".ubj", ".txt", ".yaml", ".yml"}
)
FORBIDDEN_UNSAFE_EXTENSIONS = frozenset(
    {".pkl", ".pickle", ".cloudpickle", ".joblib", ".dill", ".pth", ".pt"}
)


def _resolve_allowed_roots(
    allowed_roots: Optional[Sequence[str | Path]] = None,
) -> List[Path]:
    roots: List[Path] = []
    if allowed_roots is not None:
        for r in allowed_roots:
            roots.append(Path(r).expanduser().resolve())
    else:
        env_roots = os.environ.get("QPP_MLFLOW_ALLOWED_ROOTS", "").strip()
        if env_roots:
            for item in env_roots.split(os.pathsep):
                if item.strip():
                    roots.append(Path(item.strip()).expanduser().resolve())
        else:
            roots.append((Path.cwd() / "mlruns").resolve())
            roots.append((Path.cwd() / "mlartifacts").resolve())
    return roots


def validate_mlflow_model_uri(
    model_uri: str,
    *,
    allowed_roots: Optional[Sequence[str | Path]] = None,
    allow_registry_models: bool = True,
) -> str:
    """Validate that ``model_uri`` points only to a trusted internal registry or allowlisted root.

    Blocks arbitrary remote URLs (``http://``, ``s3://``, ``gs://``), path traversal (``..``),
    and local filesystem paths outside ``allowed_roots``.
    """
    uri = str(model_uri or "").strip()
    if not uri:
        raise UnsafeModelArtifactError("Empty MLflow model URI is not permitted.")
    if ".." in Path(uri).parts or "/../" in uri or uri.startswith("../"):
        raise UnsafeModelArtifactError(
            f"Path traversal ('..') is forbidden in MLflow model URI: {uri!r}"
        )

    # Treat Windows drive-letter local paths (e.g. `C:\mlruns\...` or `D:/mlruns/...`)
    # as local filesystem paths instead of letting `urlparse` misread the drive letter as a URI scheme.
    is_windows_drive_path = (
        len(uri) >= 2
        and uri[0].isalpha()
        and uri[1] == ":"
        and (len(uri) == 2 or uri[2] in ("\\", "/"))
    )
    if is_windows_drive_path:
        parsed = None
        scheme = ""
    else:
        parsed = urlparse(uri)
        scheme = (parsed.scheme or "").lower()

    if scheme == "models":
        if not allow_registry_models:
            raise UnsafeModelArtifactError(
                "Registry 'models:/' URIs are disabled by policy."
            )
        # Require clean models:/<name>/<version_or_stage> format
        clean_path = uri[len("models:/") :].strip("/")
        parts = [p for p in clean_path.split("/") if p]
        if len(parts) < 2 or any(".." in p for p in parts):
            raise UnsafeModelArtifactError(
                f"Malformed MLflow registry URI {uri!r}; expected 'models:/<name>/<version>'."
            )
        return uri

    if scheme in ("", "file"):
        raw_path = url2pathname(parsed.path) if (scheme == "file" and parsed is not None) else uri
        resolved = Path(raw_path).expanduser().resolve()
        roots = _resolve_allowed_roots(allowed_roots)
        if not any(resolved == root or root in resolved.parents for root in roots):
            raise UnsafeModelArtifactError(
                f"Model path '{resolved}' is outside allowlisted MLflow directories: "
                f"{[str(r) for r in roots]}."
            )
        return str(resolved)

    raise UnsafeModelArtifactError(
        f"Untrusted MLflow URI scheme '{scheme}' in {uri!r}. "
        "Only allowlisted local directories or internal 'models:/' registry URIs are permitted."
    )


def inspect_mlflow_artifact_dir(
    artifact_dir: str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> dict:
    """Inspect a local MLflow model directory and block pickle/cloudpickle/joblib artifacts
    unless ``allow_unsafe_pickle=True`` is explicitly requested.
    """
    root = Path(artifact_dir).expanduser().resolve()
    if not root.exists():
        raise UnsafeModelArtifactError(
            f"MLflow artifact directory does not exist: '{root}'."
        )

    unsafe_files: List[str] = []
    safe_files: List[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        rel = str(p.relative_to(root))
        if ext in FORBIDDEN_UNSAFE_EXTENSIONS:
            unsafe_files.append(rel)
        elif ext in ALLOWED_SAFE_EXTENSIONS:
            safe_files.append(rel)

    if unsafe_files and not allow_unsafe_pickle:
        raise UnsafeModelArtifactError(
            f"Blocked unsafe serialized model artifact(s) {unsafe_files} in '{root}'. "
            "Export models in a safe format (ONNX, skops, XGBoost/LightGBM JSON/UBJ) "
            "to prevent arbitrary pickle code execution."
        )

    return {
        "artifact_dir": str(root),
        "safe_files": sorted(safe_files),
        "unsafe_files": sorted(unsafe_files),
        "verified_safe": len(unsafe_files) == 0,
    }


def safe_load_mlflow_model(
    model_uri: str,
    *,
    allowed_roots: Optional[Sequence[str | Path]] = None,
    allow_unsafe_pickle: bool = False,
):
    """Validate URI & artifact safety before delegating to ``mlflow.pyfunc.load_model``."""
    validated_uri = validate_mlflow_model_uri(model_uri, allowed_roots=allowed_roots)
    if not validated_uri.startswith("models:/"):
        inspect_mlflow_artifact_dir(
            validated_uri, allow_unsafe_pickle=allow_unsafe_pickle
        )

    from mlflow.pyfunc import load_model

    return load_model(validated_uri)
