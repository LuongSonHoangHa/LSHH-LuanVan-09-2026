"""Atomic persistence, lightweight split+config fingerprinting, progress tracking, and run locks."""

from __future__ import annotations

import contextlib
import getpass
import hashlib
import json
import os
import shutil
import socket
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from shopee_match.config import ModelSpec

SPLIT_FILES_FOR_FINGERPRINT = (
    "train.csv",
    "val.csv",
    "test_en.csv",
    "test_vi.csv",
    "label_map.json",
)

TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "timm",
    "transformers",
    "open_clip_torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "Pillow",
    "huggingface_hub",
    "safetensors",
)


def canonical_hash(obj: Any) -> str:
    """Return a deterministic SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a small file (e.g. split CSVs)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def compute_fingerprint(splits_dir: Path, spec: ModelSpec) -> str:
    """Compute a lightweight, account- and path-independent fingerprint.

    Only hashes the model hyper-parameters and split CSV/label_map contents so that
    a checkpoint started on one Google account can safely resume on another.
    """
    split_hashes: Dict[str, str] = {}
    for fname in SPLIT_FILES_FOR_FINGERPRINT:
        fpath = splits_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing split file required for fingerprint: {fpath}. Run data preparation first."
            )
        split_hashes[fname] = file_sha256(fpath)
    return canonical_hash(
        {
            "model": spec.key,
            "hyperparams": spec.fingerprint_dict(),
            "splits": split_hashes,
        }
    )


def read_json(path: Path) -> Any:
    """Read and parse a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    """Atomically write a JSON object via a temporary sibling file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def torch_save(path: Path, obj: Any, staging_dir: Optional[Path] = None) -> None:
    """Atomically save a PyTorch checkpoint, optionally staging on fast local disk first."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_target = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    if staging_dir is not None:
        staging_dir = Path(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        local_tmp = staging_dir / f"{path.stem}.{os.getpid()}.pt.tmp"
        torch.save(obj, local_tmp)
        shutil.copyfile(local_tmp, temp_target)
        local_tmp.unlink(missing_ok=True)
    else:
        torch.save(obj, temp_target)
    os.replace(temp_target, path)


def progress(model_root: Path, **kwargs: Any) -> None:
    """Update progress.json heartbeat in the model result directory."""
    now = time.time()
    payload = {
        "updated_unix": now,
        "updated_utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **kwargs,
    }
    write_json(Path(model_root) / "progress.json", payload)


def clear_stale_lock(model_root: Path) -> bool:
    """Remove ACTIVE_RUN lock directory if present. Returns True if removed."""
    lock_dir = Path(model_root) / "ACTIVE_RUN"
    if lock_dir.exists():
        shutil.rmtree(lock_dir)
        return True
    return False


@contextlib.contextmanager
def writer_lock(model_root: Path) -> Iterator[None]:
    """Acquire an exclusive directory lock in model_root/ACTIVE_RUN."""
    model_root = Path(model_root)
    model_root.mkdir(parents=True, exist_ok=True)
    lock_dir = model_root / "ACTIVE_RUN"
    try:
        lock_dir.mkdir()
    except FileExistsError as exc:
        info_path = lock_dir / "info.json"
        detail = ""
        if info_path.exists():
            detail = f" Lock info: {info_path.read_text(encoding='utf-8').strip()}"
        raise RuntimeError(
            f"ACTIVE_RUN exists at {lock_dir}.{detail} "
            "Stop any other active Colab session for this model first. "
            "If the previous runtime disconnected, set CLEAR_STALE_LOCK = True in the recovery cell and re-run."
        ) from exc
    try:
        write_json(
            lock_dir / "info.json",
            {
                "started_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "host": socket.gethostname(),
                "user": getpass.getuser(),
                "pid": os.getpid(),
            },
        )
        yield
    finally:
        if lock_dir.exists():
            shutil.rmtree(lock_dir, ignore_errors=True)


def collect_versions() -> Dict[str, Optional[str]]:
    """Collect installed versions of tracked libraries without failing if optional ones are absent."""
    versions: Dict[str, Optional[str]] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def write_runtime_and_experiment(
    model_root: Path,
    spec: ModelSpec,
    fingerprint: str,
    device_str: str,
    seed: int,
) -> None:
    """Write runtime.json and verify/write experiment.json without blocking cross-account resume."""
    import torch

    model_root = Path(model_root)
    model_root.mkdir(parents=True, exist_ok=True)

    gpu_name = None
    if device_str.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    versions = collect_versions()
    runtime_info = {
        "device": device_str,
        "gpu": gpu_name,
        "cuda": torch.version.cuda,
        "seed": seed,
        "host": socket.gethostname(),
        "updated_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": versions,
    }
    write_json(model_root / "runtime.json", runtime_info)

    exp_path = model_root / "experiment.json"
    exp_core = {
        "model": spec.key,
        "dir_name": spec.dir_name,
        "display_name": spec.display_name,
        "fingerprint": fingerprint,
        "hyperparams": spec.fingerprint_dict(),
    }
    if exp_path.exists():
        existing = read_json(exp_path)
        if existing.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"Experiment fingerprint mismatch in {exp_path}.\n"
                f"  Expected: {existing.get('fingerprint')}\n"
                f"  Current : {fingerprint}\n"
                "The split CSVs or model hyper-parameters changed since this experiment started. "
                "Use a new EXPERIMENT folder or restore the original split/config."
            )
        prev_versions = existing.get("initial_versions", {})
        diffs = {
            k: (prev_versions.get(k), versions.get(k))
            for k in TRACKED_PACKAGES
            if prev_versions.get(k) != versions.get(k)
        }
        if diffs:
            print(f"[WARN] Resuming on a runtime with slightly different package versions: {diffs}", flush=True)
    else:
        write_json(exp_path, {**exp_core, "initial_versions": versions})

