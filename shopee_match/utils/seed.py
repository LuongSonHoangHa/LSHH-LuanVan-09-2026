"""Deterministic seeding and cross-GPU-safe RNG state checkpointing."""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_determinism() -> None:
    """Configure deterministic cuDNN flags without crashing on unsupported CUDA kernels."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass


def rng_state(device: Any) -> Dict[str, Any]:
    """Capture CPU, NumPy, Python, and CUDA RNG states on CPU."""
    import torch

    cuda_states = None
    if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in torch.cuda.get_rng_state_all()]
    return {
        "torch": torch.get_rng_state().cpu(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "cuda": cuda_states,
    }


def restore_rng(state: Dict[str, Any], device: Any) -> None:
    """Restore saved RNG states safely across accounts or different GPU counts."""
    import torch

    if not state:
        return
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("python") is not None:
        random.setstate(state["python"])
    saved_cuda = state.get("cuda")
    if (
        saved_cuda is not None
        and getattr(device, "type", str(device)) == "cuda"
        and torch.cuda.is_available()
    ):
        n_avail = torch.cuda.device_count()
        for idx in range(min(len(saved_cuda), n_avail)):
            torch.cuda.set_rng_state(saved_cuda[idx].cpu(), device=idx)

