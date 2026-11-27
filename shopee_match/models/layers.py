"""Shared neural network layers (GeM, masked pooling, projection, fusion MLP) and state helpers."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM(nn.Module):
    """Generalized Mean Pooling computed in float32 for FP16 AMP numerical stability."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.eps = eps
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * float(p))
        else:
            self.register_buffer("p", torch.ones(1) * float(p))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.float().clamp(min=1.0, max=6.0)
        x32 = x.float().clamp(min=self.eps).pow(p)
        pooled = F.avg_pool2d(x32, (x32.size(-2), x32.size(-1))).pow(1.0 / p)
        return pooled.flatten(1)


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute attention-masked mean pooling over sequence length in float32."""
    mask = attention_mask.unsqueeze(-1).float()
    summed = torch.sum(last_hidden_state.float() * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denom


class ProjectionHead(nn.Module):
    """Linear projection (no bias) + BatchNorm1d returning L2-normalized embeddings."""

    def __init__(self, in_dim: int, embed_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim, bias=False)
        self.bn = nn.BatchNorm1d(embed_dim)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.constant_(self.bn.weight, 1.0)
        nn.init.constant_(self.bn.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn(self.proj(x.float()))
        return F.normalize(out, p=2, dim=1)


class EarlyConcatFusionMLP(nn.Module):
    """Feature-level nonlinear fusion MLP: 1024 -> 1024 (BN+GELU+Dropout) -> 512 (BN+L2)."""

    def __init__(
        self,
        in_dim: int = 1024,
        hidden_dim: int = 1024,
        embed_dim: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.bn2 = nn.BatchNorm1d(embed_dim)

        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_normal_(self.fc2.weight)
        nn.init.constant_(self.bn1.weight, 1.0)
        nn.init.constant_(self.bn1.bias, 0.0)
        nn.init.constant_(self.bn2.weight, 1.0)
        nn.init.constant_(self.bn2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.bn1(self.fc1(x.float()))))
        out = self.bn2(self.fc2(h))
        return F.normalize(out, p=2, dim=1)


def trainable_state_keys(model: nn.Module) -> set[str]:
    """Return keys of all trainable parameters plus buffers of modules with trainable params."""
    keys: set[str] = set()
    for mod_name, mod in model.named_modules():
        local_params = list(mod.named_parameters(recurse=False))
        has_trainable = any(p.requires_grad for _, p in local_params)
        if not has_trainable:
            continue
        prefix = f"{mod_name}." if mod_name else ""
        for pname, p in local_params:
            if p.requires_grad:
                keys.add(prefix + pname)
        for bname, _ in mod.named_buffers(recurse=False):
            keys.add(prefix + bname)
    return keys


def trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract CPU copies of trainable parameters and mutable buffers only (compact for Drive)."""
    keep = trainable_state_keys(model)
    full = model.state_dict()
    return {k: full[k].detach().cpu().clone() for k in sorted(keep) if k in full}


def load_trainable_state_dict(
    model: nn.Module,
    saved: Dict[str, torch.Tensor],
    skip_prefixes: Iterable[str] = (),
) -> None:
    """Load trainable weights into model with strict verification against expected trainable keys."""
    expected = {
        k
        for k in trainable_state_keys(model)
        if not any(k.startswith(pref) for pref in skip_prefixes)
    }
    filtered_saved = {
        k: v
        for k, v in saved.items()
        if not any(k.startswith(pref) for pref in skip_prefixes)
    }
    missing = expected - set(filtered_saved.keys())
    unexpected = set(filtered_saved.keys()) - expected
    if missing or unexpected:
        raise RuntimeError(
            f"Trainable state_dict mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}"
        )
    model.load_state_dict(filtered_saved, strict=False)


def param_counts(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """Move all tensor entries of a collated batch dictionary onto target device."""
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }

