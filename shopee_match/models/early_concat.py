"""M4: Early Concat MLP + ArcFace over frozen M1 (E5) and M2 (NFNet) embeddings."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from shopee_match.config import ModelSpec
from shopee_match.models.arcface import ArcMarginProduct
from shopee_match.models.layers import EarlyConcatFusionMLP


class EarlyConcatArcFaceModel(nn.Module):
    """MLP fusion head trained with ArcFace on concatenated [img_emb ; txt_emb] (1024-d -> 512-d)."""

    def __init__(self, spec: ModelSpec, num_classes: int, in_dim: int = 1024):
        super().__init__()
        self.mlp = EarlyConcatFusionMLP(
            in_dim=in_dim,
            hidden_dim=spec.hidden_dim,
            embed_dim=spec.embed_dim,
            dropout=spec.dropout,
        )
        self.arc_head = ArcMarginProduct(spec.embed_dim, num_classes, s=spec.arc_s, m=spec.arc_m)

    def encode_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.mlp(batch["features"])

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        emb = self.encode_batch(batch)
        if labels is not None:
            return self.arc_head(emb, labels), emb
        return (emb,)

    def optimizer_param_groups(self, lr_backbone: float, lr_head: float) -> List[Dict[str, Any]]:
        del lr_backbone
        return [{"params": list(self.mlp.parameters()) + list(self.arc_head.parameters()), "lr": lr_head}]

