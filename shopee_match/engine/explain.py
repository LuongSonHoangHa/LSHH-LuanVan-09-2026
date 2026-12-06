"""Model explainability: Grad-CAM (NFNet-F0 & OpenCLIP ViT-B/32) and Word-level Text Occlusion."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from shopee_match.config import IMAGE_SHORT_SIDE, IMAGE_TRAIN_SIZE

# Smooth perceptual Turbo-like 9-stop colormap (RGB in [0, 255]) — pure NumPy, no matplotlib/cv2 needed.
_COLORMAP_STOPS = np.array(
    [
        [48, 18, 59],     # 0.000 deep indigo
        [68, 84, 196],    # 0.125 royal blue
        [43, 152, 237],   # 0.250 sky cyan
        [32, 204, 178],   # 0.375 teal
        [122, 232, 102],  # 0.500 lime green
        [226, 224, 58],   # 0.625 warm yellow
        [253, 154, 42],   # 0.750 orange
        [232, 74, 34],    # 0.875 vermilion
        [156, 14, 24],    # 1.000 deep crimson
    ],
    dtype=np.float32,
)
_COLORMAP_POS = np.linspace(0.0, 1.0, len(_COLORMAP_STOPS), dtype=np.float32)

_CROP_TRANSFORM = T.Compose(
    [
        T.Resize(IMAGE_SHORT_SIDE, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(IMAGE_TRAIN_SIZE),
    ]
)


@dataclass(frozen=True)
class PairGradCAMResult:
    """Pairwise Cosine-similarity Grad-CAM overlays for two product images."""

    model_key: str
    method_label: str
    cosine: float
    image_a_cropped: Image.Image
    image_b_cropped: Image.Image
    gradcam_a: Image.Image
    gradcam_b: Image.Image
    cam_a_raw: np.ndarray
    cam_b_raw: np.ndarray
    latency_ms: float


@dataclass(frozen=True)
class SingleGradCAMResult:
    """Grad-CAM overlay for a single product image (used when catalog is empty)."""

    model_key: str
    method_label: str
    cosine: Optional[float]
    image_cropped: Image.Image
    gradcam_overlay: Image.Image
    cam_raw: np.ndarray
    latency_ms: float


@dataclass(frozen=True)
class TokenImportance:
    """Importance score for one word measured via leave-one-word-out occlusion."""

    token: str
    delta: float       # base_cosine - occluded_cosine (>0 supports match, <0 reduces similarity)
    importance: float  # normalized to [-1.0, 1.0] for rendering


@dataclass(frozen=True)
class PairTextOcclusionResult:
    """Pairwise word-level occlusion attributions for two product titles."""

    model_key: str
    method_label: str
    base_cosine: float
    tokens_a: List[TokenImportance]
    tokens_b: List[TokenImportance]
    latency_ms: float


@dataclass(frozen=True)
class SingleTextOcclusionResult:
    """Single-title word occlusion (embedding shift when catalog is empty)."""

    model_key: str
    method_label: str
    tokens: List[TokenImportance]
    latency_ms: float


@dataclass(frozen=True)
class PairExplanationResult:
    """Modality-aware explanation bundle for a pair of products under one model."""

    model_key: str
    modality: str  # "Text" | "Image" | "Multimodal"
    gradcam: Optional[PairGradCAMResult]
    text_occlusion: Optional[PairTextOcclusionResult]
    total_latency_ms: float


@dataclass(frozen=True)
class SingleExplanationResult:
    """Modality-aware explanation bundle for a single product under one model."""

    model_key: str
    modality: str  # "Text" | "Image" | "Multimodal"
    gradcam: Optional[SingleGradCAMResult]
    text_occlusion: Optional[SingleTextOcclusionResult]
    total_latency_ms: float


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)


def _apply_colormap(map_01: np.ndarray) -> np.ndarray:
    """Map a 2D array in [0, 1] to an RGB float32 heatmap array of shape [H, W, 3]."""
    flat = np.clip(map_01.reshape(-1), 0.0, 1.0)
    rgb = np.empty((flat.size, 3), dtype=np.float32)
    for c in range(3):
        rgb[:, c] = np.interp(flat, _COLORMAP_POS, _COLORMAP_STOPS[:, c])
    return rgb.reshape(map_01.shape[0], map_01.shape[1], 3)


def crop_model_view(image: Image.Image, output_size: int = 280) -> Image.Image:
    """Return the exact center-cropped RGB view seen by the model's eval transform."""
    cropped = _CROP_TRANSFORM(image.convert("RGB"))
    if output_size and output_size != cropped.size[0]:
        return cropped.resize((output_size, output_size), Image.Resampling.BICUBIC)
    return cropped


def render_heatmap_overlay(
    base_rgb: Image.Image,
    heatmap_01: np.ndarray,
    alpha: float = 0.52,
) -> Image.Image:
    """Upsample a [H, W] heatmap in [0, 1] and blend smoothly onto base_rgb."""
    w, h = base_rgb.size
    hm_img = Image.fromarray(np.clip(heatmap_01 * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    hm_up = np.asarray(hm_img.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    hm_up = _normalize_map(hm_up)

    color_rgb = _apply_colormap(hm_up)
    base_arr = np.asarray(base_rgb.convert("RGB"), dtype=np.float32)

    # Adaptive alpha keeps low-activation background clean while making peak regions vivid.
    blend = (alpha * (0.22 + 0.78 * hm_up))[..., None]
    out = np.clip((1.0 - blend) * base_arr + blend * color_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _gradcam_from_feat_and_grad(feat: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
    """Compute Grad-CAM map from spatial feature map A and gradient dY/dA."""
    f32 = feat.detach().float()
    g32 = grad.detach().float()
    weights = g32.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * f32).sum(dim=1)).squeeze(0).cpu().numpy()
    cam_n = _normalize_map(cam)
    if float(cam_n.max()) <= 1e-8:
        # Graceful fallback when ReLU zeroes every spatial cell (e.g., strongly opposing negative pair)
        fallback = (g32.abs() * f32.abs()).sum(dim=1).squeeze(0).cpu().numpy()
        cam_n = _normalize_map(fallback)
    return cam_n


def compute_nfnet_pair_gradcam(
    model: Any,
    eval_transform: Any,
    image_a: Image.Image,
    image_b: Image.Image,
    device: torch.device,
    model_key: str = "nfnet_f0",
    method_label: str = "NFNet-F0 Grad-CAM",
    early_concat_model: Any = None,
    txt_emb_a: Optional[np.ndarray] = None,
    txt_emb_b: Optional[np.ndarray] = None,
    alpha: float = 0.52,
    output_size: int = 280,
) -> PairGradCAMResult:
    """Compute pairwise Cosine-similarity Grad-CAM on NFNet-F0 (supports M2, M3, and M4)."""
    t0 = time.perf_counter()
    rgb_a = image_a.convert("RGB")
    rgb_b = image_b.convert("RGB")

    x_pair = torch.stack([eval_transform(rgb_a), eval_transform(rgb_b)], dim=0).to(device)

    model.eval()
    if early_concat_model is not None:
        early_concat_model.eval()

    # Forward backbone under no_grad for CPU speed; attach autograd at final conv feature map A.
    with torch.no_grad():
        feats = model.backbone.forward_features(x_pair)

    feat_a = feats[0:1].detach().float().requires_grad_(True)
    feat_b = feats[1:2].detach().float().requires_grad_(True)

    with torch.enable_grad():
        img_a = model.head(model.gem(feat_a))
        img_b = model.head(model.gem(feat_b))

        if early_concat_model is not None and txt_emb_a is not None and txt_emb_b is not None:
            ta = F.normalize(torch.as_tensor(txt_emb_a, dtype=torch.float32, device=device).view(1, -1), p=2, dim=1)
            tb = F.normalize(torch.as_tensor(txt_emb_b, dtype=torch.float32, device=device).view(1, -1), p=2, dim=1)
            emb_a = early_concat_model.mlp(torch.cat([img_a, ta], dim=1))
            emb_b = early_concat_model.mlp(torch.cat([img_b, tb], dim=1))
        else:
            emb_a = img_a
            emb_b = img_b

        cosine_t = (emb_a * emb_b).sum()
        grad_a, grad_b = torch.autograd.grad(
            cosine_t,
            (feat_a, feat_b),
            retain_graph=False,
            create_graph=False,
        )

    cam_a = _gradcam_from_feat_and_grad(feat_a, grad_a)
    cam_b = _gradcam_from_feat_and_grad(feat_b, grad_b)

    view_a = crop_model_view(rgb_a, output_size=output_size)
    view_b = crop_model_view(rgb_b, output_size=output_size)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PairGradCAMResult(
        model_key=model_key,
        method_label=method_label,
        cosine=float(cosine_t.detach().item()),
        image_a_cropped=view_a,
        image_b_cropped=view_b,
        gradcam_a=render_heatmap_overlay(view_a, cam_a, alpha=alpha),
        gradcam_b=render_heatmap_overlay(view_b, cam_b, alpha=alpha),
        cam_a_raw=cam_a,
        cam_b_raw=cam_b,
        latency_ms=latency_ms,
    )


def compute_nfnet_single_gradcam(
    model: Any,
    eval_transform: Any,
    image: Image.Image,
    device: torch.device,
    model_key: str = "nfnet_f0",
    method_label: str = "NFNet-F0 Grad-CAM",
    target_vector: Optional[np.ndarray] = None,
    alpha: float = 0.52,
    output_size: int = 280,
) -> SingleGradCAMResult:
    """Compute Grad-CAM overlay for a single image on NFNet-F0."""
    t0 = time.perf_counter()
    rgb = image.convert("RGB")
    x = eval_transform(rgb).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        feat_base = model.backbone.forward_features(x)

    feat = feat_base.detach().float().requires_grad_(True)
    cos_val: Optional[float] = None

    with torch.enable_grad():
        pooled = model.gem(feat)
        if target_vector is not None:
            emb = model.head(pooled)
            ref = torch.as_tensor(target_vector, dtype=torch.float32, device=device).view(1, -1)
            ref = F.normalize(ref, p=2, dim=1)
            objective = (emb * ref).sum()
            cos_val = float(objective.detach().item())
        else:
            projected = model.head.bn(model.head.proj(pooled.float()))
            objective = projected.norm(p=2, dim=1).sum()
        (grad,) = torch.autograd.grad(objective, (feat,), retain_graph=False, create_graph=False)

    cam = _gradcam_from_feat_and_grad(feat, grad)
    view = crop_model_view(rgb, output_size=output_size)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return SingleGradCAMResult(
        model_key=model_key,
        method_label=method_label,
        cosine=cos_val,
        image_cropped=view,
        gradcam_overlay=render_heatmap_overlay(view, cam, alpha=alpha),
        cam_raw=cam,
        latency_ms=latency_ms,
    )


def _vit_grid_hw(visual: Any, n_patch_tokens: int) -> Tuple[int, int]:
    gs = getattr(visual, "grid_size", None)
    if isinstance(gs, (tuple, list)) and len(gs) == 2 and int(gs[0]) * int(gs[1]) == n_patch_tokens:
        return int(gs[0]), int(gs[1])
    side = int(round(math.sqrt(n_patch_tokens)))
    if side * side == n_patch_tokens:
        return side, side
    raise RuntimeError(f"Cannot reshape {n_patch_tokens} ViT patch tokens into a 2D spatial grid.")


def _vit_tokens_to_spatial(tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Slice spatial patch tokens (dropping CLS at index 0) and reshape [B, N, D] -> [B, D, gh, gw]."""
    patch = tokens[:, 1:, :]
    return patch.transpose(1, 2).reshape(patch.shape[0], patch.shape[2], gh, gw)


def _vit_finish_last_block(visual: Any, h: torch.Tensor) -> torch.Tensor:
    """Run final ViT block + pooling + projection and return L2-normalized [B, D] embedding."""
    x = visual.transformer.resblocks[-1](h)
    pooled, _ = visual._pool(x)
    if visual.proj is not None:
        pooled = pooled @ visual.proj
    return F.normalize(pooled.float(), p=2, dim=1)


def compute_clip_pair_gradcam(
    model: Any,
    eval_transform: Any,
    image_a: Image.Image,
    image_b: Image.Image,
    device: torch.device,
    model_key: str = "clip_frozen",
    method_label: str = "OpenCLIP ViT-B/32 Grad-CAM",
    txt_emb_a: Optional[np.ndarray] = None,
    txt_emb_b: Optional[np.ndarray] = None,
    alpha: float = 0.52,
    output_size: int = 280,
) -> PairGradCAMResult:
    """Compute pairwise ViT Grad-CAM for OpenCLIP Frozen (M5) and OpenCLIP Fine-tuned (M6)."""
    t0 = time.perf_counter()
    rgb_a = image_a.convert("RGB")
    rgb_b = image_b.convert("RGB")

    x_pair = torch.stack([eval_transform(rgb_a), eval_transform(rgb_b)], dim=0).to(device)
    model.eval()
    visual = model.clip.visual
    param_dtype = next(visual.parameters()).dtype

    # Run patch embedding + all ViT blocks except the last under no_grad for speed.
    with torch.no_grad():
        x = visual._embeds(x_pair.to(param_dtype))
        for block in visual.transformer.resblocks[:-1]:
            x = block(x)

    h_a = x[0:1].detach().to(param_dtype).requires_grad_(True)
    h_b = x[1:2].detach().to(param_dtype).requires_grad_(True)

    with torch.enable_grad():
        img_a = _vit_finish_last_block(visual, h_a)
        img_b = _vit_finish_last_block(visual, h_b)

        if getattr(model, "fusion_mlp", None) is not None and txt_emb_a is not None and txt_emb_b is not None:
            ta = F.normalize(torch.as_tensor(txt_emb_a, dtype=torch.float32, device=device).view(1, -1), p=2, dim=1)
            tb = F.normalize(torch.as_tensor(txt_emb_b, dtype=torch.float32, device=device).view(1, -1), p=2, dim=1)
            emb_a = model.fusion_mlp(torch.cat([img_a, ta], dim=1))
            emb_b = model.fusion_mlp(torch.cat([img_b, tb], dim=1))
        else:
            emb_a = img_a
            emb_b = img_b

        cosine_t = (emb_a * emb_b).sum()
        grad_a, grad_b = torch.autograd.grad(
            cosine_t,
            (h_a, h_b),
            retain_graph=False,
            create_graph=False,
        )

    gh, gw = _vit_grid_hw(visual, h_a.shape[1] - 1)
    cam_a = _gradcam_from_feat_and_grad(_vit_tokens_to_spatial(h_a, gh, gw), _vit_tokens_to_spatial(grad_a, gh, gw))
    cam_b = _gradcam_from_feat_and_grad(_vit_tokens_to_spatial(h_b, gh, gw), _vit_tokens_to_spatial(grad_b, gh, gw))

    view_a = crop_model_view(rgb_a, output_size=output_size)
    view_b = crop_model_view(rgb_b, output_size=output_size)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PairGradCAMResult(
        model_key=model_key,
        method_label=method_label,
        cosine=float(cosine_t.detach().item()),
        image_a_cropped=view_a,
        image_b_cropped=view_b,
        gradcam_a=render_heatmap_overlay(view_a, cam_a, alpha=alpha),
        gradcam_b=render_heatmap_overlay(view_b, cam_b, alpha=alpha),
        cam_a_raw=cam_a,
        cam_b_raw=cam_b,
        latency_ms=latency_ms,
    )


def compute_clip_single_gradcam(
    model: Any,
    eval_transform: Any,
    image: Image.Image,
    device: torch.device,
    model_key: str = "clip_frozen",
    method_label: str = "OpenCLIP ViT-B/32 Grad-CAM",
    alpha: float = 0.52,
    output_size: int = 280,
) -> SingleGradCAMResult:
    """Compute ViT Grad-CAM for a single image on OpenCLIP (used when catalog is empty)."""
    t0 = time.perf_counter()
    rgb = image.convert("RGB")
    x_in = eval_transform(rgb).unsqueeze(0).to(device)
    model.eval()
    visual = model.clip.visual
    param_dtype = next(visual.parameters()).dtype

    with torch.no_grad():
        x = visual._embeds(x_in.to(param_dtype))
        for block in visual.transformer.resblocks[:-1]:
            x = block(x)

    h = x.detach().to(param_dtype).requires_grad_(True)
    with torch.enable_grad():
        x_last = visual.transformer.resblocks[-1](h)
        pooled, _ = visual._pool(x_last)
        if visual.proj is not None:
            pooled = pooled @ visual.proj
        objective = pooled.float().norm(p=2, dim=1).sum()
        (grad,) = torch.autograd.grad(objective, (h,), retain_graph=False, create_graph=False)

    gh, gw = _vit_grid_hw(visual, h.shape[1] - 1)
    cam = _gradcam_from_feat_and_grad(_vit_tokens_to_spatial(h, gh, gw), _vit_tokens_to_spatial(grad, gh, gw))
    view = crop_model_view(rgb, output_size=output_size)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return SingleGradCAMResult(
        model_key=model_key,
        method_label=method_label,
        cosine=None,
        image_cropped=view,
        gradcam_overlay=render_heatmap_overlay(view, cam, alpha=alpha),
        cam_raw=cam,
        latency_ms=latency_ms,
    )


def split_title_words(title: str, max_words: int = 32) -> List[str]:
    """Split a product title into readable word spans, capping very long titles for CPU speed."""
    words = [w for w in str(title).strip().split() if w]
    if len(words) <= max_words:
        return words
    return words[:max_words]


def _make_occluded_variants(words: Sequence[str]) -> List[str]:
    if not words:
        return []
    if len(words) == 1:
        return [""]
    return [" ".join([*words[:i], *words[i + 1 :]]) for i in range(len(words))]


def _normalize_token_importances(words: Sequence[str], deltas: Sequence[float]) -> List[TokenImportance]:
    if not words:
        return []
    max_abs = max((abs(float(d)) for d in deltas), default=0.0)
    out: List[TokenImportance] = []
    for w, d in zip(words, deltas):
        df = float(d)
        imp = (df / max_abs) if max_abs > 1e-8 else 0.0
        out.append(TokenImportance(token=w, delta=df, importance=max(-1.0, min(1.0, imp))))
    return out


def _batched_encode_texts(
    texts: Sequence[str],
    encode_fn: Callable[[Sequence[str]], np.ndarray],
    batch_size: int = 16,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    chunks: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        chunks.append(np.asarray(encode_fn(texts[start : start + batch_size]), dtype=np.float32))
    return np.vstack(chunks).astype(np.float32)


def compute_pair_text_occlusion(
    title_a: str,
    title_b: str,
    encode_for_a_fn: Callable[[Sequence[str]], np.ndarray],
    encode_for_b_fn: Callable[[Sequence[str]], np.ndarray],
    model_key: str,
    method_label: str,
    max_words: int = 32,
    batch_size: int = 16,
) -> PairTextOcclusionResult:
    """Compute leave-one-word-out text occlusion importance for a product title pair.

    `encode_for_a_fn(texts)` returns L2-normalized model embeddings for candidate variants of Item A
    (using Item A's fixed image embedding for multimodal models); `encode_for_b_fn` does the same for Item B.
    Positive delta = removing the word lowers Cosine similarity (the word supports the match).
    """
    t0 = time.perf_counter()
    words_a = split_title_words(title_a, max_words=max_words)
    words_b = split_title_words(title_b, max_words=max_words)
    clean_a = " ".join(words_a) if words_a else str(title_a).strip()
    clean_b = " ".join(words_b) if words_b else str(title_b).strip()

    occ_a = _make_occluded_variants(words_a)
    occ_b = _make_occluded_variants(words_b)

    # Batch original + occluded variants per side (or all together when encoders share the same function).
    if encode_for_a_fn is encode_for_b_fn:
        all_texts = [clean_a, clean_b, *occ_a, *occ_b]
        all_vecs = _batched_encode_texts(all_texts, encode_for_a_fn, batch_size=batch_size)
        vec_a0 = all_vecs[0]
        vec_b0 = all_vecs[1]
        vecs_a_occ = all_vecs[2 : 2 + len(occ_a)]
        vecs_b_occ = all_vecs[2 + len(occ_a) :]
    else:
        vecs_a = _batched_encode_texts([clean_a, *occ_a], encode_for_a_fn, batch_size=batch_size)
        vecs_b = _batched_encode_texts([clean_b, *occ_b], encode_for_b_fn, batch_size=batch_size)
        vec_a0 = vecs_a[0]
        vecs_a_occ = vecs_a[1:]
        vec_b0 = vecs_b[0]
        vecs_b_occ = vecs_b[1:]

    base_cos = float(np.dot(vec_a0, vec_b0))
    deltas_a = [base_cos - float(np.dot(v, vec_b0)) for v in vecs_a_occ]
    deltas_b = [base_cos - float(np.dot(vec_a0, v)) for v in vecs_b_occ]

    # Normalize jointly across both titles so color intensities are directly comparable between A and B.
    max_abs = max((abs(d) for d in (*deltas_a, *deltas_b)), default=0.0)
    tokens_a = [
        TokenImportance(
            token=w,
            delta=float(d),
            importance=max(-1.0, min(1.0, float(d) / max_abs)) if max_abs > 1e-8 else 0.0,
        )
        for w, d in zip(words_a, deltas_a)
    ]
    tokens_b = [
        TokenImportance(
            token=w,
            delta=float(d),
            importance=max(-1.0, min(1.0, float(d) / max_abs)) if max_abs > 1e-8 else 0.0,
        )
        for w, d in zip(words_b, deltas_b)
    ]

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return PairTextOcclusionResult(
        model_key=model_key,
        method_label=method_label,
        base_cosine=base_cos,
        tokens_a=tokens_a,
        tokens_b=tokens_b,
        latency_ms=latency_ms,
    )


def compute_single_text_occlusion(
    title: str,
    encode_fn: Callable[[Sequence[str]], np.ndarray],
    model_key: str,
    method_label: str,
    max_words: int = 32,
    batch_size: int = 16,
) -> SingleTextOcclusionResult:
    """Compute single-title word salience via semantic shift 1 - cos(e_orig, e_occluded)."""
    t0 = time.perf_counter()
    words = split_title_words(title, max_words=max_words)
    clean = " ".join(words) if words else str(title).strip()
    occ = _make_occluded_variants(words)

    vecs = _batched_encode_texts([clean, *occ], encode_fn, batch_size=batch_size)
    vec0 = vecs[0]
    deltas = [1.0 - float(np.dot(vec0, v)) for v in vecs[1:]]
    tokens = _normalize_token_importances(words, deltas)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return SingleTextOcclusionResult(
        model_key=model_key,
        method_label=method_label,
        tokens=tokens,
        latency_ms=latency_ms,
    )
