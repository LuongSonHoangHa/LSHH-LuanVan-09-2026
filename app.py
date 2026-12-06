"""Local Streamlit web application for SQLite catalog product matching and 6-model pairwise comparison."""

from __future__ import annotations

import html
import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import streamlit as st
from PIL import Image

from shopee_match.config import MODEL_ORDER
from shopee_match.engine.catalog import (
    DATASET_CHOICES,
    CatalogMatch,
    CatalogSearchResult,
    SQLiteCatalogStore,
    index_missing_products,
)
from shopee_match.engine.explain import (
    PairExplanationResult,
    PairGradCAMResult,
    PairTextOcclusionResult,
    TokenImportance,
)
from shopee_match.engine.inference import (
    MODEL_META,
    MODEL_META_BY_KEY,
    DemoSample,
    ModelPrediction,
    ModelStatus,
    PairwiseInferenceEngine,
    default_checkpoints_dir,
    load_demo_samples,
    load_locked_eval_params,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG_DIR = REPO_ROOT / "data" / "catalog_db"
IMAGES_ZIP_PATH = REPO_ROOT / "data" / "processed" / "images.zip"
SPLITS_DIR_PATH = REPO_ROOT / "data" / "processed" / "splits"
MIN_OCCLUSION_DELTA = 0.02

st.set_page_config(
    page_title="Product Matching — Catalog & 6-Model Comparator",
    layout="wide",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stAppDeployButton"],
        [data-testid="stMainMenu"],
        [data-testid="stMainMenuButton"],
        [data-testid="stToolbarActions"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #ffffff;
            padding: 1.35rem 1.65rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.10);
        }
        .main-header h1 {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            color: #ffffff;
        }
        .main-header p {
            margin: 0;
            font-size: 0.92rem;
            color: #cbd5e1;
            line-height: 1.45;
        }
        .summary-banner {
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin: 1rem 0 1.2rem 0;
            border: 1px solid #e2e8f0;
            background: #ffffff;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        .summary-banner.same {
            border-left: 6px solid #16a34a;
            background: #f0fdf4;
        }
        .summary-banner.diff {
            border-left: 6px solid #dc2626;
            background: #fef2f2;
        }
        .summary-banner.new-group {
            border-left: 6px solid #2563eb;
            background: #eff6ff;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #64748b;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 800;
            color: #0f172a;
        }
        .model-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            min-height: 208px;
        }
        .model-card.same {
            border-top: 4px solid #16a34a;
        }
        .model-card.diff {
            border-top: 4px solid #dc2626;
        }
        .model-card.unavail {
            border-top: 4px solid #94a3b8;
            background: #f8fafc;
            opacity: 0.88;
        }
        .match-row-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .match-row-card.same {
            border-left: 4px solid #16a34a;
        }
        .match-row-card.diff {
            border-left: 4px solid #94a3b8;
        }
        .card-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.35rem;
        }
        .model-code {
            font-weight: 700;
            font-size: 0.82rem;
            color: #1e293b;
            letter-spacing: 0.03em;
        }
        .mod-pill {
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            background: #e2e8f0;
            color: #334155;
        }
        .model-title {
            font-size: 0.96rem;
            font-weight: 600;
            color: #0f172a;
            margin-bottom: 0.55rem;
            line-height: 1.3;
        }
        .verdict-pill {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
            letter-spacing: 0.02em;
        }
        .verdict-same {
            background: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
        }
        .verdict-diff {
            background: #fee2e2;
            color: #991b1b;
            border: 1px solid #fca5a5;
        }
        .verdict-new {
            background: #dbeafe;
            color: #1d4ed8;
            border: 1px solid #93c5fd;
        }
        .verdict-unavail {
            background: #e2e8f0;
            color: #475569;
            border: 1px solid #cbd5e1;
        }
        .stats-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            color: #334155;
            margin-bottom: 0.45rem;
        }
        .stats-row strong {
            color: #0f172a;
        }
        .gauge-wrap {
            position: relative;
            height: 10px;
            background: #e2e8f0;
            border-radius: 999px;
            margin: 0.45rem 0 0.5rem 0;
            overflow: visible;
        }
        .gauge-fill-same {
            height: 100%;
            background: linear-gradient(90deg, #4ade80, #16a34a);
            border-radius: 999px;
        }
        .gauge-fill-diff {
            height: 100%;
            background: linear-gradient(90deg, #fca5a5, #dc2626);
            border-radius: 999px;
        }
        .gauge-thresh {
            position: absolute;
            top: -4px;
            width: 3px;
            height: 18px;
            background: #0f172a;
            border-radius: 2px;
        }
        .card-foot {
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: #64748b;
            margin-top: 0.35rem;
        }
        .gradcam-legend {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            font-size: 0.8rem;
            color: #475569;
            margin: 0.35rem 0 0.75rem 0;
        }
        .gradcam-bar {
            flex: 0 0 180px;
            height: 11px;
            border-radius: 999px;
            border: 1px solid #cbd5e1;
            background: linear-gradient(90deg, #30123b 0%, #4454c4 15%, #2b98ed 30%, #20ccb2 45%, #7ae866 60%, #e2e03a 75%, #fd9a2a 88%, #9c0e18 100%);
        }
        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 6px;
            vertical-align: middle;
        }
        .status-dot.ready {
            background-color: #16a34a;
        }
        .status-dot.pending {
            background-color: #d97706;
        }
        .occ-legend {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            font-size: 0.8rem;
            color: #475569;
            margin: 0.35rem 0 0.65rem 0;
        }
        .occ-swatch {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 3px;
            margin-right: 4px;
            vertical-align: middle;
        }
        .occ-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            line-height: 2.05;
            margin-bottom: 0.45rem;
        }
        .tok-chip {
            display: inline-block;
            padding: 0.12rem 0.42rem;
            margin: 0.12rem 0.18rem 0.12rem 0;
            border-radius: 6px;
            font-size: 0.88rem;
            font-weight: 500;
            cursor: help;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_base_engine(
    results_root_str: str,
    pretrained_dir_str: str,
) -> PairwiseInferenceEngine:
    return PairwiseInferenceEngine(
        results_root=Path(results_root_str),
        pretrained_dir=Path(pretrained_dir_str),
        repo_root=REPO_ROOT,
        device="auto",
    )


def _get_loaded_engine(
    results_root_str: str,
    pretrained_dir_str: str,
    selected_keys: Sequence[str],
) -> PairwiseInferenceEngine:
    engine = _get_base_engine(results_root_str=results_root_str, pretrained_dir_str=pretrained_dir_str)
    engine.load_models(selected_keys=tuple(selected_keys))
    return engine


@st.cache_data(show_spinner=False)
def _cached_demo_samples() -> List[DemoSample]:
    return load_demo_samples(REPO_ROOT)


def _init_session_state(locked_params: Dict[str, Dict[str, float]]) -> None:
    defaults = {
        # Tab 2: Pairwise comparison state
        "uploader_nonce": 0,
        "title_a": "",
        "title_b": "",
        "sample_img_a": None,
        "sample_img_b": None,
        "sample_expected_same": None,
        "sample_label": None,
        "last_results": None,
        "last_meta": None,
        "last_explanation": None,
        # Tab 1: SQLite Catalog matching state
        "cat_uploader_nonce": 0,
        "cat_delete_nonce": 0,
        "cat_confirm_clear": False,
        "cat_title": "",
        "cat_sample_img": None,
        "cat_last_search": None,
        "cat_saved_posting": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    for key in MODEL_ORDER:
        t_key = f"thresh_{key}"
        if t_key not in st.session_state:
            st.session_state[t_key] = float(locked_params[key]["tau"])


def _apply_demo_sample(sample: DemoSample) -> None:
    st.session_state["uploader_nonce"] += 1
    st.session_state["title_a"] = sample.title_a
    st.session_state["title_b"] = sample.title_b
    st.session_state["sample_img_a"] = sample.image_a_bytes
    st.session_state["sample_img_b"] = sample.image_b_bytes
    st.session_state["sample_expected_same"] = sample.expected_same
    st.session_state["sample_label"] = sample.label
    st.session_state["last_explanation"] = None


def _clear_inputs() -> None:
    st.session_state["uploader_nonce"] += 1
    st.session_state["title_a"] = ""
    st.session_state["title_b"] = ""
    st.session_state["sample_img_a"] = None
    st.session_state["sample_img_b"] = None
    st.session_state["sample_expected_same"] = None
    st.session_state["sample_label"] = None
    st.session_state["last_results"] = None
    st.session_state["last_meta"] = None
    st.session_state["last_explanation"] = None


def _clear_catalog_inputs() -> None:
    st.session_state["cat_uploader_nonce"] += 1
    st.session_state["cat_title"] = ""
    st.session_state["cat_sample_img"] = None
    st.session_state["cat_last_search"] = None
    st.session_state["cat_saved_posting"] = None


def _build_modality_insight(preds: List[ModelPrediction]) -> str:
    by_key = {p.key: p for p in preds if p.available and p.is_same is not None}
    m1 = by_key.get("e5_large")
    m2 = by_key.get("nfnet_f0")
    primary = by_key.get("late_fusion") or by_key.get("early_concat") or by_key.get("clip_finetune")

    if m1 and m2 and primary:
        if m1.is_same and not m2.is_same:
            return (
                f"Text similarity is above threshold ({m1.cosine:.3f} >= {m1.threshold:.2f}) while image "
                f"similarity is lower ({m2.cosine:.3f} < {m2.threshold:.2f}); {primary.code} predicts "
                f"{'Same Product' if primary.is_same else 'Different Products'}."
            )
        if m2.is_same and not m1.is_same:
            return (
                f"Image similarity is strong ({m2.cosine:.3f} >= {m2.threshold:.2f}) while title similarity "
                f"is lower ({m1.cosine:.3f} < {m1.threshold:.2f}); {primary.code} predicts "
                f"{'Same Product' if primary.is_same else 'Different Products'}."
            )
        if m1.is_same and m2.is_same:
            return "Both Text (M1) and Image (M2) independently agree these listings match."
        return "Both Text (M1) and Image (M2) independently indicate different products."
    return "Comparison uses raw Base L2-normalized embeddings against locked validation thresholds."


def _render_model_card(pred: ModelPrediction) -> None:
    name_esc = html.escape(pred.name)
    note_esc = html.escape(pred.note)
    if not pred.available or pred.cosine is None or pred.is_same is None:
        st.markdown(
            f"""
            <div class="model-card unavail">
              <div class="card-top">
                <span class="model-code">{pred.code}</span>
                <span class="mod-pill">{pred.modality}</span>
              </div>
              <div class="model-title">{name_esc}</div>
              <span class="verdict-pill verdict-unavail">UNAVAILABLE</span>
              <div class="stats-row">
                <span>Threshold τ*</span><strong>{pred.threshold:.2f}</strong>
              </div>
              <div class="card-foot">
                <span>{note_esc}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    status_cls = "same" if pred.is_same else "diff"
    verdict_cls = "verdict-same" if pred.is_same else "verdict-diff"
    verdict_txt = "SAME PRODUCT" if pred.is_same else "DIFFERENT PRODUCT"
    fill_cls = "gauge-fill-same" if pred.is_same else "gauge-fill-diff"
    cos_pct = max(0.0, min(100.0, pred.cosine * 100.0))
    tau_pct = max(0.0, min(98.5, pred.threshold * 100.0))
    margin_sign = "+" if (pred.margin or 0.0) >= 0.0 else ""
    latency_txt = f"{pred.latency_ms:.1f} ms" if pred.latency_ms is not None else "—"

    st.markdown(
        f"""
        <div class="model-card {status_cls}">
          <div class="card-top">
            <span class="model-code">{pred.code}</span>
            <span class="mod-pill">{pred.modality}</span>
          </div>
          <div class="model-title">{name_esc}</div>
          <span class="verdict-pill {verdict_cls}">{verdict_txt}</span>
          <div class="stats-row">
            <span>Cosine: <strong>{pred.cosine:.4f}</strong></span>
            <span>τ*: <strong>{pred.threshold:.2f}</strong> ({margin_sign}{pred.margin:.3f})</span>
          </div>
          <div class="gauge-wrap" title="Cosine similarity vs threshold τ*">
            <div class="{fill_cls}" style="width: {cos_pct:.1f}%;"></div>
            <div class="gauge-thresh" style="left: {tau_pct:.1f}%;"></div>
          </div>
          <div class="card-foot">
            <span>{note_esc}</span>
            <span>{latency_txt}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _open_image(uploaded_file, sample_bytes: Optional[bytes]) -> Tuple[Optional[Image.Image], Optional[bytes]]:
    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB"), raw
    if sample_bytes is not None:
        with Image.open(io.BytesIO(sample_bytes)) as im:
            return im.convert("RGB"), sample_bytes
    return None, None


def _preferred_catalog_model(statuses: Sequence[ModelStatus]) -> Optional[str]:
    ready_keys = [s.key for s in statuses if s.ready]
    if not ready_keys:
        return None
    for pref in ("late_fusion", "early_concat", "clip_finetune", "e5_large", "nfnet_f0", "clip_frozen"):
        if pref in ready_keys:
            return pref
    return ready_keys[0]


def _render_catalog_match_card(
    rank: int,
    match: CatalogMatch,
    tau: float,
    store: SQLiteCatalogStore,
) -> None:
    p = match.product
    img_bytes = store.load_product_image_bytes(p, IMAGES_ZIP_PATH)
    status_cls = "same" if match.is_match else "diff"
    verdict_cls = "verdict-same" if match.is_match else "verdict-diff"
    verdict_txt = "MATCH (≥ τ*)" if match.is_match else "NO MATCH (< τ*)"
    fill_cls = "gauge-fill-same" if match.is_match else "gauge-fill-diff"
    cos_pct = max(0.0, min(100.0, match.cosine * 100.0))
    tau_pct = max(0.0, min(98.5, tau * 100.0))
    margin_sign = "+" if match.margin >= 0.0 else ""

    col_img, col_info = st.columns([1.0, 3.6], gap="small")
    with col_img:
        if img_bytes is not None:
            st.image(img_bytes, width=96)
        else:
            st.caption("No image")
    with col_info:
        st.markdown(
            f"""
            <div class="match-row-card {status_cls}">
              <div class="card-top">
                <span class="model-code">#{rank} &middot; Group: {html.escape(p.label_group)}</span>
                <span class="mod-pill">ID: {html.escape(p.posting_id)}</span>
              </div>
              <div class="model-title" style="margin-bottom:0.35rem;">{html.escape(p.title)}</div>
              <div class="stats-row" style="margin-bottom:0.25rem;">
                <span><span class="verdict-pill {verdict_cls}" style="margin-bottom:0;">{verdict_txt}</span></span>
                <span>Cosine: <strong>{match.cosine:.4f}</strong> &middot; τ*: <strong>{tau:.2f}</strong> ({margin_sign}{match.margin:.3f})</span>
              </div>
              <div class="gauge-wrap" title="Cosine similarity vs threshold τ*">
                <div class="{fill_cls}" style="width: {cos_pct:.1f}%;"></div>
                <div class="gauge-thresh" style="left: {tau_pct:.1f}%;"></div>
              </div>
              <div class="card-foot">
                <span>ID: {html.escape(p.posting_id)}</span>
                <span>{html.escape(p.created_at)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _run_catalog_indexing(
    engine: PairwiseInferenceEngine,
    store: SQLiteCatalogStore,
    model_key: str,
) -> int:
    progress_bar = st.progress(0.0, text=f"Extracting vectors for model {model_key}...")

    def _on_progress(done: int, total: int, msg: str) -> None:
        frac = min(1.0, float(done) / float(max(1, total)))
        progress_bar.progress(frac, text=msg)

    count = index_missing_products(
        engine=engine,
        store=store,
        model_key=model_key,
        images_zip=IMAGES_ZIP_PATH,
        batch_size=32,
        progress_cb=_on_progress,
    )
    progress_bar.empty()
    return count


def _explain_modality_hint(model_key: str) -> str:
    modality = str(MODEL_META_BY_KEY[model_key]["modality"])
    if modality == "Text":
        return "Text Occlusion"
    if modality == "Image":
        return "Grad-CAM"
    return "Grad-CAM + Text Occlusion"


def _render_gradcam_legend(method_label: str, cosine: Optional[float], latency_ms: float) -> None:
    cos_html = f"Cosine: <strong>{cosine:.4f}</strong> &middot; " if cosine is not None else ""
    st.markdown(
        f"""
        <div class="gradcam-legend">
          <span><strong>{html.escape(method_label)}</strong> &middot; {cos_html}{latency_ms:.0f} ms</span>
          <span style="margin-left:auto;">Low</span>
          <div class="gradcam-bar"></div>
          <span>High (primary focus)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pair_gradcam_panel(
    gc_res: PairGradCAMResult,
    label_a: str = "Product A",
    label_b: str = "Product B",
) -> None:
    _render_gradcam_legend(gc_res.method_label, gc_res.cosine, gc_res.latency_ms)
    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown(f"**{label_a}**")
        ca1, ca2 = st.columns(2, gap="small")
        ca1.image(gc_res.image_a_cropped, caption="Normalized (224×224)", use_container_width=True)
        ca2.image(gc_res.gradcam_a, caption=f"Grad-CAM (vs. {label_b})", use_container_width=True)
    with col_right:
        st.markdown(f"**{label_b}**")
        cb1, cb2 = st.columns(2, gap="small")
        cb1.image(gc_res.image_b_cropped, caption="Normalized (224×224)", use_container_width=True)
        cb2.image(gc_res.gradcam_b, caption=f"Grad-CAM (vs. {label_a})", use_container_width=True)

    st.caption(
        "Red/orange regions highlight image areas contributing most to the Cosine similarity between the two products."
    )


def _render_token_chips_html(tokens: Sequence[TokenImportance]) -> str:
    if not tokens:
        return "<div class='occ-box'><span style='color:#64748b;'>No title words available.</span></div>"
    chips: List[str] = []
    for tok in tokens:
        delta = float(tok.delta)
        imp = float(tok.importance)
        tok_esc = html.escape(tok.token)
        if delta >= MIN_OCCLUSION_DELTA:
            strength = max(0.15, min(1.0, abs(imp)))
            bg = f"rgba(22, 163, 74, {0.10 + 0.50 * strength:.2f})"
            border = "1px solid rgba(22, 163, 74, 0.45)"
            color = "#14532d"
        elif delta <= -MIN_OCCLUSION_DELTA:
            strength = max(0.15, min(1.0, abs(imp)))
            bg = f"rgba(220, 38, 38, {0.10 + 0.50 * strength:.2f})"
            border = "1px solid rgba(220, 38, 38, 0.40)"
            color = "#7f1d1d"
        else:
            bg = "#f1f5f9"
            border = "1px solid #e2e8f0"
            color = "#334155"
        sign = "+" if delta >= 0.0 else ""
        tip = f"Delta Cosine when removed: {sign}{delta:.4f}"
        chips.append(
            f"<span class='tok-chip' style='background:{bg};border:{border};color:{color};' title='{html.escape(tip)}'>{tok_esc}</span>"
        )
    return f"<div class='occ-box'>{''.join(chips)}</div>"


def _top_tokens_summary(
    tokens: Sequence[TokenImportance],
    top_n: int = 3,
    min_delta: float = MIN_OCCLUSION_DELTA,
) -> str:
    ranked = sorted(
        [t for t in tokens if float(t.delta) >= min_delta],
        key=lambda x: x.delta,
        reverse=True,
    )[:top_n]
    if not ranked:
        return f"No single word with supporting contribution ≥ +{min_delta:.2f}."
    parts = [f"{t.token} (+{t.delta:.4f})" for t in ranked]
    return "Top supporting words: " + ", ".join(parts)


def _render_pair_text_occlusion_panel(
    occ_res: PairTextOcclusionResult,
    label_a: str = "Product A",
    label_b: str = "Product B",
) -> None:
    st.markdown(
        f"""
        <div class="occ-legend">
          <span><strong>{html.escape(occ_res.method_label)}</strong> &middot; Base Cosine: <strong>{occ_res.base_cosine:.4f}</strong> &middot; {occ_res.latency_ms:.0f} ms</span>
          <span style="margin-left:auto;"><span class="occ-swatch" style="background:rgba(22,163,74,0.45);"></span>Supports match (≥ +{MIN_OCCLUSION_DELTA:.2f})</span>
          <span><span class="occ-swatch" style="background:#f1f5f9;border:1px solid #cbd5e1;"></span>Minimal impact</span>
          <span><span class="occ-swatch" style="background:rgba(220,38,38,0.40);"></span>Reduces similarity (≤ -{MIN_OCCLUSION_DELTA:.2f})</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"**{label_a} Title**")
    st.markdown(_render_token_chips_html(occ_res.tokens_a), unsafe_allow_html=True)
    st.caption(_top_tokens_summary(occ_res.tokens_a))

    st.markdown(f"**{label_b} Title**")
    st.markdown(_render_token_chips_html(occ_res.tokens_b), unsafe_allow_html=True)
    st.caption(_top_tokens_summary(occ_res.tokens_b))


def _render_pair_explanation_panel(
    exp_res: PairExplanationResult,
    label_a: str = "Item A",
    label_b: str = "Item B",
) -> None:
    if exp_res.gradcam is not None:
        _render_pair_gradcam_panel(exp_res.gradcam, label_a=label_a, label_b=label_b)
    if exp_res.gradcam is not None and exp_res.text_occlusion is not None:
        st.divider()
    if exp_res.text_occlusion is not None:
        _render_pair_text_occlusion_panel(exp_res.text_occlusion, label_a=label_a, label_b=label_b)


def _render_catalog_tab(
    results_root_str: str,
    pretrained_dir_str: str,
    catalog_dir_str: str,
    statuses: List[ModelStatus],
    threshold_overrides: Dict[str, float],
    demo_samples: List[DemoSample],
) -> None:
    store = SQLiteCatalogStore(Path(catalog_dir_str))
    ready_statuses = [s for s in statuses if s.ready]

    if not ready_statuses:
        st.error(
            "No ready models found. Please check the Checkpoints Folder in the sidebar."
        )
        return

    ready_keys = [s.key for s in ready_statuses]
    default_key = _preferred_catalog_model(statuses) or ready_keys[0]
    default_idx = ready_keys.index(default_key)

    ctrl_col1, ctrl_col2 = st.columns([1.8, 1.2], gap="medium")
    with ctrl_col1:
        catalog_model_key = st.selectbox(
            "Evaluation Model",
            options=ready_keys,
            index=default_idx,
            format_func=lambda k: f"{MODEL_META_BY_KEY[k]['code']} — {MODEL_META_BY_KEY[k]['name']} [{MODEL_META_BY_KEY[k]['modality']}]",
            key="catalog_model_select",
        )
    with ctrl_col2:
        cat_tau = float(threshold_overrides[catalog_model_key])
        st.markdown(
            f"""
            <div class="kpi-card" style="padding:0.55rem 0.9rem;margin-top:0.15rem;">
              <div class="kpi-label">Current Decision Threshold (τ*)</div>
              <div class="kpi-value" style="font-size:1.15rem;">{cat_tau:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    stats = store.get_stats(model_key=catalog_model_key)

    k1, k2, k3 = st.columns(3, gap="medium")
    k1.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Total Products in SQLite</div><div class='kpi-value'>{stats.total_products:,}</div></div>",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Total Groups (label_group)</div><div class='kpi-value'>{stats.total_groups:,}</div></div>",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Indexed Vectors ({MODEL_META_BY_KEY[catalog_model_key]['code']})</div><div class='kpi-value'>{stats.indexed_for_model:,} / {stats.total_products:,}</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Catalog DB initialization / management panel
    need_setup = (
        (stats.total_products == 0)
        or (stats.indexed_for_model < stats.total_products)
        or bool(st.session_state.get("cat_confirm_clear", False))
    )
    with st.expander(
        f"SQLite Database Management (`{stats.db_path.name}` — Source: `{stats.seed_dataset}`)",
        expanded=need_setup,
    ):
        ds_keys = list(DATASET_CHOICES.keys())
        ds_col, btn_seed_col, btn_idx_col, btn_clear_col = st.columns([2.2, 1.05, 1.05, 0.95], gap="small")
        with ds_col:
            chosen_dataset = st.selectbox(
                "Initial Seed Test Dataset",
                options=ds_keys,
                index=0,
                format_func=lambda k: DATASET_CHOICES[k]["label"],
                key="catalog_seed_dataset",
            )
        with btn_seed_col:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            do_seed = st.button(
                "Reinitialize Catalog",
                use_container_width=True,
                help="Clear the existing catalog, reload from the selected test split, and index vectors.",
            )
        with btn_idx_col:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            missing_n = max(0, stats.total_products - stats.indexed_for_model)
            do_index = st.button(
                f"Index Vectors ({missing_n})",
                disabled=(stats.total_products == 0 or missing_n == 0),
                use_container_width=True,
                help="Extract and store embeddings in SQLite for products not yet indexed under the selected model.",
            )
        with btn_clear_col:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            if st.button(
                "Clear Database",
                disabled=(stats.total_products == 0),
                use_container_width=True,
                help="Remove all products, stored embeddings, and uploaded images from the SQLite database.",
                key="cat_clear_db_btn",
            ):
                st.session_state["cat_confirm_clear"] = True
                st.rerun()

        if st.session_state.get("cat_confirm_clear", False):
            st.warning(
                f"This will permanently remove all **{stats.total_products:,} products**, their stored vectors, "
                "and uploaded image files from SQLite."
            )
            cf1, cf2, _ = st.columns([1.1, 0.8, 2.5], gap="small")
            if cf1.button("Confirm Clear Database", type="primary", use_container_width=True, key="cat_confirm_clear_yes"):
                store.clear_all()
                st.session_state["cat_confirm_clear"] = False
                st.session_state["cat_last_search"] = None
                st.session_state["cat_saved_posting"] = None
                st.session_state["cat_delete_nonce"] += 1
                st.success("Cleared all records from the SQLite database.")
                st.rerun()
            if cf2.button("Cancel", use_container_width=True, key="cat_confirm_clear_no"):
                st.session_state["cat_confirm_clear"] = False
                st.rerun()

        if do_seed:
            try:
                with st.spinner(f"Loading data from `{chosen_dataset}` into SQLite..."):
                    n_seeded = store.seed_from_splits(
                        splits_dir=SPLITS_DIR_PATH,
                        images_zip=IMAGES_ZIP_PATH,
                        dataset_choice=chosen_dataset,
                    )
                with st.spinner(f"Loading model {catalog_model_key} and indexing {n_seeded:,} products..."):
                    engine = _get_loaded_engine(
                        results_root_str=results_root_str,
                        pretrained_dir_str=pretrained_dir_str,
                        selected_keys=(catalog_model_key,),
                    )
                    _run_catalog_indexing(engine, store, catalog_model_key)
                st.session_state["cat_confirm_clear"] = False
                st.session_state["cat_last_search"] = None
                st.session_state["cat_saved_posting"] = None
                st.session_state["cat_delete_nonce"] += 1
                st.success(f"Initialized SQLite catalog with {n_seeded:,} products from `{chosen_dataset}` and completed indexing.")
                st.rerun()
            except Exception as exc:
                st.error(f"Error initializing SQLite catalog: {exc}")

        if do_index:
            try:
                with st.spinner(f"Loading model {catalog_model_key}..."):
                    engine = _get_loaded_engine(
                        results_root_str=results_root_str,
                        pretrained_dir_str=pretrained_dir_str,
                        selected_keys=(catalog_model_key,),
                    )
                n_idx = _run_catalog_indexing(engine, store, catalog_model_key)
                st.success(f"Indexed {n_idx:,} additional vectors into SQLite for {MODEL_META_BY_KEY[catalog_model_key]['code']}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Error during indexing: {exc}")

    st.divider()

    # Main 2-column catalog matching UI
    left_col, right_col = st.columns([1.05, 1.45], gap="large")

    with left_col:
        st.subheader("1. Upload New Product")
        if demo_samples:
            sample_btn_col1, sample_btn_col2, clear_btn_col = st.columns([1.15, 1.15, 0.85], gap="small")
            vi_same = next((s for s in demo_samples if s.language == "VI" and s.expected_same), demo_samples[0])
            en_same = next((s for s in demo_samples if s.language == "EN" and s.expected_same), demo_samples[0])
            if sample_btn_col1.button("VI Sample (in catalog)", use_container_width=True, key="cat_demo_vi"):
                st.session_state["cat_uploader_nonce"] += 1
                st.session_state["cat_title"] = vi_same.title_a
                st.session_state["cat_sample_img"] = vi_same.image_a_bytes
                st.session_state["cat_last_search"] = None
                st.session_state["cat_saved_posting"] = None
                st.rerun()
            if sample_btn_col2.button("EN Sample (from test_en)", use_container_width=True, key="cat_demo_en"):
                st.session_state["cat_uploader_nonce"] += 1
                st.session_state["cat_title"] = en_same.title_a
                st.session_state["cat_sample_img"] = en_same.image_a_bytes
                st.session_state["cat_last_search"] = None
                st.session_state["cat_saved_posting"] = None
                st.rerun()
            if clear_btn_col.button("Clear Form", use_container_width=True, key="cat_clear_btn"):
                _clear_catalog_inputs()
                st.rerun()

        cat_nonce = st.session_state["cat_uploader_nonce"]
        cat_upload = st.file_uploader(
            "Product Image to Check",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"cat_upload_{cat_nonce}",
        )
        cat_img, cat_img_bytes = _open_image(cat_upload, st.session_state.get("cat_sample_img"))
        if cat_img is not None:
            st.image(cat_img, caption="Uploaded Product Image", width=280)

        cat_title = st.text_input(
            "Product Title",
            key="cat_title",
            placeholder="e.g., Vinamilk 100% Fresh Milk Sweetened 4-pack 180ml...",
        )
        top_k = st.slider("Number of Closest Matches to Display (Top-K)", min_value=3, max_value=12, value=5, step=1)
        active_meta = MODEL_META_BY_KEY[catalog_model_key]
        st.caption(f"Evaluating with: **{active_meta['code']} — {active_meta['name']}** (Threshold τ* = {cat_tau:.2f})")
        search_clicked = st.button("Check Duplicates & Assign Group", type="primary", use_container_width=True)

        if search_clicked:
            if cat_img is None:
                st.warning("Please upload a **product image** (or select a sample above).")
            elif not cat_title.strip():
                st.warning("Please enter a **product title**.")
            else:
                try:
                    with st.spinner(f"Loading model {active_meta['code']}..."):
                        engine = _get_loaded_engine(
                            results_root_str=results_root_str,
                            pretrained_dir_str=pretrained_dir_str,
                            selected_keys=(catalog_model_key,),
                        )
                    # Auto-index missing rows if catalog has products without embeddings for this model
                    cur_stats = store.get_stats(model_key=catalog_model_key)
                    if cur_stats.total_products > 0 and cur_stats.indexed_for_model < cur_stats.total_products:
                        _run_catalog_indexing(engine, store, catalog_model_key)

                    with st.spinner("Encoding product and searching SQLite catalog..."):
                        vecs_by_model, enc_ms = engine.encode_single(
                            image=cat_img,
                            title=cat_title.strip(),
                            model_key=catalog_model_key,
                        )
                        search_res = store.search(
                            query_vector=vecs_by_model[catalog_model_key],
                            model_key=catalog_model_key,
                            tau=cat_tau,
                            top_k=top_k,
                        )
                    st.session_state["cat_last_search"] = {
                        "result": search_res,
                        "vecs_by_model": vecs_by_model,
                        "encode_ms": enc_ms,
                        "title": cat_title.strip(),
                        "image_bytes": cat_img_bytes,
                    }
                    st.session_state["cat_saved_posting"] = None
                except Exception as exc:
                    st.error(f"Error during search: {exc}")

    with right_col:
        st.subheader("2. Grouping Result & Save to Catalog")
        last_search = st.session_state.get("cat_last_search")
        if last_search is None:
            st.info(
                "Upload an image and enter a title on the left, then click **Check Duplicates & Assign Group**. "
                "The system compares the new product against all indexed items in SQLite: if similarity is **≥ τ\\***, it assigns an existing group; otherwise, it suggests **creating a new product group**."
            )
        else:
            res: CatalogSearchResult = last_search["result"]
            enc_ms: float = float(last_search["encode_ms"])
            m_meta = MODEL_META_BY_KEY[res.model_key]
            best_str = f"{res.best_cosine:.4f}" if res.best_cosine is not None else "N/A (empty catalog)"

            if res.matched:
                st.markdown(
                    f"""
                    <div class="summary-banner same">
                      <div style="font-size:0.8rem;color:#166534;font-weight:700;">MATCHING RESULT ({m_meta['code']}: {html.escape(m_meta['name'])})</div>
                      <div style="font-size:1.25rem;font-weight:800;color:#0f172a;margin:0.2rem 0;">
                        DUPLICATE DETECTED — Assign to group <code>{html.escape(res.assigned_group)}</code>
                      </div>
                      <div style="font-size:0.88rem;color:#334155;">
                        Highest similarity: <strong>{best_str}</strong> &ge; Threshold τ* = <strong>{res.tau:.2f}</strong>
                        &middot; Searched <strong>{res.total_indexed:,}</strong> indexed items in SQLite
                        (Encode: {enc_ms:.1f} ms &middot; Query: {res.search_ms:.2f} ms).
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="summary-banner new-group">
                      <div style="font-size:0.8rem;color:#1d4ed8;font-weight:700;">GROUPING RESULT ({m_meta['code']}: {html.escape(m_meta['name'])})</div>
                      <div style="font-size:1.25rem;font-weight:800;color:#0f172a;margin:0.2rem 0;">
                        NEW PRODUCT — Suggested new group <code>{html.escape(res.assigned_group)}</code>
                      </div>
                      <div style="font-size:0.88rem;color:#334155;">
                        Highest similarity: <strong>{best_str}</strong> &lt; Threshold τ* = <strong>{res.tau:.2f}</strong>
                        &middot; Searched <strong>{res.total_indexed:,}</strong> indexed items in SQLite
                        (Encode: {enc_ms:.1f} ms &middot; Query: {res.search_ms:.2f} ms).
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            saved_posting = st.session_state.get("cat_saved_posting")
            if saved_posting is not None:
                st.success(
                    f"Saved new product (`{saved_posting}`) to SQLite under group **`{res.assigned_group}`**. "
                    "You can upload another image of this product to verify that it matches the same group."
                )
            else:
                action_label = (
                    f"Confirm & Save to Existing Group ({res.assigned_group})"
                    if res.matched
                    else f"Confirm & Create New Group ({res.assigned_group})"
                )
                if st.button(action_label, type="primary", use_container_width=True, key="cat_save_btn"):
                    raw_bytes = last_search["image_bytes"]
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        pil_img = im.convert("RGB")
                    saved_prod = store.add_uploaded_product(
                        title=last_search["title"],
                        image=pil_img,
                        label_group=res.assigned_group,
                        embeddings_by_model=last_search["vecs_by_model"],
                    )
                    st.session_state["cat_saved_posting"] = saved_prod.posting_id
                    st.rerun()

            if res.matched and res.group_members:
                with st.expander(
                    f"Existing Products in Group `{res.assigned_group}` ({len(res.group_members)} items)",
                    expanded=True,
                ):
                    for gm in res.group_members[:6]:
                        g_col1, g_col2 = st.columns([0.8, 4.2], gap="small")
                        gm_bytes = store.load_product_image_bytes(gm, IMAGES_ZIP_PATH)
                        with g_col1:
                            if gm_bytes:
                                st.image(gm_bytes, width=64)
                        with g_col2:
                            st.markdown(f"**{html.escape(gm.title)}**  \n<small style='color:#64748b'>ID: `{gm.posting_id}` · {html.escape(gm.created_at)}</small>", unsafe_allow_html=True)

            if res.top_matches:
                st.markdown(f"#### Top-{len(res.top_matches)} Closest Catalog Candidates")
                for rank, m in enumerate(res.top_matches, start=1):
                    _render_catalog_match_card(rank=rank, match=m, tau=res.tau, store=store)
            else:
                st.warning("The SQLite catalog is currently empty. Initialize it from a test dataset in SQLite Database Management above, or save this first product to the catalog.")

    # SQLite Catalog Browser
    with st.expander("Browse SQLite Product Catalog", expanded=False):
        search_kw = st.text_input(
            "Search by title, group ID (`label_group`), or `posting_id`",
            value="",
            key="cat_browse_kw",
            placeholder="Enter keyword or NEW_GRP_0001...",
        )

        prods = store.list_products(limit=200, search_text=search_kw or None)
        if prods:
            table_data = [
                {
                    "ID": p.id,
                    "Posting ID": p.posting_id,
                    "Group (label_group)": p.label_group,
                    "Product Title": p.title,
                    "Created At": p.created_at,
                }
                for p in prods
            ]
            st.dataframe(table_data, use_container_width=True, hide_index=True)

            prod_labels = {
                p.id: f"ID {p.id} | {p.label_group} | {p.title[:65]}{'...' if len(p.title) > 65 else ''}"
                for p in prods
            }
            del_col1, del_col2 = st.columns([3.2, 1.0], gap="small")
            with del_col1:
                del_nonce = st.session_state["cat_delete_nonce"]
                selected_del_ids = st.multiselect(
                    "Select product(s) to delete",
                    options=[p.id for p in prods],
                    format_func=lambda pid: prod_labels[pid],
                    key=f"cat_delete_ids_{del_nonce}",
                    placeholder="Choose one or more items from the list above...",
                )
            with del_col2:
                st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
                if st.button(
                    "Delete Selected",
                    disabled=(len(selected_del_ids) == 0),
                    use_container_width=True,
                    key="cat_delete_selected_btn",
                ):
                    n_deleted = store.delete_products(selected_del_ids)
                    st.session_state["cat_delete_nonce"] += 1
                    st.session_state["cat_last_search"] = None
                    st.session_state["cat_saved_posting"] = None
                    st.success(f"Deleted {n_deleted} product(s) from the SQLite database.")
                    st.rerun()
        else:
            st.caption("No products match the current filter.")


def _render_pairwise_tab(
    results_root_str: str,
    pretrained_dir_str: str,
    selected_keys: List[str],
    threshold_overrides: Dict[str, float],
    demo_samples: List[DemoSample],
) -> None:
    if demo_samples:
        st.caption("Quick Demo Samples (from `test_en` / `test_vi`):")
        cols = st.columns(len(demo_samples) + 1)
        for idx, sample in enumerate(demo_samples):
            if cols[idx].button(sample.label, help=sample.description, use_container_width=True):
                _apply_demo_sample(sample)
                st.rerun()
        if cols[-1].button("Clear Inputs", use_container_width=True):
            _clear_inputs()
            st.rerun()
    else:
        if st.button("Clear Inputs"):
            _clear_inputs()
            st.rerun()

    if st.session_state.get("sample_label") is not None:
        exp_txt = "Same Product" if st.session_state["sample_expected_same"] else "Different Products"
        st.caption(f"Loaded sample: **{st.session_state['sample_label']}** (Ground truth: **{exp_txt}**)")

    nonce = st.session_state["uploader_nonce"]
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.subheader("Item A")
        up_a = st.file_uploader(
            "Upload Image A",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_a_{nonce}",
        )
        img_a, _ = _open_image(up_a, st.session_state.get("sample_img_a"))
        if img_a is not None:
            st.image(img_a, caption="Item A Preview", width=280)
        title_a = st.text_input("Product Title A", key="title_a", placeholder="Enter title for Item A...")

    with col_b:
        st.subheader("Item B")
        up_b = st.file_uploader(
            "Upload Image B",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_b_{nonce}",
        )
        img_b, _ = _open_image(up_b, st.session_state.get("sample_img_b"))
        if img_b is not None:
            st.image(img_b, caption="Item B Preview", width=280)
        title_b = st.text_input("Product Title B", key="title_b", placeholder="Enter title for Item B...")

    explain_options = list(selected_keys)
    preferred_order = ("late_fusion", "early_concat", "clip_finetune", "e5_large", "nfnet_f0", "clip_frozen")
    default_exp_idx = 0
    for pref in preferred_order:
        if pref in explain_options:
            default_exp_idx = explain_options.index(pref)
            break

    exp_col1, exp_col2 = st.columns([1.15, 1.85], gap="medium")
    with exp_col1:
        st.markdown("<div style='height:1.85rem;'></div>", unsafe_allow_html=True)
        pair_enable_explain = st.checkbox(
            "Enable Model Explanation (Grad-CAM / Text Occlusion)",
            value=True,
            key="pair_enable_explain",
            disabled=(len(explain_options) == 0),
            help="Automatically displays Text Occlusion for text-only models, Grad-CAM for image-only models, and both for multimodal models.",
        )
    with exp_col2:
        if explain_options:
            explain_model_key: Optional[str] = st.selectbox(
                "Model to Explain",
                options=explain_options,
                index=default_exp_idx,
                disabled=not pair_enable_explain,
                format_func=lambda k: f"{MODEL_META_BY_KEY[k]['code']} — {MODEL_META_BY_KEY[k]['name']} [{_explain_modality_hint(k)}]",
                key="pair_explain_model",
            )
        else:
            explain_model_key = None
            st.selectbox(
                "Model to Explain",
                options=["No models selected"],
                disabled=True,
                key="pair_explain_model_empty",
            )

    _, btn_col, _ = st.columns([1.2, 1.0, 1.2])
    compare_clicked = btn_col.button("Compare Products", type="primary", use_container_width=True)

    if compare_clicked:
        if img_a is None or img_b is None:
            st.warning("Please upload (or load a demo sample for) **both Item A and Item B images** before comparing.")
        elif not title_a.strip() or not title_b.strip():
            st.warning("Please enter **both product titles** (Item A and Item B) so text and multimodal models can run.")
        elif not selected_keys:
            st.warning("No ready models selected. Point the Checkpoints Folder to your trained `best.pt` directory or enable M5 (OpenCLIP Frozen).")
        else:
            with st.spinner("Loading selected models and computing Base embeddings..."):
                engine = _get_loaded_engine(
                    results_root_str=results_root_str,
                    pretrained_dir_str=pretrained_dir_str,
                    selected_keys=selected_keys,
                )
                preds = engine.compare_pair(
                    image_a=img_a,
                    title_a=title_a,
                    image_b=img_b,
                    title_b=title_b,
                    thresholds_override=threshold_overrides,
                    selected_keys=selected_keys,
                )
            pair_exp: Optional[PairExplanationResult] = None
            if pair_enable_explain and explain_model_key and engine.is_model_ready(explain_model_key):
                exp_meta = MODEL_META_BY_KEY[explain_model_key]
                exp_hint = _explain_modality_hint(explain_model_key)
                with st.spinner(f"Generating {exp_hint} for {exp_meta['code']} ({exp_meta['name']})..."):
                    pair_exp = engine.explain_pair(
                        model_key=explain_model_key,
                        image_a=img_a,
                        title_a=title_a,
                        image_b=img_b,
                        title_b=title_b,
                    )
            st.session_state["last_results"] = preds
            st.session_state["last_explanation"] = pair_exp
            st.session_state["last_meta"] = {
                "title_a": title_a.strip(),
                "title_b": title_b.strip(),
                "expected_same": st.session_state.get("sample_expected_same") if (up_a is None and up_b is None) else None,
            }

    preds: Optional[List[ModelPrediction]] = st.session_state.get("last_results")
    if preds:
        avail = [p for p in preds if p.available and p.is_same is not None]
        same_votes = sum(1 for p in avail if p.is_same)
        flagship = next((p for p in avail if p.key in ("late_fusion", "early_concat", "clip_finetune")), None)
        if flagship is None and avail:
            flagship = avail[0]

        if flagship is not None:
            banner_cls = "same" if flagship.is_same else "diff"
            verdict_str = "SAME PRODUCT" if flagship.is_same else "DIFFERENT PRODUCTS"
            insight_str = html.escape(_build_modality_insight(preds))
            meta_info = st.session_state.get("last_meta") or {}
            gt_html = ""
            if meta_info.get("expected_same") is not None:
                gt_txt = "Same Product" if meta_info["expected_same"] else "Different Products"
                gt_html = f"<div style='margin-top:0.25rem;font-size:0.86rem;color:#334155;'>Ground truth label: <strong>{gt_txt}</strong></div>"

            st.markdown(
                f"""
                <div class="summary-banner {banner_cls}">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                      <div style="font-size:0.8rem;color:#475569;font-weight:600;">FLAGSHIP VERDICT ({flagship.code}: {html.escape(flagship.name)})</div>
                      <div style="font-size:1.35rem;font-weight:800;color:#0f172a;">{verdict_str}</div>
                    </div>
                    <div style="text-align:right;">
                      <div style="font-size:0.8rem;color:#475569;font-weight:600;">MODEL CONSENSUS</div>
                      <div style="font-size:1.1rem;font-weight:700;color:#0f172a;">{same_votes} / {len(avail)} models predict: Same Product</div>
                    </div>
                  </div>
                  {gt_html}
                  <div style="margin-top:0.5rem;font-size:0.88rem;color:#334155;"><strong>Insight:</strong> {insight_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        row1 = st.columns(3, gap="medium")
        row2 = st.columns(3, gap="medium")
        for idx, pred in enumerate(preds):
            target_col = row1[idx] if idx < 3 else row2[idx - 3]
            with target_col:
                _render_model_card(pred)

        pair_exp: Optional[PairExplanationResult] = st.session_state.get("last_explanation")
        if pair_exp is not None:
            exp_meta = MODEL_META_BY_KEY[pair_exp.model_key]
            exp_hint = _explain_modality_hint(pair_exp.model_key)
            with st.expander(
                f"Model Explanation — {exp_meta['code']}: {exp_meta['name']} ({exp_hint})",
                expanded=True,
            ):
                _render_pair_explanation_panel(pair_exp, label_a="Item A", label_b="Item B")

        with st.expander("Detailed Comparison Table", expanded=False):
            table_rows = []
            for p in preds:
                table_rows.append(
                    {
                        "Code": p.code,
                        "Model": p.name,
                        "Modality": p.modality,
                        "Verdict": ("Same Product" if p.is_same else "Different Product") if p.available else "Unavailable",
                        "Cosine": f"{p.cosine:.4f}" if p.cosine is not None else "—",
                        "Threshold (τ*)": f"{p.threshold:.2f}",
                        "Margin": f"{p.margin:+.4f}" if p.margin is not None else "—",
                        "Latency (ms)": f"{p.latency_ms:.1f}" if p.latency_ms is not None else "—",
                        "Notes": p.note,
                    }
                )
            st.dataframe(table_rows, use_container_width=True, hide_index=True)


def main() -> None:
    _inject_styles()
    locked_params = load_locked_eval_params(REPO_ROOT)
    _init_session_state(locked_params)

    st.markdown(
        """
        <div class="main-header">
          <h1>Multimodal Product Matching — Catalog & 6-Model Comparator</h1>
          <p>
            Match new products against a local SQLite catalog or compare two listings side-by-side across all 6 thesis models.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuration")
        default_results = str(default_checkpoints_dir(REPO_ROOT))
        default_pretrained = os.environ.get("SHOPEE_PRETRAINED", str(REPO_ROOT / "pretrained"))

        results_root_str = st.text_input("Checkpoints Folder", value=default_results)
        pretrained_dir_str = st.text_input("Pretrained Cache Folder", value=default_pretrained)
        catalog_dir_str = st.text_input("SQLite Catalog Folder", value=str(DEFAULT_CATALOG_DIR))

        probe_engine = PairwiseInferenceEngine(
            results_root=Path(results_root_str),
            pretrained_dir=Path(pretrained_dir_str),
            repo_root=REPO_ROOT,
            device="cpu",
        )
        statuses = probe_engine.get_model_statuses()

        st.subheader("Model Readiness")
        for st_item in statuses:
            dot_cls = "ready" if st_item.ready else "pending"
            dot_html = f"<span class='status-dot {dot_cls}'></span>"
            st.markdown(
                f"{dot_html}<strong>{st_item.code}</strong> — {html.escape(st_item.name)}<br><small style='color:#64748b'>{html.escape(st_item.detail)}</small>",
                unsafe_allow_html=True,
            )

        st.subheader("Models to Run (Pairwise Tab)")
        selected_keys: List[str] = []
        for st_item in statuses:
            default_chk = st_item.ready
            if st.checkbox(
                f"{st_item.code}: {st_item.name}",
                value=default_chk,
                disabled=not st_item.ready,
                key=f"sel_{st_item.key}",
            ):
                selected_keys.append(st_item.key)

        with st.expander("Advanced: Decision Thresholds (τ*)", expanded=False):
            if st.button("Reset to Default Thresholds", use_container_width=True):
                for key in MODEL_ORDER:
                    st.session_state[f"thresh_{key}"] = float(locked_params[key]["tau"])
                st.rerun()

            threshold_overrides: Dict[str, float] = {}
            for meta in MODEL_META:
                key = meta["key"]
                threshold_overrides[key] = st.slider(
                    f"{meta['code']} ({meta['name']})",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    key=f"thresh_{key}",
                )

    demo_samples = _cached_demo_samples()

    tab_catalog, tab_pair = st.tabs(
        [
            "Product Catalog & Matching (SQLite)",
            "Pairwise 1-to-1 Comparison (6 Models)",
        ]
    )

    with tab_catalog:
        _render_catalog_tab(
            results_root_str=results_root_str,
            pretrained_dir_str=pretrained_dir_str,
            catalog_dir_str=catalog_dir_str,
            statuses=statuses,
            threshold_overrides=threshold_overrides,
            demo_samples=demo_samples,
        )

    with tab_pair:
        _render_pairwise_tab(
            results_root_str=results_root_str,
            pretrained_dir_str=pretrained_dir_str,
            selected_keys=selected_keys,
            threshold_overrides=threshold_overrides,
            demo_samples=demo_samples,
        )


if __name__ == "__main__":
    main()
