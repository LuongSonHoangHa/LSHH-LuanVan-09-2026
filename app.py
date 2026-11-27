"""Local Streamlit web application for 6-model product matching comparison."""

from __future__ import annotations

import html
import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image

from shopee_match.config import MODEL_ORDER
from shopee_match.engine.inference import (
    MODEL_META,
    MODEL_META_BY_KEY,
    DemoSample,
    ModelPrediction,
    PairwiseInferenceEngine,
    default_checkpoints_dir,
    load_demo_samples,
    load_locked_eval_params,
)

REPO_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Product Matching — 6-Model Comparator",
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
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_cached_engine(
    results_root_str: str,
    pretrained_dir_str: str,
    selected_keys: Tuple[str, ...],
) -> PairwiseInferenceEngine:
    engine = PairwiseInferenceEngine(
        results_root=Path(results_root_str),
        pretrained_dir=Path(pretrained_dir_str),
        repo_root=REPO_ROOT,
        device="auto",
    )
    engine.load_models(selected_keys=selected_keys)
    return engine


@st.cache_data(show_spinner=False)
def _cached_demo_samples() -> List[DemoSample]:
    return load_demo_samples(REPO_ROOT)


def _init_session_state(locked_params: Dict[str, Dict[str, float]]) -> None:
    defaults = {
        "uploader_nonce": 0,
        "title_a": "",
        "title_b": "",
        "sample_img_a": None,
        "sample_img_b": None,
        "sample_expected_same": None,
        "sample_label": None,
        "last_results": None,
        "last_meta": None,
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


def main() -> None:
    _inject_styles()
    locked_params = load_locked_eval_params(REPO_ROOT)
    _init_session_state(locked_params)

    st.markdown(
        """
        <div class="main-header">
          <h1>Multimodal Product Matching — 6-Model Comparator</h1>
          <p>
            Upload two product listings (image + title) to check whether they refer to the same product across all six thesis models.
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

        probe_engine = PairwiseInferenceEngine(
            results_root=Path(results_root_str),
            pretrained_dir=Path(pretrained_dir_str),
            repo_root=REPO_ROOT,
            device="cpu",
        )
        statuses = probe_engine.get_model_statuses()

        st.subheader("Model Readiness")
        for st_item in statuses:
            dot = "🟢" if st_item.ready else "🟡"
            st.markdown(f"{dot} **{st_item.code}** — {st_item.name}<br><small style='color:#64748b'>{html.escape(st_item.detail)}</small>", unsafe_allow_html=True)


        st.subheader("Models to Run")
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
                engine = _get_cached_engine(
                    results_root_str=results_root_str,
                    pretrained_dir_str=pretrained_dir_str,
                    selected_keys=tuple(selected_keys),
                )
                preds = engine.compare_pair(
                    image_a=img_a,
                    title_a=title_a,
                    image_b=img_b,
                    title_b=title_b,
                    thresholds_override=threshold_overrides,
                    selected_keys=selected_keys,
                )
            st.session_state["last_results"] = preds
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
                  <div style="margin-top:0.5rem;font-size:0.88rem;color:#334155;">💡 {insight_str}</div>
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


if __name__ == "__main__":
    main()
