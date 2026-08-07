"""
app.py
======
Interactive Streamlit dashboard for the Customer Churn & LTV Pipeline.

Features:
    Sidebar   — Manual customer input  OR  batch CSV upload
    Tab 1     — Single Customer Risk Analysis
                  · Animated churn probability gauge
                  · 12-month LTV estimate card
                  · Business recommendation card (colour-coded by risk tier)
                  · SHAP waterfall bar chart explaining the prediction
    Tab 2     — Model & Data Performance
                  · Confusion matrix heatmap (seaborn)
                  · ROC-AUC + classification report table
                  · XGBoost feature importance bar chart

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ─────────────────────────────────────────────────────────────────
# Page config  (must be the FIRST Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn & LTV Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# Custom CSS — dark glassmorphism theme
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Background gradient */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #e0e0e0;
}

/* Cards */
.metric-card {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(120, 80, 255, 0.25);
}
.metric-card .label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(200, 200, 255, 0.6);
    margin-bottom: 6px;
}
.metric-card .value {
    font-size: 2.1rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.1;
}
.metric-card .sub {
    font-size: 0.75rem;
    color: rgba(200, 200, 255, 0.5);
    margin-top: 4px;
}

/* Action cards */
.action-high {
    background: linear-gradient(135deg, rgba(255,70,70,0.25), rgba(200,20,20,0.15));
    border: 1px solid rgba(255,100,100,0.4);
    border-radius: 16px; padding: 20px;
}
.action-medium {
    background: linear-gradient(135deg, rgba(255,180,0,0.2), rgba(200,130,0,0.12));
    border: 1px solid rgba(255,180,0,0.35);
    border-radius: 16px; padding: 20px;
}
.action-low {
    background: linear-gradient(135deg, rgba(0,220,130,0.2), rgba(0,160,80,0.12));
    border: 1px solid rgba(0,200,120,0.35);
    border-radius: 16px; padding: 20px;
}
.action-title { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; opacity: 0.7; margin-bottom: 8px; }
.action-body  { font-size: 1.1rem; font-weight: 600; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.85) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Tab styling */
button[data-baseweb="tab"] { font-weight: 600; }

/* Section headers */
.section-header {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: rgba(160, 140, 255, 0.7);
    margin: 16px 0 8px 0; border-bottom: 1px solid rgba(255,255,255,0.08);
    padding-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "recency_days", "frequency", "avg_order_value", "total_spend",
    "tenure_days", "unique_products", "unique_invoices",
    "avg_items_per_order", "monetary", "top_country_enc",
]

FEATURE_LABELS = {
    "recency_days":        "Recency (days since last purchase)",
    "frequency":           "Frequency (unique invoices)",
    "avg_order_value":     "Avg Order Value (£)",
    "total_spend":         "Total Lifetime Spend (£)",
    "tenure_days":         "Tenure (days as customer)",
    "unique_products":     "Unique Products Purchased",
    "unique_invoices":     "Unique Invoices",
    "avg_items_per_order": "Avg Items per Order",
    "monetary":            "Avg Monetary Value (£)",
    "top_country_enc":     "Country Segment (encoded)",
}

CHURN_MODEL_PATH = ROOT / "models" / "churn_xgboost.pkl"
LTV_MODEL_PATH   = ROOT / "models" / "ltv_gamma.pkl"
TEST_DATA_PATH   = ROOT / "data" / "processed" / "test.csv"


# ─────────────────────────────────────────────────────────────────
# Model loading (cached)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ML models…")
def load_models():
    """Load churn + LTV artifacts once per session."""
    churn_artifact = joblib.load(CHURN_MODEL_PATH)
    model          = churn_artifact["model"]
    feature_cols   = churn_artifact["feature_cols"]

    # Build SHAP explainer
    shap_explainer = None
    try:
        import shap
        shap_explainer = shap.TreeExplainer(model)
    except Exception:
        pass

    # LTV models
    bgf, ggf, ltv_meta = None, None, {}
    try:
        from lifetimes import BetaGeoFitter, GammaGammaFitter
        ltv_artifact = joblib.load(LTV_MODEL_PATH)
        bgf = BetaGeoFitter()
        bgf.params_ = pd.Series(ltv_artifact["bgf_params"])
        bgf.predict  = bgf.conditional_expected_number_of_purchases_up_to_time
        ggf = GammaGammaFitter()
        ggf.params_ = pd.Series(ltv_artifact["ggf_params"])
        ltv_meta = {
            "time_horizon":   ltv_artifact["time_horizon_months"],
            "discount_rate":  ltv_artifact["monthly_discount_rate"],
        }
    except Exception:
        pass

    return model, feature_cols, shap_explainer, bgf, ggf, ltv_meta


@st.cache_data(show_spinner=False)
def load_test_data():
    if TEST_DATA_PATH.exists():
        return pd.read_csv(TEST_DATA_PATH)
    return None


# ─────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────
def _predict_churn(model, feature_cols, row: dict) -> tuple[float, np.ndarray]:
    X = np.array([[row.get(c, 0) for c in feature_cols]], dtype=np.float32)
    prob = float(model.predict_proba(X)[0, 1])
    return prob, X


def _predict_ltv(bgf, ggf, ltv_meta, row: dict) -> float | None:
    if bgf is None or ggf is None:
        return None
    if row.get("monetary", 0) <= 0 or row.get("frequency", 0) < 1:
        return None
    try:
        freq   = pd.Series([row["frequency"]])
        rec    = pd.Series([row["recency_days"] / 7.0])
        T      = pd.Series([row["tenure_days"]  / 7.0])
        mon    = pd.Series([row["monetary"]])
        clv    = ggf.customer_lifetime_value(
            bgf, freq, rec, T, mon,
            time=ltv_meta["time_horizon"],
            discount_rate=ltv_meta["discount_rate"],
            freq="W",
        )
        return float(round(clv.iloc[0], 2))
    except Exception:
        return None


def _shap_top_drivers(explainer, X: np.ndarray, feature_cols: list[str]) -> tuple[list[str], list[float]]:
    """Return (feature labels, shap values) sorted by |shap| desc."""
    if explainer is None:
        return [], []
    try:
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]         # positive class
        sv = sv[0]             # shape (n_features,)
        ranked = np.argsort(np.abs(sv))[::-1]
        labels = [FEATURE_LABELS.get(feature_cols[i], feature_cols[i]) for i in ranked]
        vals   = [float(sv[i]) for i in ranked]
        return labels, vals
    except Exception:
        return [], []


def _classify_risk(prob: float) -> tuple[str, str, str]:
    """Returns (tier, css_class, action)."""
    if prob >= 0.70:
        return "HIGH",   "action-high",   "Send 20% Retention Coupon"
    if prob >= 0.40:
        return "MEDIUM", "action-medium", "Standard Email Nudge"
    return "LOW", "action-low", "No Action Required"


# ─────────────────────────────────────────────────────────────────
# Gauge chart (Plotly)
# ─────────────────────────────────────────────────────────────────
def _gauge_chart(prob: float):
    import plotly.graph_objects as go

    pct = round(prob * 100, 1)
    color = "#ef4444" if prob >= 0.7 else ("#f59e0b" if prob >= 0.4 else "#10b981")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct,
        delta={"reference": 50, "suffix": "%"},
        number={"suffix": "%", "font": {"size": 42, "color": color}},
        title={"text": "Churn Probability", "font": {"size": 16, "color": "#c0c0e0"}},
        gauge={
            "axis":  {"range": [0, 100], "tickwidth": 1, "tickcolor": "#888"},
            "bar":   {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "rgba(16,185,129,0.15)"},
                {"range": [40, 70], "color": "rgba(245,158,11,0.15)"},
                {"range": [70,100], "color": "rgba(239,68,68,0.15)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "value": pct},
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
        height=280,
        margin=dict(t=30, b=0, l=20, r=20),
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# SHAP bar chart
# ─────────────────────────────────────────────────────────────────
def _shap_bar_chart(labels: list[str], vals: list[float]):
    import plotly.graph_objects as go

    colors = ["#ef4444" if v > 0 else "#10b981" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals[::-1],
        y=labels[::-1],
        orientation="h",
        marker_color=colors[::-1],
        text=[f"{v:+.3f}" for v in vals[::-1]],
        textposition="outside",
    ))
    fig.update_layout(
        title=dict(text="SHAP Feature Contributions (positive = raises churn risk)",
                   font=dict(size=13, color="#c0c0e0")),
        xaxis=dict(title="SHAP value", color="#aaa", zeroline=True,
                   zerolinecolor="rgba(255,255,255,0.2)"),
        yaxis=dict(color="#ccc", automargin=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
        height=max(320, len(labels) * 38),
        margin=dict(l=10, r=80, t=50, b=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# Confusion matrix (seaborn / matplotlib)
# ─────────────────────────────────────────────────────────────────
def _confusion_matrix_fig(model, feature_cols):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    df = load_test_data()
    if df is None:
        return None

    avail = [c for c in feature_cols if c in df.columns]
    X = df[avail].values.astype(np.float32)
    y = df["churn"].values
    preds = (model.predict_proba(X)[:, 1] >= 0.5).astype(int)
    cm = confusion_matrix(y, preds)

    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdPu",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax, linewidths=0.5, linecolor="#333",
        annot_kws={"size": 16, "weight": "bold", "color": "white"},
    )
    ax.set_xlabel("Predicted", color="#ccc", fontsize=11)
    ax.set_ylabel("Actual",    color="#ccc", fontsize=11)
    ax.set_title("Confusion Matrix — Held-Out Test Set", color="#c0c0e0", fontsize=12, pad=12)
    ax.tick_params(colors="#aaa")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
# Feature importance chart
# ─────────────────────────────────────────────────────────────────
def _feature_importance_fig(model, feature_cols):
    import plotly.graph_objects as go

    fi = model.feature_importances_
    sorted_idx = np.argsort(fi)
    labels = [FEATURE_LABELS.get(feature_cols[i], feature_cols[i]) for i in sorted_idx]
    values = fi[sorted_idx]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(
            color=values,
            colorscale="Purples",
            line=dict(color="rgba(255,255,255,0.1)", width=0.5),
        ),
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title=dict(text="XGBoost Feature Importances (gain)",
                   font=dict(size=13, color="#c0c0e0")),
        xaxis=dict(title="Importance Score", color="#aaa"),
        yaxis=dict(color="#ccc", automargin=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
        height=380,
        margin=dict(l=10, r=80, t=50, b=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# ROC curve
# ─────────────────────────────────────────────────────────────────
def _roc_curve_fig(model, feature_cols):
    import plotly.graph_objects as go
    from sklearn.metrics import roc_auc_score, roc_curve

    df = load_test_data()
    if df is None:
        return None, None

    avail  = [c for c in feature_cols if c in df.columns]
    X      = df[avail].values.astype(np.float32)
    y      = df["churn"].values
    probas = model.predict_proba(X)[:, 1]
    auc    = roc_auc_score(y, probas)
    fpr, tpr, _ = roc_curve(y, probas)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"XGBoost (AUC = {auc:.4f})",
        line=dict(color="#a78bfa", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(167,139,250,0.12)",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="rgba(255,255,255,0.25)", dash="dash"),
        name="Random baseline",
    ))
    fig.update_layout(
        title=dict(text=f"ROC Curve — AUC = {auc:.4f}", font=dict(size=13, color="#c0c0e0")),
        xaxis=dict(title="False Positive Rate", color="#aaa"),
        yaxis=dict(title="True Positive Rate",  color="#aaa"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
        height=360,
        margin=dict(l=10, r=20, t=50, b=30),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#ccc")),
    )
    return fig, auc


# ═══════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════

# ── Header ──────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 30px 0 10px 0;">
  <h1 style="font-size:2.4rem; font-weight:800; color:#fff;
             background: linear-gradient(90deg,#a78bfa,#60a5fa);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
    🔮 Churn & LTV Intelligence
  </h1>
  <p style="color:rgba(200,200,255,0.55); font-size:0.95rem; margin-top:-8px;">
    XGBoost · BG/NBD Gamma-Gamma · SHAP Explainability · FastAPI
  </p>
</div>
""", unsafe_allow_html=True)

# ── Load models ─────────────────────────────────────────────────────
models_ok = CHURN_MODEL_PATH.exists() and LTV_MODEL_PATH.exists()

if not models_ok:
    st.error(
        "**Model artifacts not found.** "
        "Run `python scripts/full_pipeline.py` to train the models first.",
        icon="⚠️",
    )
    st.stop()

model, feature_cols, shap_explainer, bgf, ggf, ltv_meta = load_models()

# ═══════════════════════════════════════════════════════════════════
# SIDEBAR — Input Controls
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Customer Input")
    st.markdown('<div class="section-header">Mode</div>', unsafe_allow_html=True)

    input_mode = st.radio(
        "Input mode",
        ["Manual entry", "Upload batch CSV"],
        label_visibility="collapsed",
    )

    st.divider()

    if input_mode == "Manual entry":
        st.markdown('<div class="section-header">Customer Features</div>', unsafe_allow_html=True)

        customer_id = st.text_input("Customer ID", value="CUST-DEMO-001")

        recency_days        = st.slider("Recency (days since last purchase)", 0, 730, 45)
        frequency           = st.slider("Frequency (unique invoices)",        1, 100,  8)
        avg_order_value     = st.number_input("Avg Order Value (£)",          0.0, 10000.0, 220.5, step=10.0)
        total_spend         = st.number_input("Total Lifetime Spend (£)",     0.0, 200000.0, 1764.0, step=100.0)
        tenure_days         = st.slider("Tenure (days as customer)",          0, 1000, 365)
        unique_products     = st.slider("Unique Products",                    1, 200, 32)
        unique_invoices     = frequency   # kept in sync
        avg_items_per_order = st.number_input("Avg Items per Order",          0.0, 200.0, 12.5, step=1.0)
        monetary            = st.number_input("Avg Monetary Value (£)",       0.0, 10000.0, 220.5, step=10.0)
        top_country_enc     = st.selectbox("Country Segment", [0, 1, 2, 3, 4], index=2)

        single_row = {
            "customer_id":        customer_id,
            "recency_days":       float(recency_days),
            "frequency":          int(frequency),
            "avg_order_value":    float(avg_order_value),
            "total_spend":        float(total_spend),
            "tenure_days":        float(tenure_days),
            "unique_products":    int(unique_products),
            "unique_invoices":    int(unique_invoices),
            "avg_items_per_order": float(avg_items_per_order),
            "monetary":           float(monetary),
            "top_country_enc":    int(top_country_enc),
        }
        batch_df = None

    else:
        st.markdown('<div class="section-header">Upload CSV</div>', unsafe_allow_html=True)
        st.caption(f"Required columns: `{', '.join(FEATURE_COLS)}`")
        uploaded = st.file_uploader("Drop a CSV here", type=["csv"])
        single_row = None
        batch_df   = None

        if uploaded:
            try:
                batch_df = pd.read_csv(uploaded)
                missing  = [c for c in FEATURE_COLS if c not in batch_df.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                    batch_df = None
                else:
                    st.success(f"✅ Loaded {len(batch_df):,} rows")
            except Exception as e:
                st.error(f"CSV parse error: {e}")

    st.divider()
    st.caption("Model v2.0.0 · UCI Online Retail Dataset")


# ═══════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs(["🎯 Single Customer Risk", "📊 Model & Data Performance"])


# ───────────────────────────────────────────────────────────────────
# TAB 1 — Single Customer Risk
# ───────────────────────────────────────────────────────────────────
with tab1:
    if batch_df is not None:
        # ── Batch results table ──────────────────────────────────
        st.markdown("### Batch Prediction Results")

        rows = []
        for _, r in batch_df.iterrows():
            row_dict = r.to_dict()
            prob, X_vec = _predict_churn(model, feature_cols, row_dict)
            ltv  = _predict_ltv(bgf, ggf, ltv_meta, row_dict)
            tier, _, action = _classify_risk(prob)
            rows.append({
                "Customer ID":        row_dict.get("customer_id", "—"),
                "Churn Prob":         f"{prob:.1%}",
                "Risk Tier":          tier,
                "12m LTV (£)":        f"{ltv:,.2f}" if ltv else "N/A",
                "Recommended Action": action,
            })

        results_df = pd.DataFrame(rows)

        # Colour rows by risk
        def _colour_row(row):
            colour_map = {"HIGH": "#3d1515", "MEDIUM": "#3d2f00", "LOW": "#0d2e1f"}
            bg = colour_map.get(row["Risk Tier"], "transparent")
            return [f"background-color:{bg}" for _ in row]

        st.dataframe(
            results_df.style.apply(_colour_row, axis=1),
            use_container_width=True,
            height=min(400, 35 + len(results_df) * 35),
        )

        # Summary KPIs
        n_high   = (results_df["Risk Tier"] == "HIGH").sum()
        n_medium = (results_df["Risk Tier"] == "MEDIUM").sum()
        n_low    = (results_df["Risk Tier"] == "LOW").sum()

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="metric-card">
                <div class="label">🔴 High Risk</div>
                <div class="value" style="color:#ef4444">{n_high}</div>
                <div class="sub">customers</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <div class="label">🟡 Medium Risk</div>
                <div class="value" style="color:#f59e0b">{n_medium}</div>
                <div class="sub">customers</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card">
                <div class="label">🟢 Low Risk</div>
                <div class="value" style="color:#10b981">{n_low}</div>
                <div class="sub">customers</div></div>""", unsafe_allow_html=True)

    elif single_row is not None:
        # ── Single customer analysis ─────────────────────────────
        prob, X_vec = _predict_churn(model, feature_cols, single_row)
        ltv         = _predict_ltv(bgf, ggf, ltv_meta, single_row)
        tier, css, action = _classify_risk(prob)
        shap_labels, shap_vals = _shap_top_drivers(shap_explainer, X_vec, feature_cols)

        st.markdown(f"### Analysis for `{single_row['customer_id']}`")

        # ── Row 1: Gauge + KPI cards ──────────────────────────────
        col_gauge, col_cards = st.columns([1, 1.2])

        with col_gauge:
            import plotly.graph_objects as go
            st.plotly_chart(_gauge_chart(prob), use_container_width=True)

        with col_cards:
            st.markdown("<br>", unsafe_allow_html=True)

            # LTV card
            ltv_str = f"£{ltv:,.2f}" if ltv is not None else "N/A"
            st.markdown(f"""<div class="metric-card" style="margin-bottom:12px;">
                <div class="label">📈 Predicted 12-Month LTV</div>
                <div class="value">{ltv_str}</div>
                <div class="sub">BG/NBD · Gamma-Gamma model</div>
            </div>""", unsafe_allow_html=True)

            # Churn risk flag
            flag = "⚠️ AT RISK" if prob >= 0.5 else "✅ RETAINED"
            flag_color = "#ef4444" if prob >= 0.5 else "#10b981"
            st.markdown(f"""<div class="metric-card" style="margin-bottom:12px;">
                <div class="label">Status</div>
                <div class="value" style="font-size:1.6rem;color:{flag_color}">{flag}</div>
                <div class="sub">threshold @ 50%</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Row 2: Action card + Risk tier ────────────────────────
        col_act, col_tier = st.columns(2)
        with col_act:
            st.markdown(f"""<div class="{css}">
                <div class="action-title">💡 Recommended CRM Action</div>
                <div class="action-body">{action}</div>
            </div>""", unsafe_allow_html=True)
        with col_tier:
            tier_colors = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"}
            st.markdown(f"""<div class="{css}">
                <div class="action-title">🎯 Risk Tier</div>
                <div class="action-body" style="color:{tier_colors[tier]};font-size:1.8rem;">{tier}</div>
            </div>""", unsafe_allow_html=True)

        # ── SHAP bar chart ────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        if shap_labels:
            st.plotly_chart(_shap_bar_chart(shap_labels, shap_vals), use_container_width=True)
        else:
            st.info("SHAP explainability unavailable (SHAP values could not be computed).")
    else:
        st.info("👈 Upload a CSV from the sidebar to run batch predictions.")


# ───────────────────────────────────────────────────────────────────
# TAB 2 — Model & Data Performance
# ───────────────────────────────────────────────────────────────────
with tab2:
    test_df = load_test_data()

    if test_df is None:
        st.warning("Test dataset not found. Run `preprocess.py` first.")
    else:
        import matplotlib
        matplotlib.use("Agg")   # headless backend for server rendering

        # ── KPI row ──────────────────────────────────────────────
        from sklearn.metrics import (
            accuracy_score, f1_score, precision_score,
            recall_score, roc_auc_score,
        )

        avail = [c for c in feature_cols if c in test_df.columns]
        X_test = test_df[avail].values.astype(np.float32)
        y_test = test_df["churn"].values
        probas  = model.predict_proba(X_test)[:, 1]
        preds   = (probas >= 0.5).astype(int)

        roc_auc  = roc_auc_score(y_test, probas)
        acc      = accuracy_score(y_test, preds)
        f1       = f1_score(y_test, preds, zero_division=0)
        prec     = precision_score(y_test, preds, zero_division=0)
        rec      = recall_score(y_test, preds, zero_division=0)

        c1, c2, c3, c4, c5 = st.columns(5)
        metrics = [
            ("ROC-AUC",   f"{roc_auc:.4f}", "#a78bfa"),
            ("Accuracy",  f"{acc:.2%}",     "#60a5fa"),
            ("F1-Score",  f"{f1:.4f}",      "#34d399"),
            ("Precision", f"{prec:.4f}",    "#fbbf24"),
            ("Recall",    f"{rec:.4f}",     "#f87171"),
        ]
        for col, (label, val, color) in zip([c1, c2, c3, c4, c5], metrics):
            with col:
                st.markdown(f"""<div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value" style="color:{color};font-size:1.6rem">{val}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Confusion matrix + ROC side by side ──────────────────
        col_cm, col_roc = st.columns(2)

        with col_cm:
            fig_cm = _confusion_matrix_fig(model, feature_cols)
            if fig_cm:
                st.pyplot(fig_cm)

        with col_roc:
            roc_result = _roc_curve_fig(model, feature_cols)
            if roc_result[0]:
                st.plotly_chart(roc_result[0], use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Feature importance ────────────────────────────────────
        st.plotly_chart(_feature_importance_fig(model, feature_cols), use_container_width=True)

        # ── Dataset stats table ───────────────────────────────────
        st.markdown('<div class="section-header">Dataset Statistics</div>', unsafe_allow_html=True)
        stats = {
            "Test set size":           f"{len(test_df):,} customers",
            "Churn rate (test)":       f"{y_test.mean():.1%}",
            "Engineered features":     str(len(avail)),
            "XGBoost n_estimators":    "400",
            "XGBoost max_depth":       "6",
            "XGBoost learning_rate":   "0.05",
        }
        st.table(pd.DataFrame(list(stats.items()), columns=["Metric", "Value"]).set_index("Metric"))
