"""
app.py — Streamlit dashboard for the Fake Instagram Account Detector.

Run:
    streamlit run src/app.py

Features:
  • Single account analysis with risk gauge
  • CSV batch upload and results table
  • Feature importance chart
  • Model performance metrics
"""

import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PATHS, FEATURES, FEATURE_DISPLAY, THRESHOLDS
from utils import dict_to_df, interpret_score, preprocess, load_data

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Fake Instagram Detector",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Theme (maroon-dark) ─────────────────────────────────────────────────────

st.markdown("""
<style>
  /* Global */
  html, body, [data-testid="stAppViewContainer"] {
    background-color: #1A0A0E;
    color: #F5E6D3;
    font-family: 'Courier New', monospace;
  }
  [data-testid="stSidebar"] {
    background-color: #120508;
    border-right: 1px solid #6B0F1A;
  }
  /* Headings */
  h1, h2, h3 { color: #FF6B8A !important; }
  /* Input widgets */
  .stNumberInput > div > div > input,
  .stTextInput > div > div > input,
  .stSelectbox > div > div {
    background-color: #2A0812 !important;
    color: #F5E6D3 !important;
    border: 1px solid #6B0F1A !important;
  }
  /* Buttons */
  .stButton > button {
    background-color: #6B0F1A;
    color: #F5E6D3;
    border: 1px solid #C41E3A;
    border-radius: 4px;
    font-family: 'Courier New', monospace;
    transition: all 0.2s;
  }
  .stButton > button:hover {
    background-color: #C41E3A;
    border-color: #FF6B8A;
  }
  /* Metric cards */
  [data-testid="metric-container"] {
    background-color: #2A0812;
    border: 1px solid #6B0F1A;
    border-radius: 6px;
    padding: 10px;
  }
  /* Tables */
  .stDataFrame { border: 1px solid #6B0F1A; }
  /* Divider */
  hr { border-color: #6B0F1A; }
  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background-color: #120508; }
  .stTabs [data-baseweb="tab"] { color: #D4A080; }
  .stTabs [aria-selected="true"] { color: #FF6B8A !important; border-bottom: 2px solid #FF6B8A; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ─────────────────────────────────────────────────────────────────

DARK    = "#1A0A0E"
CRIMSON = "#C41E3A"
ROSE    = "#FF6B8A"
WINE    = "#8B1A2B"
CREAM   = "#F5E6D3"


@st.cache_resource
def load_model():
    model_path  = os.path.join(PATHS["models"], "xgb_model.pkl")
    scaler_path = os.path.join(PATHS["models"], "scaler.pkl")
    if not os.path.exists(model_path):
        return None, None
    with open(model_path,  "rb") as f: model  = pickle.load(f)
    with open(scaler_path, "rb") as f: scaler = pickle.load(f)
    return model, scaler


def predict_single(model, scaler, account: dict) -> dict:
    df = dict_to_df(account)
    X  = pd.DataFrame(scaler.transform(df), columns=FEATURES)
    score = float(model.predict_proba(X)[0, 1])
    return interpret_score(score, threshold)


def predict_batch(model, scaler, df: pd.DataFrame) -> pd.DataFrame:
    for col in FEATURES:
        if col not in df.columns:
            df[col] = 0
    X  = df[FEATURES].copy()
    Xs = pd.DataFrame(scaler.transform(X), columns=FEATURES)
    probs = model.predict_proba(Xs)[:, 1]
    df = df.copy()
    df["fake_prob"] = probs
    df["verdict"]   = ["FAKE" if p >= threshold else "REAL" for p in probs]
    df["risk"]      = ["HIGH" if p >= 0.75 else "MEDIUM" if p >= 0.50 else "LOW" for p in probs]
    return df


def gauge_chart(score: float, verdict: str):
    """Draw a half-circle gauge."""
    fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)

    # Draw arc segments
    segs = [(0.0, 0.50, "#1B5E20"), (0.50, 0.75, "#E65100"), (0.75, 1.0, CRIMSON)]
    theta_range = np.pi  # 180°
    for lo, hi, color in segs:
        theta = np.linspace(np.pi - hi * theta_range, np.pi - lo * theta_range, 100)
        ax.plot(theta, [1] * 100, lw=20, color=color, solid_capstyle="butt", alpha=0.8)

    # Needle
    angle = np.pi - score * theta_range
    ax.annotate("", xy=(angle, 0.9), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=CREAM, lw=2))

    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["polar"].set_visible(False)

    color = CRIMSON if verdict == "FAKE" else "#4CAF50"
    ax.text(np.pi / 2, -0.3, f"{score:.1%}", ha="center", va="center",
            fontsize=20, color=CREAM, fontweight="bold", transform=ax.transData)
    ax.text(np.pi / 2, -0.55, verdict, ha="center", va="center",
            fontsize=16, color=color, fontweight="bold", transform=ax.transData)

    return fig


def feature_importance_chart(model):
    scores = model.get_booster().get_fscore()
    if not scores:
        scores = dict(zip(FEATURES, model.feature_importances_))
    feat_df = pd.DataFrame(scores.items(), columns=["feature", "importance"])
    feat_df["feature"] = feat_df["feature"].map(lambda x: FEATURE_DISPLAY.get(x, x))
    feat_df = feat_df.sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor("#120508")
    bars = ax.barh(feat_df["feature"], feat_df["importance"],
                   color=CRIMSON, edgecolor=WINE, linewidth=0.6)
    ax.tick_params(colors=CREAM, labelsize=9)
    ax.set_xlabel("Importance (F-score)", color=CREAM)
    ax.set_title("Feature Importance", color=ROSE, fontsize=12)
    for spine in ax.spines.values():
        spine.set_edgecolor(WINE)
    ax.grid(True, axis="x", alpha=0.2, color=WINE)
    return fig


# ─── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.markdown("## Settings")
threshold = st.sidebar.slider(
    "Decision Threshold", 0.10, 0.50, THRESHOLDS["fake_default"], 0.05,
    help="Accounts with fake probability ≥ threshold are labeled FAKE"
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Risk Tiers**\n"
    "- <span style='color:#FF4136;'>■</span> HIGH   ≥ 75%\n"
    "- <span style='color:#FFA500;'>■</span> MEDIUM ≥ 50%\n"
    "- <span style='color:#2ECC40;'>■</span> LOW    < 50%",
    unsafe_allow_html=True
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**\n\n"
    "XGBoost-based classifier trained on 5,000 Instagram accounts.\n\n"
    "Features: profile metadata, follower ratios, username patterns."
)

# ─── Header ──────────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align:center; padding: 20px 0 10px;'>
  <h1 style='font-size:2.4rem; letter-spacing:3px; color:#FF6B8A;'>
    FAKE ACCOUNT DETECTOR
  </h1>
  <p style='color:#D4A080; font-size:1rem; letter-spacing:1px;'>
    XGBoost-Based Detection of Fake Instagram Accounts
  </p>
</div>
<hr/>
""", unsafe_allow_html=True)

# ─── Load model ───────────────────────────────────────────────────────────────

model, scaler = load_model()
if model is None:
    st.error(
        "⚠️  No trained model found. "
        "Run `python src/train.py` first to generate `models/xgb_model.pkl`."
    )
    st.stop()

# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["Single Account", "Batch Analysis", "Model Info"])

# ════════════════════════════════════════════════════════
# TAB 1 — Single Account
# ════════════════════════════════════════════════════════
with tab1:
    st.subheader("Analyse a Single Account")
    st.caption("Fill in the account metadata and click Predict.")

    col1, col2 = st.columns(2)

    with col1:
        profile_pic      = st.selectbox("Has Profile Picture",   [1, 0], index=0)
        nums_user        = st.number_input("Nums/Length Username (%)", 0.0, 1.0, 0.0, 0.01, help="Ratio of digits to total username length. E.g., 'user123' = 3/7 ≈ 0.43. Fake accounts often have more numbers in username.")
        fullname_words   = st.number_input("Full Name Word Count",     0, 20,  2,  1)
        nums_fullname    = st.number_input("Nums/Length Full Name (%)",0.0, 1.0, 0.0, 0.01, help="Ratio of digits to total full name length. E.g., 'John Smith 123' = 3/14 ≈ 0.21. Fake accounts often have more numbers in name.")
        name_eq_username = st.selectbox("Name = Username",        [0, 1], index=0)
        description_len  = st.number_input("Description Length (chars)",   0, 500, 80, 5)

    with col2:
        external_url     = st.selectbox("Has External URL",       [0, 1], index=0)
        private          = st.selectbox("Private Account",        [0, 1], index=0)
        n_posts          = st.number_input("Post Count",           0, 10000, 100, 10)
        n_followers      = st.number_input("Follower Count",       0, 1_000_000, 500, 50)
        n_follows        = st.number_input("Following Count",      0, 10000, 300, 10)

    denom = n_follows if n_follows > 0 else 1
    ratio = round(n_followers / denom, 4)
    st.caption(f"📐 Follower/Following Ratio (auto): **{ratio:.4f}** — Authenticity indicator (higher = more legitimate)")

    account = {
        "profile pic":              profile_pic,
        "nums/length username":     nums_user,
        "fullname words":           fullname_words,
        "nums/length fullname":     nums_fullname,
        "name==username":           name_eq_username,
        "description length":       description_len,
        "external URL":             external_url,
        "private":                  private,
        "#posts":                   n_posts,
        "#followers":               n_followers,
        "#follows":                 n_follows,
        "followers_following_ratio": ratio,
    }

    if st.button("Predict", use_container_width=True):
        result = predict_single(model, scaler, account)
        score  = result["confidence"]
        verdict = result["verdict"]

        c1, c2, c3 = st.columns([1.5, 2, 1.5])
        with c2:
            st.pyplot(gauge_chart(score, verdict))

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Verdict",    verdict)
        col_b.metric("Risk Tier",  result["risk"])
        col_c.metric("Confidence", f"{score:.1%}")

        if verdict == "FAKE":
            st.error("This account exhibits characteristics commonly associated with **fake accounts**.")
        else:
            st.success("This account appears **legitimate** based on the model's analysis.")

        with st.expander("Raw feature input"):
            st.json(account)

# ════════════════════════════════════════════════════════
# TAB 2 — Batch
# ════════════════════════════════════════════════════════
with tab2:
    st.subheader("Batch CSV Analysis")
    st.caption(
        "Upload a CSV with the same column structure as the training data. "
        "The `fake` column is optional."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_raw = pd.read_csv(uploaded)
        st.write(f"**{len(df_raw)} accounts loaded.**")
        st.dataframe(df_raw.head(5), use_container_width=True)

        if st.button("Run Batch Prediction", use_container_width=True):
            with st.spinner("Analysing…"):
                df_out = predict_batch(model, scaler, df_raw.copy())

            summary = {
                "Total":  len(df_out),
                "Fake":   int((df_out["verdict"] == "FAKE").sum()),
                "Real":   int((df_out["verdict"] == "REAL").sum()),
                "High Risk":   int((df_out["risk"] == "HIGH").sum()),
                "Med Risk":    int((df_out["risk"] == "MEDIUM").sum()),
                "Low Risk":    int((df_out["risk"] == "LOW").sum()),
            }
            cols = st.columns(len(summary))
            for col, (k, v) in zip(cols, summary.items()):
                col.metric(k, v)

            # Color rows
            def highlight_row(row):
                if row["verdict"] == "FAKE" and row["risk"] == "HIGH":
                    return ["background-color: #3A0010"] * len(row)
                elif row["verdict"] == "FAKE":
                    return ["background-color: #2A0810"] * len(row)
                return [""] * len(row)

            display_cols = [c for c in df_out.columns
                            if c not in ["y_test", "y_proba"]]
            st.dataframe(
                df_out[display_cols].style.apply(highlight_row, axis=1),
                use_container_width=True
            )

            csv = df_out.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download Results CSV",
                csv, "predictions.csv", "text/csv",
                use_container_width=True
            )

# ════════════════════════════════════════════════════════
# TAB 3 — Model Info
# ════════════════════════════════════════════════════════
with tab3:
    st.subheader("Model Information")

    col1, col2 = st.columns([1.4, 1])

    with col1:
        st.markdown("#### Feature Importance")
        st.pyplot(feature_importance_chart(model), use_container_width=True)

    with col2:
        metrics_path = os.path.join(PATHS["outputs"], "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                metrics = json.load(f)
            st.markdown("#### Evaluation Metrics")
            r = metrics.get("report", {})
            st.metric("ROC-AUC",          f"{metrics.get('roc_auc', 0):.4f}")
            st.metric("Avg Precision",     f"{metrics.get('avg_precision', 0):.4f}")
            st.metric("Fake Precision",    f"{r.get('1', {}).get('precision', 0):.4f}")
            st.metric("Fake Recall",       f"{r.get('1', {}).get('recall', 0):.4f}")
            st.metric("Fake F1",           f"{r.get('1', {}).get('f1-score', 0):.4f}")
        else:
            st.info("Run `python src/train.py` to generate metrics.")

        st.markdown("#### Model Parameters")
        from config import MODEL_PARAMS
        st.json(MODEL_PARAMS)

    # Show pre-generated plots if available
    plot_files = {
        "Confusion Matrix":      os.path.join(PATHS["outputs"], "confusion_matrix.png"),
        "ROC & PR Curves":       os.path.join(PATHS["outputs"], "roc_pr_curves.png"),
        "Score Distribution":    os.path.join(PATHS["outputs"], "score_distribution.png"),
    }
    st.markdown("---")
    st.markdown("#### Training Evaluation Plots")
    pcols = st.columns(len(plot_files))
    for (title, path), col in zip(plot_files.items(), pcols):
        if os.path.exists(path):
            col.image(path, caption=title, use_container_width=True)
        else:
            col.caption(f"_{title} not found. Run train.py_")
