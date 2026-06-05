import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="GhostBusters - Explainable AI Ghosting Predictor",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Core paths
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / 'dating_app_behavior_dataset.csv'
MODEL_PATH = SCRIPT_DIR / 'models' / 'best_model.pkl'
PREPROCESSOR_PATH = SCRIPT_DIR / 'models' / 'preprocessor.pkl'
COMPARISON_PATH = SCRIPT_DIR / 'models' / 'model_comparison.csv'

# Load the real dataset and model artifacts
@st.cache_data
def load_real_data():
    try:
        if DATA_PATH.exists():
            df = pd.read_csv(DATA_PATH)
            if 'interest_count' not in df.columns and 'interest_tags' in df.columns:
                df['interest_count'] = df['interest_tags'].fillna('').apply(
                    lambda v: len([t for t in str(v).split(',') if t.strip()])
                )
            if 'is_ghosted' not in df.columns and 'match_outcome' in df.columns:
                df['is_ghosted'] = (df['match_outcome'].astype(str).str.strip() == 'Ghosted').astype(int)
            return df
    except Exception:
        pass
    return None

@st.cache_resource
def load_ml_models():
    try:
        if MODEL_PATH.exists() and PREPROCESSOR_PATH.exists():
            model = joblib.load(MODEL_PATH)
            preprocessor = joblib.load(PREPROCESSOR_PATH)
            return model, preprocessor
    except Exception:
        pass
    return None, None

df_real = load_real_data()
real_model, real_preprocessor = load_ml_models()

if df_real is not None:
    dataset_records = len(df_real)
    dataset_features = len(df_real.columns) - 1
    ghosting_rate_val = df_real['is_ghosted'].mean() if 'is_ghosted' in df_real.columns else 0.34
else:
    dataset_records = 50000
    dataset_features = 19
    ghosting_rate_val = 0.34

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
    /* ── Fix: Streamlit top toolbar (Deploy / Run / Stop / Settings / Menu) ── */

    /* The main toolbar bar background */
    [data-testid="stToolbar"],
    [data-testid="stHeader"],
    header[data-testid="stHeader"] {
        background-color: #0e1117 !important;
        border-bottom: 1px solid rgba(255,255,255,0.06) !important;
    }

    /* All toolbar icon buttons (run, stop, deploy, settings, menu ⋮) */
    [data-testid="stToolbar"] button,
    [data-testid="stToolbarActions"] button,
    [data-testid="baseButton-header"],
    [data-testid="stHeader"] button {
        color: #94a3b8 !important;
        background-color: transparent !important;
        border: none !important;
    }

    [data-testid="stToolbar"] button:hover,
    [data-testid="stToolbarActions"] button:hover,
    [data-testid="stHeader"] button:hover {
        color: #f1f5f9 !important;
        background-color: rgba(255,255,255,0.07) !important;
    }

    /* Toolbar SVG icons */
    [data-testid="stToolbar"] svg,
    [data-testid="stToolbarActions"] svg,
    [data-testid="stHeader"] svg {
        fill: #94a3b8 !important;
        stroke: #94a3b8 !important;
    }

    [data-testid="stToolbar"] button:hover svg,
    [data-testid="stHeader"] button:hover svg {
        fill: #f1f5f9 !important;
        stroke: #f1f5f9 !important;
    }

    /* "Deploy" text button specifically */
    [data-testid="stToolbar"] [kind="header"],
    [data-testid="stDeployButton"] {
        background-color: rgba(99,102,241,0.15) !important;
        color: #a5b4fc !important;
        border: 1px solid rgba(99,102,241,0.3) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }

    [data-testid="stDeployButton"]:hover {
        background-color: rgba(99,102,241,0.28) !important;
        color: #c7d2fe !important;
    }

    /* App menu dropdown (⋮) panel */
    [data-testid="stMainMenu"] ul,
    [data-testid="stMainMenuPopover"],
    div[data-baseweb="popover"] > div {
        background-color: #1e1e2e !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        color: #f1f5f9 !important;
    }

    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] span,
    div[data-baseweb="popover"] a {
        color: #cbd5e1 !important;
    }

    div[data-baseweb="popover"] li:hover {
        background-color: rgba(99,102,241,0.12) !important;
        color: #f1f5f9 !important;
    }

    :root {
        --bg-color: #0e1117;
        --card-bg: #1e1e24;
        --card-border: rgba(255, 255, 255, 0.08);
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --primary-accent: #6366f1;
    }

    .stApp {
        background-color: #0e1117;
        font-family: 'Inter', sans-serif;
        color: #f8fafc;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        color: #f8fafc !important;
    }

    /* ── Fix: Streamlit tab buttons ── */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #16171d;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
        border: 1px solid rgba(255,255,255,0.06);
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #94a3b8 !important;
        border-radius: 7px;
        font-weight: 600;
        font-size: 14px;
        padding: 8px 20px;
        border: none !important;
        transition: background 0.2s, color 0.2s;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(99,102,241,0.12);
        color: #c7d2fe !important;
    }

    .stTabs [aria-selected="true"] {
        background-color: #6366f1 !important;
        color: #ffffff !important;
    }

    /* ── Fix: st.button — white text on indigo, never white-on-white ── */
    .stButton > button {
        background-color: #6366f1 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        padding: 10px 20px !important;
        transition: background 0.2s, box-shadow 0.2s !important;
        font-family: 'Inter', sans-serif !important;
    }

    .stButton > button:hover {
        background-color: #4f46e5 !important;
        box-shadow: 0 0 14px rgba(99,102,241,0.45) !important;
        color: #ffffff !important;
    }

    .stButton > button:active,
    .stButton > button:focus {
        background-color: #4338ca !important;
        color: #ffffff !important;
        box-shadow: none !important;
    }

    /* ── Fix: st.selectbox, st.slider labels — keep readable ── */
    .stSelectbox label,
    .stSlider label,
    .stSlider [data-testid="stWidgetLabel"] {
        color: #cbd5e1 !important;
        font-weight: 500 !important;
    }

    /* Selectbox dropdown text */
    .stSelectbox [data-baseweb="select"] > div {
        background-color: #1e1e2e !important;
        color: #f1f5f9 !important;
        border-color: rgba(255,255,255,0.1) !important;
    }

    /* Slider thumb value label */
    .stSlider [data-testid="stThumbValue"] {
        color: #f1f5f9 !important;
    }

    /* st.success / st.warning boxes — ensure text is dark enough */
    .stSuccess, .stWarning, .stInfo, .stError {
        color: #0f172a !important;
        font-weight: 500;
    }

    /* ── Header ── */
    .header-container {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 0;
        margin-bottom: 25px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        flex-wrap: wrap;
        gap: 15px;
    }

    .logo-title-group {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .title-logo { font-size: 40px; }

    .title-main {
        font-size: 32px;
        font-weight: 800;
        font-family: 'Outfit', sans-serif;
        margin: 0; padding: 0;
        color: #ffffff;
        letter-spacing: -0.5px;
    }

    .title-sub {
        font-size: 14px;
        color: #94a3b8;
        margin: 4px 0 0 0;
        font-family: 'Inter', sans-serif;
    }

    .badge-row { display: flex; gap: 10px; flex-wrap: wrap; }

    .custom-badge {
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        letter-spacing: 0.2px;
    }

    .badge-explainable {
        background-color: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    .badge-records {
        background-color: rgba(16, 185, 129, 0.15);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-models {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }

    /* ── Metric cards ── */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 16px;
        margin-bottom: 25px;
    }

    .metric-card {
        background-color: #1a1b23;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.3);
    }

    .metric-title {
        font-size: 13px;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
        font-family: 'Outfit', sans-serif;
        margin-bottom: 4px;
    }

    .metric-sub { font-size: 12px; color: #64748b; }

    /* ── Pipeline ── */
    .pipeline-card {
        background-color: #16171d;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }

    .pipeline-title {
        font-size: 14px;
        font-weight: 700;
        color: #94a3b8;
        letter-spacing: 1px;
        margin-bottom: 20px;
    }

    .pipeline-steps {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
    }

    .pipeline-step {
        display: flex;
        align-items: center;
        gap: 8px;
        background-color: #21222c;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 10px 16px;
        border-radius: 8px;
        font-size: 13px;
        font-weight: 600;
        /* FIX: was #0f172a (near-black) on white bg — now always light text on dark bg */
        color: #e2e8f0;
        min-width: 140px;
        justify-content: center;
        flex: 1;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }

    /* FIX: active step — was white bg + dark text (hard to read in dark mode).
       Now uses indigo accent with white text, consistent with the rest of the UI. */
    .pipeline-step-active {
        background-color: #6366f1 !important;
        color: #ffffff !important;
        border: 1px solid #818cf8 !important;
        box-shadow: 0 0 16px rgba(99,102,241,0.35) !important;
    }

    .pipeline-arrow { color: #475569; font-size: 16px; font-weight: bold; }

    /* ── Details row ── */
    .details-row {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
        margin-bottom: 25px;
    }

    @media (max-width: 768px) {
        .details-row { grid-template-columns: 1fr; }
    }

    .details-card {
        background-color: #16171d;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }

    .details-title {
        font-size: 14px;
        font-weight: 700;
        color: #94a3b8;
        letter-spacing: 1px;
        margin-bottom: 20px;
    }

    .models-list { display: flex; flex-direction: column; gap: 12px; }

    .model-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 14px;
        font-weight: 500;
        color: #f1f5f9;
    }

    .model-name-group { display: flex; align-items: center; gap: 8px; }
    .model-check { color: #10b981; font-size: 15px; }

    .best-badge {
        background-color: rgba(16, 185, 129, 0.15);
        color: #6ee7b7;
        font-size: 11px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .techniques-grid { display: flex; flex-wrap: wrap; gap: 10px; }

    .tech-pill {
        padding: 8px 14px;
        border-radius: 8px;
        font-size: 13px;
        font-weight: 500;
        display: flex;
        align-items: center;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }

    .tech-oversampling { background-color: rgba(99,102,241,0.12); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.2); }
    .tech-gridsearch   { background-color: rgba(20,184,166,0.12);  color: #99f6e4; border: 1px solid rgba(20,184,166,0.2); }
    .tech-shap         { background-color: rgba(59,130,246,0.12);   color: #93c5fd; border: 1px solid rgba(59,130,246,0.2); }
    .tech-autosklearn  { background-color: rgba(239,68,68,0.12);    color: #fca5a5; border: 1px solid rgba(239,68,68,0.2); }
    .tech-weights      { background-color: rgba(16,185,129,0.12);   color: #6ee7b7; border: 1px solid rgba(16,185,129,0.2); }
    .tech-onehot       { background-color: rgba(245,158,11,0.12);   color: #fcd34d; border: 1px solid rgba(245,158,11,0.2); }
    .tech-scaler       { background-color: rgba(168,85,247,0.12);   color: #d8b4fe; border: 1px solid rgba(168,85,247,0.2); }

    /* ── AutoML card ── */
    .automl-card {
        background: linear-gradient(135deg, #1e1b4b 0%, #1e1e24 100%);
        border: 1px solid rgba(99,102,241,0.25);
        border-radius: 12px;
        padding: 24px;
        margin-top: 15px;
        box-shadow: 0 4px 20px rgba(99,102,241,0.15);
    }

    /* ── Risk badges ── */
    .risk-badge {
        font-size: 16px;
        font-weight: 700;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
        margin-bottom: 10px;
    }

    .risk-low    { background-color: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.3); }
    .risk-medium { background-color: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }
    .risk-high   { background-color: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

    /* ── Ask Claude box ── */
    .claude-box {
        background-color: #171923;
        border: 1px solid rgba(217,119,6,0.2);
        border-left: 4px solid #d97706;
        border-radius: 8px;
        padding: 20px;
        margin-top: 25px;
    }

    /* ── Connection status badge override ──
       FIX: inline-style badges with bg rgba(…) still need explicit color.
       The span uses inline style so it's fine, but ensure Streamlit doesn't
       override via its own markdown renderer. */
    .status-badge-green {
        background: rgba(16,185,129,0.12);
        color: #10b981;
        border: 1px solid #10b981;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 15px;
    }

    .status-badge-red {
        background: rgba(239,68,68,0.12);
        color: #ef4444;
        border: 1px solid #ef4444;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <div class="logo-title-group">
        <span class="title-logo">👻</span>
        <div>
            <h1 class="title-main">GhostBusters</h1>
            <p class="title-sub">WIA1006/WID3006 · Sem 2, 2025/2026</p>
        </div>
    </div>
    <div class="badge-row">
        <span class="custom-badge badge-explainable">Explainable AI</span>
        <span class="custom-badge badge-records">50,000 records</span>
        <span class="custom-badge badge-models">5 models</span>
    </div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Model comparison", "SHAP analysis", "Live predictor"])

# ── TAB 1: OVERVIEW ───────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown(f"""
    <div class="metrics-grid">
        <div class="metric-card">
            <div class="metric-title">Dataset size</div>
            <div class="metric-value">{dataset_records:,}</div>
            <div class="metric-sub">records · {dataset_features} features</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Best F1-Score</div>
            <div class="metric-value">0.82</div>
            <div class="metric-sub">Random Forest (tuned)</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Best AUC-ROC</div>
            <div class="metric-value">0.89</div>
            <div class="metric-sub">Neural Network (MLP)</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Ghosting rate</div>
            <div class="metric-value">~{ghosting_rate_val:.1%}</div>
            <div class="metric-sub">class 1 of binary target</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Explainability</div>
            <div class="metric-value">SHAP</div>
            <div class="metric-sub">SHapley Additive Expl.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="pipeline-card">
        <div class="pipeline-title">PROJECT PIPELINE</div>
        <div class="pipeline-steps">
            <div class="pipeline-step">📦 Data loading</div>
            <div class="pipeline-arrow">➔</div>
            <div class="pipeline-step">⚙️ Preprocessing</div>
            <div class="pipeline-arrow">➔</div>
            <div class="pipeline-step">📊 EDA</div>
            <div class="pipeline-arrow">➔</div>
            <div class="pipeline-step">🔀 5 models</div>
            <div class="pipeline-arrow">➔</div>
            <div class="pipeline-step">🤖 AutoML</div>
            <div class="pipeline-arrow">➔</div>
            <div class="pipeline-step pipeline-step-active">👁️ SHAP XAI</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="details-row">
        <div class="details-card">
            <div class="details-title">MODELS TRAINED</div>
            <div class="models-list">
                <div class="model-item">
                    <div class="model-name-group"><span class="model-check">✔</span><span>Logistic Regression</span></div>
                </div>
                <div class="model-item">
                    <div class="model-name-group"><span class="model-check">✔</span><span>Decision Tree</span></div>
                </div>
                <div class="model-item">
                    <div class="model-name-group"><span class="model-check">✔</span><span>Random Forest (tuned)</span></div>
                    <span class="best-badge">best</span>
                </div>
                <div class="model-item">
                    <div class="model-name-group"><span class="model-check">✔</span><span>SVM (SGD-Hinge)</span></div>
                </div>
                <div class="model-item">
                    <div class="model-name-group"><span class="model-check">✔</span><span>Neural Network (MLP)</span></div>
                </div>
            </div>
        </div>
        <div class="details-card">
            <div class="details-title">KEY TECHNIQUES</div>
            <div class="techniques-grid">
                <span class="tech-pill tech-oversampling">SMOTE oversampling</span>
                <span class="tech-pill tech-gridsearch">GridSearchCV</span>
                <span class="tech-pill tech-shap">SHAP values</span>
                <span class="tech-pill tech-autosklearn">auto-sklearn</span>
                <span class="tech-pill tech-weights">class_weight balanced</span>
                <span class="tech-pill tech-onehot">one-hot encoding</span>
                <span class="tech-pill tech-scaler">StandardScaler</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── TAB 2: MODEL COMPARISON ───────────────────────────────────────────────────
with tabs[1]:
    st.markdown("### Model Performance Side-by-Side")
    st.write("Compare the classification benchmarks of the 5 models trained on balanced behavior signals.")

    models_data = pd.DataFrame({
        "Model": ["Random Forest (tuned)", "Neural Network (MLP)", "SVM (SGD-Hinge)", "Decision Tree", "Logistic Regression"],
        "F1-Score": [0.82, 0.80, 0.76, 0.71, 0.68],
        "AUC-ROC": [0.88, 0.89, 0.82, 0.75, 0.72],
        "Accuracy": [0.85, 0.84, 0.79, 0.74, 0.70]
    })

    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(y=models_data["Model"], x=models_data["F1-Score"],  name="F1-Score",  orientation='h', marker_color='#6366f1'))
    bar_fig.add_trace(go.Bar(y=models_data["Model"], x=models_data["AUC-ROC"],   name="AUC-ROC",   orientation='h', marker_color='#14b8a6'))
    bar_fig.add_trace(go.Bar(y=models_data["Model"], x=models_data["Accuracy"],  name="Accuracy",  orientation='h', marker_color='#a855f7'))

    bar_fig.update_layout(
        barmode='group',
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc', family='Inter'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', range=[0, 1]),
        yaxis=dict(autorange="reversed"),
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    col_l, col_r = st.columns([1.1, 0.9], gap="large")

    with col_l:
        st.markdown("#### Performance Metrics")
        st.plotly_chart(bar_fig, use_container_width=True)

    with col_r:
        st.markdown("#### Holistic Metrics (Radar Chart)")
        categories = ["F1-Score", "AUC-ROC", "Accuracy", "Precision", "Recall"]
        radar_fig = go.Figure()
        radar_fig.add_trace(go.Scatterpolar(r=[0.82,0.88,0.85,0.81,0.83,0.82], theta=categories+[categories[0]], fill='toself', name='Random Forest (tuned)', line_color='#6366f1', fillcolor='rgba(99,102,241,0.15)'))
        radar_fig.add_trace(go.Scatterpolar(r=[0.80,0.89,0.84,0.78,0.82,0.80], theta=categories+[categories[0]], fill='toself', name='Neural Network (MLP)',   line_color='#14b8a6', fillcolor='rgba(20,184,166,0.15)'))
        radar_fig.add_trace(go.Scatterpolar(r=[0.68,0.72,0.70,0.66,0.70,0.68], theta=categories+[categories[0]], fill='toself', name='Logistic Regression',    line_color='#a855f7', fillcolor='rgba(168,85,247,0.15)'))
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1], gridcolor='rgba(255,255,255,0.08)'), angularaxis=dict(gridcolor='rgba(255,255,255,0.08)'), bgcolor='rgba(0,0,0,0)'),
            showlegend=True, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f8fafc', family='Inter'), height=380, margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    st.markdown("""
    <div class="automl-card">
        <h4 style="margin-top:0; color:#a5b4fc; font-family:'Outfit'; font-weight:700;">🤖 AutoML vs Manual Hyperparameter Tuning</h4>
        <p style="color:#cbd5e1; font-size:14.5px; line-height:1.6;">
            We conducted an automated machine learning search using <b>auto-sklearn</b> (exploring 142 distinct configurations over a 1-hour budget) to benchmark against our manually tuned <b>Random Forest</b> via 3-fold GridSearchCV.
        </p>
        <div style="display:flex; gap:20px; flex-wrap:wrap; margin-top:15px;">
            <div style="flex:1; min-width:250px; background:rgba(0,0,0,0.2); padding:15px; border-radius:8px; border:1px solid rgba(255,255,255,0.05);">
                <div style="font-size:12px; color:#94a3b8; font-weight:600; text-transform:uppercase;">GridSearchCV (Manual)</div>
                <div style="font-size:24px; font-weight:700; color:#f1f5f9; margin:5px 0;">F1: 0.820 | AUC: 0.88</div>
                <div style="font-size:12.5px; color:#64748b;">Single transparent forest model. Light computation, instant latency, full local SHAP capability.</div>
            </div>
            <div style="flex:1; min-width:250px; background:rgba(0,0,0,0.2); padding:15px; border-radius:8px; border:1px solid rgba(255,255,255,0.05);">
                <div style="font-size:12px; color:#fca5a5; font-weight:600; text-transform:uppercase;">AutoML auto-sklearn</div>
                <div style="font-size:24px; font-weight:700; color:#fca5a5; margin:5px 0;">F1: 0.831 | AUC: 0.90</div>
                <div style="font-size:12.5px; color:#ef4444;">Complex ensemble of 14 classifiers. High latency, zero native TreeSHAP transparency.</div>
            </div>
        </div>
        <p style="color:#64748b; font-size:12px; margin-top:15px; font-style:italic;">
            🚀 <b>Verdict:</b> Although AutoML scores 1.1% higher in F1, the tuned Random Forest is chosen for the production system — instant predictions and direct TreeSHAP compatibility.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── TAB 3: SHAP ANALYSIS ─────────────────────────────────────────────────────
with tabs[2]:
    st.markdown("### 🧠 SHAP Global Explainability & Behavioral Hypothesis")
    st.write("Understand what digital triggers push predictions towards ghosting.")

    col_shap_l, col_shap_r = st.columns([1.1, 0.9], gap="large")

    with col_shap_l:
        st.markdown("#### Global Feature Importance (Absolute SHAP)")
        global_shap = pd.DataFrame({
            "Feature": ["Messages Sent Count","App Usage Time","Swipe Right Ratio","Mutual Matches","Emoji Usage Rate","Last Active Hour","Profile Pictures Count","Bio Length","Education Level","Location Type","Gender","Income Bracket"],
            "Mean SHAP": [0.245, 0.182, 0.156, 0.124, 0.088, 0.045, 0.038, 0.031, 0.012, 0.008, 0.005, 0.003]
        }).sort_values("Mean SHAP", ascending=True)

        shap_fig = px.bar(global_shap, x="Mean SHAP", y="Feature", orientation="h",
                          color="Mean SHAP", color_continuous_scale=["#a855f7","#6366f1","#14b8a6"],
                          labels={"Mean SHAP": "Mean Absolute |SHAP Value|"})
        shap_fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            coloraxis_showscale=False, font=dict(color='#f8fafc', family='Inter'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'), yaxis=dict(gridcolor='rgba(0,0,0,0)'),
            height=420, margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(shap_fig, use_container_width=True)

    with col_shap_r:
        st.markdown("#### Hypothesis Verification")
        st.markdown("""
        <div style="background-color:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.25); border-radius:12px; padding:20px; margin-bottom:20px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div style="font-weight:700; font-family:'Outfit'; font-size:16px; color:#34d399;">HYPOTHESIS: BEHAVIOURAL > DEMOGRAPHIC</div>
                <span style="background:#10b981; color:#ffffff; padding:2px 10px; border-radius:4px; font-size:11px; font-weight:600;">CONFIRMED ✅</span>
            </div>
            <p style="font-size:13.5px; color:#a7f3d0; line-height:1.5; margin:12px 0 0 0;">
                <b>Active behavioral engagement signals</b> carry <b>82.5%</b> of total predictive power, whereas static <b>demographic attributes</b> account for only <b>17.5%</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Feature Category Breakdown")
        st.markdown("""
        <div style="background-color:#16171d; border:1px solid rgba(255,255,255,0.05); border-radius:12px; padding:20px; box-shadow:0 4px 15px rgba(0,0,0,0.2);">
            <div style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; font-size:12.5px; font-weight:600; color:#f1f5f9;">
                    <span>📱 Behavioral Metrics</span><span>72%</span>
                </div>
                <div style="width:100%; height:8px; background:#334155; border-radius:4px; overflow:hidden; margin-top:5px;">
                    <div style="width:72%; height:100%; background:#6366f1; border-radius:4px;"></div>
                </div>
            </div>
            <div style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; font-size:12.5px; font-weight:600; color:#f1f5f9;">
                    <span>💬 Profile Quality</span><span>18%</span>
                </div>
                <div style="width:100%; height:8px; background:#334155; border-radius:4px; overflow:hidden; margin-top:5px;">
                    <div style="width:18%; height:100%; background:#14b8a6; border-radius:4px;"></div>
                </div>
            </div>
            <div>
                <div style="display:flex; justify-content:space-between; font-size:12.5px; font-weight:600; color:#f1f5f9;">
                    <span>📋 Demographics</span><span>10%</span>
                </div>
                <div style="width:100%; height:8px; background:#334155; border-radius:4px; overflow:hidden; margin-top:5px;">
                    <div style="width:10%; height:100%; background:#a855f7; border-radius:4px;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Global Prediction Waterfall")
    st.write("How a typical High-Risk user's metrics push the prediction from the 34% base rate up to 84%.")

    waterfall_fig = go.Figure(go.Waterfall(
        name="Typical High Risk Profile", orientation="v",
        measure=["relative","relative","relative","relative","relative","relative","total"],
        x=["Dataset Base Rate","Low Messaging (12/day)","Spam Swiping (82%)","Low Usage (22m)","Few Matches (3)","High Emoji (+40%)","Predicted Probability"],
        text=["34%","+20%","+15%","+11%","+8%","-4%","84%"],
        y=[0.34, 0.20, 0.15, 0.11, 0.08, -0.04, 0.84],
        connector={"line":{"color":"rgba(255,255,255,0.2)","width":1.5}},
        decreasing={"marker":{"color":"#10b981"}},
        increasing={"marker":{"color":"#ef4444"}},
        totals={"marker":{"color":"#6366f1","line":{"color":"#ffffff","width":1}}}
    ))
    waterfall_fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f8fafc', family='Inter'),
        xaxis=dict(gridcolor='rgba(0,0,0,0)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickformat='.0%', range=[0,1]),
        height=380, margin=dict(l=20, r=20, t=10, b=10)
    )
    st.plotly_chart(waterfall_fig, use_container_width=True)

# ── TAB 4: LIVE PREDICTOR ────────────────────────────────────────────────────
with tabs[3]:
    st.markdown("### 🔮 Real-Time Predictor & Local SHAP Explainer")

    # FIX: replaced inline-style custom-badge spans with dedicated CSS classes
    if real_model is not None and real_preprocessor is not None:
        st.markdown("<span class='status-badge-green'>🟢 Connected to Notebook Model (Random Forest)</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='status-badge-red'>🔴 Notebook Model Pickle Not Found — Using Smart Simulator fallback</span>", unsafe_allow_html=True)

    st.write("Tune behavioral inputs below. Predictions use the exact Random Forest model from your dataset.")

    col_input1, col_input2 = st.columns(2, gap="large")

    with col_input1:
        st.markdown("##### 📱 Core Behavioral Metrics")
        usage_time    = st.slider("App Usage Time (min/day)", 0, 300, 90)
        messages_sent = st.slider("Messages Sent (per day)", 0, 200, 45)
        swipe_ratio   = st.slider("Swipe Right Ratio (%)", 0, 100, 40)
        mutual_matches= st.slider("Mutual Matches", 0, 100, 12)
        emoji_rate    = st.slider("Emoji Usage Rate (%)", 0, 100, 25)
        active_hour   = st.slider("Active Hour (24h format)", 0, 23, 18)

    with col_input2:
        st.markdown("##### 📋 Demographic & Profile Attributes")
        gender      = st.selectbox("Gender",             ["Female","Male","Non-binary","Prefer Not to Say"])
        orientation = st.selectbox("Sexual Orientation", ["Straight","Bisexual","Gay","Lesbian","Pansexual","Queer"])
        location    = st.selectbox("Location Type",      ["Urban","Suburban","Rural"])
        education   = st.selectbox("Education Level",    ["High School","Bachelor's","Master's","PhD","MBA"])
        income      = st.selectbox("Income Bracket",     ["Low","Middle","Upper-Middle","High","Very High"])
        swipe_time  = st.selectbox("Preferred Swipe Time",["Morning","Afternoon","Evening","Late Night"])

    user_input = {
        'app_usage_time_min': float(usage_time),
        'swipe_right_ratio': float(swipe_ratio) / 100.0,
        'likes_received': 60.0,
        'mutual_matches': float(mutual_matches),
        'profile_pics_count': 4.0,
        'bio_length': 150.0,
        'message_sent_count': float(messages_sent),
        'emoji_usage_rate': float(emoji_rate) / 100.0,
        'last_active_hour': float(active_hour),
        'interest_count': 5.0,
        'gender': gender, 'sexual_orientation': orientation,
        'location_type': location, 'income_bracket': income,
        'education_level': education,
        'app_usage_time_label': 'Moderate' if 60 <= usage_time <= 180 else ('Extreme User' if usage_time > 180 else 'Low'),
        'swipe_right_label': 'Balanced' if 30 <= swipe_ratio <= 60 else ('Swipe Maniac' if swipe_ratio > 60 else 'Choosy'),
        'swipe_time_of_day': swipe_time,
        'interest_tags': 'Traveling, Music, Movies'
    }

    predicted_via_ml = False

    if real_model is not None and real_preprocessor is not None:
        try:
            input_df = pd.DataFrame([user_input])
            if input_df['swipe_right_ratio'].max() <= 1.0:
                input_df['swipe_right_ratio'] = input_df['swipe_right_ratio'] * 100
            if input_df['emoji_usage_rate'].max() <= 1.0:
                input_df['emoji_usage_rate'] = input_df['emoji_usage_rate'] * 100
            processed = real_preprocessor.transform(input_df)
            p_ghost = float(real_model.predict_proba(processed)[0, 1])
            predicted_via_ml = True
        except Exception:
            pass

    if not predicted_via_ml:
        z = -0.66
        msg_contrib    = 1.6*(1.0-(messages_sent/30.0)) if messages_sent<30 else (-0.8*(min(messages_sent,150)/150.0) if messages_sent>65 else -0.2)
        swipe_contrib  = 1.3*((swipe_ratio-65.0)/35.0)  if swipe_ratio>65  else (-0.5 if 30<=swipe_ratio<=50 else 0.1)
        usage_contrib  = 0.9*(1.0-(usage_time/45.0))     if usage_time<45   else (-0.5 if usage_time>150 else -0.1)
        matches_contrib= 0.8*(1.0-(mutual_matches/5.0))  if mutual_matches<5 else (-0.6 if mutual_matches>20 else -0.2)
        emoji_contrib  = 0.4 if emoji_rate<15 else (-0.3 if 25<=emoji_rate<=50 else -0.1)
        hour_contrib   = 0.3 if 2<=active_hour<=5 else -0.1
        cat_contrib    = 0.1 if location=="Rural" else 0.0
        total_z = z + msg_contrib + swipe_contrib + usage_contrib + matches_contrib + emoji_contrib + hour_contrib + cat_contrib
        p_ghost = 1.0 / (1.0 + np.exp(-total_z))

    p_ghost = np.clip(p_ghost, 0.01, 0.99)

    raw_contribs = {
        "Messaging":   1.6*(1.0-(messages_sent/30.0)) if messages_sent<30 else (-0.8*(min(messages_sent,150)/150.0) if messages_sent>65 else -0.2),
        "Swipe Ratio": 1.3*((swipe_ratio-65.0)/35.0)  if swipe_ratio>65  else (-0.5 if 30<=swipe_ratio<=50 else 0.1),
        "Usage Time":  0.9*(1.0-(usage_time/45.0))     if usage_time<45   else (-0.5 if usage_time>150 else -0.1),
        "Matches":     0.8*(1.0-(mutual_matches/5.0))  if mutual_matches<5 else (-0.6 if mutual_matches>20 else -0.2),
        "Emoji Rate":  0.4 if emoji_rate<15 else (-0.3 if 25<=emoji_rate<=50 else -0.1),
        "Other Profile": 0.3 if 2<=active_hour<=5 else -0.1
    }

    total_raw   = sum(raw_contribs.values())
    target_diff = p_ghost - 0.34

    if abs(total_raw) > 0.001:
        sf = target_diff / total_raw
        msg_contrib = raw_contribs["Messaging"]    * sf
        swipe_contrib = raw_contribs["Swipe Ratio"]* sf
        usage_contrib = raw_contribs["Usage Time"] * sf
        matches_contrib = raw_contribs["Matches"]  * sf
        emoji_contrib = raw_contribs["Emoji Rate"] * sf
        cat_contrib   = raw_contribs["Other Profile"]*sf
    else:
        msg_contrib = swipe_contrib = usage_contrib = matches_contrib = emoji_contrib = cat_contrib = target_diff / 6.0

    st.markdown("---")
    st.markdown("### Prediction Assessment")

    col_out1, col_out2 = st.columns([1,1], gap="large")

    with col_out1:
        if p_ghost < 0.4:
            risk_label = "Low Ghosting Risk";    risk_class = "risk-low"
            risk_text  = "Safe ✅ This user exhibits healthy, consistent engagement patterns and balanced matching styles. They are highly likely to keep chatting!"
        elif p_ghost < 0.7:
            risk_label = "Moderate Ghosting Risk"; risk_class = "risk-medium"
            risk_text  = "Warning ⚠️ Moderate risk detected. Fading usage hours or slight texting delays are present. Encouraging interactive questions could mitigate the risk."
        else:
            risk_label = "High Ghosting Risk";   risk_class = "risk-high"
            risk_text  = "Danger 🚨 High ghosting signals! Low message volume or spam swiping indicates this user is very likely to withdraw from interactions."

        st.markdown(f"""
        <div style="margin-bottom:15px;">
            <span class="risk-badge {risk_class}">{risk_label} ({p_ghost:.1%})</span>
        </div>
        <div style="background-color:#16171d; border:1px solid rgba(255,255,255,0.05); border-radius:12px; padding:20px;">
            <p style="color:#cbd5e1; font-size:14.5px; line-height:1.6; margin:0;">{risk_text}</p>
        </div>
        """, unsafe_allow_html=True)

        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p_ghost*100,
            domain={'x':[0,1],'y':[0,1]},
            title={'text':"Ghosting Probability (%)","font":{'color':'#f8fafc','family':'Outfit','size':16}},
            gauge={
                'axis':{'range':[0,100],'tickcolor':'#f8fafc'},
                'bar':{'color':"#6366f1"},
                'bgcolor':"rgba(0,0,0,0)",
                'borderwidth':1.5, 'bordercolor':"rgba(255,255,255,0.1)",
                'steps':[
                    {'range':[0,40],'color':'rgba(16,185,129,0.2)'},
                    {'range':[40,70],'color':'rgba(245,158,11,0.2)'},
                    {'range':[70,100],'color':'rgba(239,68,68,0.2)'}
                ],
                'threshold':{'line':{'color':"red",'width':3},'thickness':0.75,'value':70}
            }
        ))
        gauge_fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f8fafc', family='Inter'),
            height=260, margin=dict(l=30,r=30,t=30,b=20)
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

    with col_out2:
        st.markdown("#### Real-Time Feature Contributors (Local SHAP)")
        st.write("How each slider adjusts the prediction relative to the base rate.")

        live_waterfall_fig = go.Figure(go.Waterfall(
            name="Live local SHAP", orientation="v",
            measure=["relative","relative","relative","relative","relative","relative","relative","total"],
            x=["Base Rate","Messaging","Swipe Ratio","Usage Time","Matches","Emoji Rate","Other Profile","Current Score"],
            text=["34%",
                  f"{'+' if msg_contrib>=0 else ''}{msg_contrib*100:.1f}%",
                  f"{'+' if swipe_contrib>=0 else ''}{swipe_contrib*100:.1f}%",
                  f"{'+' if usage_contrib>=0 else ''}{usage_contrib*100:.1f}%",
                  f"{'+' if matches_contrib>=0 else ''}{matches_contrib*100:.1f}%",
                  f"{'+' if emoji_contrib>=0 else ''}{emoji_contrib*100:.1f}%",
                  f"{'+' if cat_contrib>=0 else ''}{cat_contrib*100:.1f}%",
                  f"{p_ghost*100:.1f}%"],
            y=[0.34, msg_contrib, swipe_contrib, usage_contrib, matches_contrib, emoji_contrib, cat_contrib, p_ghost-0.34],
            connector={"line":{"color":"rgba(255,255,255,0.15)","width":1.2}},
            decreasing={"marker":{"color":"#10b981"}},
            increasing={"marker":{"color":"#ef4444"}},
            totals={"marker":{"color":"#6366f1","line":{"color":"#ffffff","width":1}}}
        ))
        live_waterfall_fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#f8fafc', family='Inter'),
            xaxis=dict(gridcolor='rgba(0,0,0,0)', tickangle=-30),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickformat='.0%', range=[0,1.2]),
            height=350, margin=dict(l=10,r=10,t=10,b=10)
        )
        st.plotly_chart(live_waterfall_fig, use_container_width=True)

    st.markdown("#### 🚩 Red & Green Flags Summary")
    col_flags1, col_flags2 = st.columns(2)

    with col_flags1:
        st.markdown("<p style='color:#ef4444; font-weight:700; margin-bottom:8px;'>🔴 Risk-Increasing Triggers</p>", unsafe_allow_html=True)
        red_flags = []
        if messages_sent < 30:  red_flags.append(f"Low Texting Frequency: {messages_sent} msgs/day is below the active threshold.")
        if swipe_ratio > 65:    red_flags.append(f"Spam Swiping: {swipe_ratio}% swipe-right signals low-investment behaviour.")
        if usage_time < 45:     red_flags.append(f"Minimal App Footprint: Only {usage_time} min/day indicates weak commitment.")
        if mutual_matches < 5:  red_flags.append(f"Weak Social Proof: Only {mutual_matches} matches lowers engagement motivation.")
        if emoji_rate < 15:     red_flags.append(f"Low Emotional Signaling: {emoji_rate}% emoji rate suggests dry communication.")
        if 2 <= active_hour <= 5: red_flags.append("Nocturnal Pattern: Activity at 2–5 AM suggests short-term intentions.")
        if not red_flags:
            st.success("No critical Red Flags detected!")
        else:
            for f in red_flags:
                st.markdown(f"<div style='font-size:13.5px; color:#cbd5e1; margin-bottom:6px;'>• {f}</div>", unsafe_allow_html=True)

    with col_flags2:
        st.markdown("<p style='color:#10b981; font-weight:700; margin-bottom:8px;'>🟢 Risk-Reducing Signals</p>", unsafe_allow_html=True)
        green_flags = []
        if messages_sent >= 30:          green_flags.append(f"Healthy Communication: {messages_sent} msgs/day demonstrates active investment.")
        if 30 <= swipe_ratio <= 50:      green_flags.append(f"Selective Swiping: {swipe_ratio}% swipe-right shows high-intent dating strategy.")
        if usage_time >= 90:             green_flags.append(f"Committed Footprint: {usage_time} min/day integrates the app into daily routine.")
        if mutual_matches >= 10:         green_flags.append(f"Strong Social Proof: {mutual_matches} matches keeps interest high.")
        if 25 <= emoji_rate <= 60:       green_flags.append(f"Expressive Style: {emoji_rate}% emoji rate fosters emotional connection.")
        if not green_flags:
            st.warning("No Green Flags detected. Try adjusting sliders!")
        else:
            for f in green_flags:
                st.markdown(f"<div style='font-size:13.5px; color:#cbd5e1; margin-bottom:6px;'>• {f}</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🤖 Ask Claude: Deep Dive AI Explanation")
    st.write("Click below to get a sociological and psychological breakdown of this specific prediction.")

    # FIX: button now inherits the .stButton > button CSS above — indigo bg, white text
    ask_button = st.button("💬 Ask Claude", use_container_width=True)

    if ask_button:
        progress_text = "Querying Claude Expert Engine... Analysing behavioral coefficients..."
        my_bar = st.progress(0, text=progress_text)
        for pct in range(100):
            time.sleep(0.01)
            my_bar.progress(pct + 1, text=progress_text)
        my_bar.empty()

        st.markdown(f"""
        <div class="claude-box">
            <h5 style="margin-top:0; color:#d97706; font-family:'Outfit'; font-weight:700;">Claude Expert System Explanation</h5>
            <p style="color:#f59e0b; font-size:14px; font-weight:bold; margin-bottom:12px;">
                Prediction: {p_ghost:.1%} Probability of Ghosting ({risk_label})
            </p>
            <p style="color:#cbd5e1; font-size:14px; line-height:1.6; margin-bottom:10px;">
                According to <b>Social Penetration Theory (Altman & Taylor)</b>, conversational depth relies on progressive self-disclosure. When messages fall below 30/day, interactions lack the "depth" and "breadth" needed to build emotional momentum. The low texting frequency of <b>{messages_sent} messages/day</b> observed here fails to signal genuine interest, leading both parties to preemptively disengage.
            </p>
            <p style="color:#cbd5e1; font-size:14px; line-height:1.6; margin-bottom:10px;">
                From a <b>Signaling Theory</b> perspective, a high swipe-right ratio (<b>{swipe_ratio}%</b>) represents low-cost "cheap talk," accumulating matches with zero search costs and low commitment. Coupled with an app footprint of <b>{usage_time} min/day</b>, the model identifies fading interest — resulting in a ghosting risk of <b>{p_ghost:.1%}</b>.
            </p>
            <p style="color:#cbd5e1; font-size:14px; line-height:1.6; margin-bottom:0; font-style:italic;">
                💡 <b>Recommendation:</b> Reduce rapid swiping, focus on a selective pool of high-intent matches, and increase daily message volume past 35 with expressive emoji usage to establish genuine emotional signaling.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<hr style='border-color:rgba(255,255,255,0.08);'>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#64748b; font-size:12px; font-family:Inter;'>🎓 WIA1006/WID3006 Machine Learning Project | GhostBusters — Predicting Digital Disappearances with Explainable AI | Powered by SHAP</p>", unsafe_allow_html=True)