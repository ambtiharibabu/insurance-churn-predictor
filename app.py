# ── Insurance Policy Churn Predictor — Streamlit Dashboard ───────────────────
# Allstate Brand Theme: Navy #003087 | Red #C8102E | White #FFFFFF
# Pages: Churn Overview | Risk Segments | SHAP Insights

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import os

# ── CONFIG ────────────────────────────────────────────────────────────────────
HIGH_RISK   = 0.65
MED_RISK    = 0.40
DATA_PATH   = "data/policyholders.csv"
SCORED_PATH = "data/churn_scored.csv"
SHAP_BAR    = "charts/shap_bar.png"
SHAP_SUM    = "charts/shap_summary.png"
ROC_PATH    = "charts/roc_curve.png"

# ── ALLSTATE BRAND COLORS ─────────────────────────────────────────────────────
NAVY    = "#003087"
RED     = "#C8102E"
LIGHT   = "#E8EDF5"
GRAY    = "#6B7280"
WHITE   = "#FFFFFF"
RED_LIGHT = "#FDECEA"

# ── MATPLOTLIB GLOBAL THEME ───────────────────────────────────────────────────
mpl.rcParams.update({
    'figure.facecolor' : WHITE,
    'axes.facecolor'   : LIGHT,
    'axes.edgecolor'   : NAVY,
    'axes.labelcolor'  : NAVY,
    'axes.titlecolor'  : NAVY,
    'xtick.color'      : NAVY,
    'ytick.color'      : NAVY,
    'grid.color'       : WHITE,
    'grid.linewidth'   : 0.8,
    'axes.grid'        : True,
    'font.family'      : 'DejaVu Sans',
    'axes.titlesize'   : 12,
    'axes.titleweight' : 'bold',
    'axes.labelsize'   : 10,
})

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Allstate Churn Predictor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── GLOBAL CSS ────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&family=Merriweather:wght@700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Source Sans 3', sans-serif;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: {NAVY} !important;
}}
[data-testid="stSidebar"] * {{
    color: {WHITE} !important;
}}
[data-testid="stSidebar"] .stRadio label {{
    color: {WHITE} !important;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.3px;
}}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {{
    color: #A8C4E8 !important;
}}

/* Main background */
.main .block-container {{
    background: #F7F9FC;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}}

/* Page header banner */
.page-banner {{
    background: linear-gradient(135deg, {NAVY} 0%, #00205C 100%);
    border-left: 6px solid {RED};
    border-radius: 6px;
    padding: 18px 24px;
    margin-bottom: 24px;
}}
.page-banner h1 {{
    color: {WHITE};
    font-family: 'Merriweather', serif;
    font-size: 22px;
    margin: 0 0 4px 0;
}}
.page-banner p {{
    color: #A8C4E8;
    font-size: 13px;
    margin: 0;
}}

/* KPI cards */
.kpi-row {{
    display: flex;
    gap: 16px;
    margin-bottom: 24px;
}}
.kpi-card {{
    flex: 1;
    background: {WHITE};
    border: 1px solid #DCE4F0;
    border-top: 4px solid {NAVY};
    border-radius: 6px;
    padding: 16px 20px;
    box-shadow: 0 2px 6px rgba(0,48,135,0.07);
}}
.kpi-card.red-accent {{
    border-top-color: {RED};
}}
.kpi-label {{
    font-size: 11px;
    font-weight: 700;
    color: {GRAY};
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 6px;
}}
.kpi-value {{
    font-size: 28px;
    font-weight: 700;
    color: {NAVY};
    line-height: 1;
}}
.kpi-value.red {{
    color: {RED};
}}
.kpi-sub {{
    font-size: 11px;
    color: {GRAY};
    margin-top: 4px;
}}

/* Section headers */
.section-header {{
    font-size: 14px;
    font-weight: 700;
    color: {NAVY};
    text-transform: uppercase;
    letter-spacing: 0.6px;
    border-bottom: 2px solid {RED};
    padding-bottom: 6px;
    margin: 24px 0 16px 0;
}}

/* Segment badge */
.badge-high   {{ background:{RED};   color:{WHITE}; padding:2px 10px; border-radius:12px; font-size:11px; font-weight:700; }}
.badge-medium {{ background:#E67E22; color:{WHITE}; padding:2px 10px; border-radius:12px; font-size:11px; font-weight:700; }}
.badge-low    {{ background:{NAVY};  color:{WHITE}; padding:2px 10px; border-radius:12px; font-size:11px; font-weight:700; }}

/* Insight bullets */
.insight-card {{
    background: {WHITE};
    border: 1px solid #DCE4F0;
    border-left: 5px solid {RED};
    border-radius: 4px;
    padding: 14px 18px;
    margin-bottom: 12px;
}}
.insight-number {{
    font-size: 11px;
    font-weight: 700;
    color: {RED};
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
.insight-title {{
    font-size: 15px;
    font-weight: 700;
    color: {NAVY};
    margin: 2px 0;
}}
.insight-body {{
    font-size: 13px;
    color: #374151;
    line-height: 1.5;
}}

/* Model info bar */
.model-bar {{
    background: {NAVY};
    color: {WHITE};
    border-radius: 4px;
    padding: 10px 18px;
    font-size: 13px;
    display: flex;
    gap: 32px;
    margin-top: 20px;
}}
.model-bar span {{ font-weight: 700; color: #A8C4E8; }}

/* Streamlit default overrides */
div[data-testid="stMetric"] {{
    background: {WHITE};
    border: 1px solid #DCE4F0;
    border-radius: 6px;
    padding: 12px 16px;
}}
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    raw    = pd.read_csv(DATA_PATH)
    scored = pd.read_csv(SCORED_PATH)
    # Ensure segment column exists
    if 'segment' not in scored.columns:
        def seg(p):
            if p >= HIGH_RISK:  return 'High Risk'
            elif p >= MED_RISK: return 'Medium Risk'
            else:               return 'Low Risk'
        scored['segment'] = scored['churn_probability'].apply(seg)
    # Ensure premium display column
    prem_col = 'annual_premium_display' if 'annual_premium_display' in scored.columns else 'annual_premium'
    scored['_premium'] = scored[prem_col]
    return raw, scored

raw, scored = load_data()

high_df         = scored[scored['segment'] == 'High Risk']
total_policies  = len(raw)
churn_rate      = raw['churn'].mean() * 100
high_count      = len(high_df)
premium_at_risk = high_df['_premium'].sum()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding: 16px 0 24px 0;'>
        <div style='font-size:32px;'>🛡️</div>
        <div style='font-family:Merriweather,serif; font-size:16px;
                    font-weight:700; color:{WHITE}; margin-top:8px;'>
            Allstate Analytics
        </div>
        <div style='font-size:11px; color:#A8C4E8; margin-top:4px;'>
            Policy Churn Intelligence
        </div>
    </div>
    <hr style='border-color:#1A4A8A; margin-bottom:20px;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊  Churn Overview", "🎯  Risk Segments", "🧠  SHAP Insights"],
        label_visibility="collapsed"
    )

    st.markdown(f"""
    <hr style='border-color:#1A4A8A; margin-top:24px;'>
    <div style='font-size:11px; color:#A8C4E8; padding:8px 0;'>
        <b style='color:{WHITE};'>Model:</b> Random Forest<br>
        <b style='color:{WHITE};'>Dataset:</b> {total_policies:,} policies<br>
        <b style='color:{WHITE};'>Test Set:</b> {len(scored):,} records<br>
        <b style='color:{WHITE};'>OPT:</b> July 2026
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — CHURN OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if "Overview" in page:

    st.markdown(f"""
    <div class="page-banner">
        <h1>🛡️ Churn Overview Dashboard</h1>
        <p>Auto policy non-renewal risk analysis — Synthetic dataset · Random Forest · SHAP explainability</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI Cards
    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-label">Total Policies</div>
            <div class="kpi-value">{total_policies:,}</div>
            <div class="kpi-sub">Active auto policies</div>
        </div>
        <div class="kpi-card red-accent">
            <div class="kpi-label">Overall Churn Rate</div>
            <div class="kpi-value red">{churn_rate:.1f}%</div>
            <div class="kpi-sub">Non-renewal rate</div>
        </div>
        <div class="kpi-card red-accent">
            <div class="kpi-label">High Risk Policies</div>
            <div class="kpi-value red">{high_count:,}</div>
            <div class="kpi-sub">Probability ≥ {HIGH_RISK}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Premium at Risk</div>
            <div class="kpi-value">${premium_at_risk:,.0f}</div>
            <div class="kpi-sub">Annual exposure — High Risk segment</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Churn Rate by Coverage Type</div>',
                    unsafe_allow_html=True)
        cov = raw.groupby('coverage_type')['churn'].mean().sort_values()
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        bars = ax.bar(cov.index, cov.values, color=NAVY, edgecolor=WHITE, linewidth=0.8, width=0.55)
        ax.bar_label(bars, fmt='%.2f', padding=3, color=NAVY, fontsize=9, fontweight='bold')
        ax.set_ylabel('Churn Rate'); ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=15)
        ax.set_ylim(0, cov.values.max() * 1.25)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="section-header">Churn Rate by Credit Score Band</div>',
                    unsafe_allow_html=True)
        order = ['Poor','Fair','Good','Excellent']
        cs    = raw.groupby('credit_score_band')['churn'].mean().reindex(order)
        colors = [RED if v == cs.max() else NAVY for v in cs.values]
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        bars2 = ax.bar(cs.index, cs.values, color=colors, edgecolor=WHITE, linewidth=0.8, width=0.55)
        ax.bar_label(bars2, fmt='%.2f', padding=3, color=NAVY, fontsize=9, fontweight='bold')
        ax.set_ylabel('Churn Rate'); ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=15)
        ax.set_ylim(0, cs.values.max() * 1.25)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # Late payment chart full width
    st.markdown('<div class="section-header">Churn Rate by Late Payment Count</div>',
                unsafe_allow_html=True)
    pay = raw.groupby('payment_late_count')['churn'].mean()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    bar_colors = [RED if i >= 3 else NAVY for i in pay.index]
    bars3 = ax.bar(pay.index.astype(str), pay.values, color=bar_colors,
                   edgecolor=WHITE, linewidth=0.8, width=0.55)
    ax.bar_label(bars3, fmt='%.2f', padding=3, color=NAVY, fontsize=9, fontweight='bold')
    ax.axvline(2.5, color=RED, linestyle='--', linewidth=1.5, alpha=0.7, label='High-risk threshold (≥3 late)')
    ax.set_ylabel('Churn Rate'); ax.set_xlabel('Number of Late Payments')
    ax.set_ylim(0, pay.values.max() * 1.3)
    ax.legend(fontsize=9); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — RISK SEGMENTS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Segments" in page:

    st.markdown(f"""
    <div class="page-banner">
        <h1>🎯 Risk Segment Explorer</h1>
        <p>Scored test set · {len(scored):,} policies · Segmented by churn probability threshold</p>
    </div>
    """, unsafe_allow_html=True)

    # Segment KPIs
    seg_counts = scored['segment'].value_counts()
    c1, c2, c3 = st.columns(3)
    for col, seg, accent in zip([c1, c2, c3],
                                  ['High Risk','Medium Risk','Low Risk'],
                                  [RED, '#E67E22', NAVY]):
        cnt = seg_counts.get(seg, 0)
        pct = cnt / len(scored) * 100
        col.markdown(f"""
        <div class="kpi-card" style="border-top-color:{accent};">
            <div class="kpi-label">{seg}</div>
            <div class="kpi-value" style="color:{accent};">{cnt:,}</div>
            <div class="kpi-sub">{pct:.1f}% of test set</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div style="margin-top:8px;"></div>', unsafe_allow_html=True)

    # Filter + table
    st.markdown('<div class="section-header">Policy-Level Risk Table</div>',
                unsafe_allow_html=True)
    filter_seg = st.selectbox("Filter by Segment",
                               ["All Segments", "High Risk", "Medium Risk", "Low Risk"],
                               label_visibility="collapsed")

    display_df = scored if filter_seg == "All Segments" \
                 else scored[scored['segment'] == filter_seg]

    show_cols = ['policy_id','churn_probability','segment','churn_actual','_premium']
    col_rename = {'_premium': 'annual_premium', 'churn_actual': 'actual_churn'}
    table_df = display_df[show_cols].rename(columns=col_rename).copy()
    table_df['churn_probability'] = table_df['churn_probability'].round(4)
    table_df['annual_premium']    = table_df['annual_premium'].round(2)
    table_df = table_df.reset_index(drop=True)

    st.dataframe(
        table_df.style
            .format({'churn_probability': '{:.4f}', 'annual_premium': '${:,.2f}'})
            .applymap(lambda v: f'color:{RED}; font-weight:bold'
                      if v == 'High Risk' else (
                      f'color:#E67E22; font-weight:bold' if v == 'Medium Risk' else ''),
                      subset=['segment']),
        use_container_width=True, height=320
    )

    csv_out = display_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        f"⬇  Export {filter_seg} as CSV",
        data=csv_out,
        file_name=f"allstate_churn_{filter_seg.replace(' ','_').lower()}.csv",
        mime='text/csv'
    )

    # Histogram
    st.markdown('<div class="section-header">Churn Probability Distribution</div>',
                unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    seg_styles = {
        'High Risk'   : (RED,     'High Risk (≥0.65)'),
        'Medium Risk' : ('#E67E22','Medium Risk (0.40–0.64)'),
        'Low Risk'    : (NAVY,    'Low Risk (<0.40)'),
    }
    for seg_name, (color, label) in seg_styles.items():
        subset = scored[scored['segment'] == seg_name]['churn_probability']
        ax.hist(subset, bins=22, alpha=0.75, label=label,
                color=color, edgecolor=WHITE, linewidth=0.5)
    ax.axvline(HIGH_RISK, color=RED,   linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axvline(MED_RISK,  color=NAVY,  linestyle='--', linewidth=1.5, alpha=0.8)
    ax.set_xlabel('Churn Probability'); ax.set_ylabel('Policy Count')
    ax.set_title('Distribution of Predicted Churn Probability by Segment',
                 fontweight='bold', color=NAVY)
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — SHAP INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif "SHAP" in page:

    st.markdown(f"""
    <div class="page-banner">
        <h1>🧠 SHAP Model Explainability</h1>
        <p>Random Forest · TreeExplainer · Top 10 features · Test set: {len(scored):,} policies</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1.1, 0.9])

    with col1:
        st.markdown('<div class="section-header">Feature Importance — Mean |SHAP|</div>',
                    unsafe_allow_html=True)
        if os.path.exists(SHAP_BAR):
            st.image(SHAP_BAR, use_column_width=True)
        else:
            st.warning("Run `python insurance_churn_predictor.py` first to generate SHAP charts.")

    with col2:
        st.markdown('<div class="section-header">SHAP Beeswarm — Top 10 Drivers</div>',
                    unsafe_allow_html=True)
        if os.path.exists(SHAP_SUM):
            st.image(SHAP_SUM, use_column_width=True)
        else:
            st.warning("shap_summary.png not found — run the pipeline first.")

    st.markdown('<div class="section-header">Top 3 Churn Drivers — Business Interpretation</div>',
                unsafe_allow_html=True)

    insights = [
        (
            "Driver 01", "payment_late_count",
            "Policyholders with 3 or more late payments are the single strongest churn signal. "
            "An automated outreach trigger at the 2nd missed payment — before hitting the 3-strike "
            "threshold — is the highest-leverage retention intervention available to underwriting teams."
        ),
        (
            "Driver 02", "tenure_months",
            "Short-tenure customers (under 12 months) churn at disproportionately high rates, "
            "suggesting limited brand loyalty among newly acquired policyholders. First-year "
            "onboarding programs and loyalty incentives at the 6-month mark could materially "
            "improve early retention."
        ),
        (
            "Driver 03", "credit_score_band_Poor",
            "Poor credit correlates with financial stress and policy lapsing due to inability "
            "to maintain premium payments. Flexible installment plans or premium adjustment "
            "options for this segment may reduce involuntary churn without increasing "
            "underwriting risk exposure."
        ),
    ]

    for num, title, body in insights:
        st.markdown(f"""
        <div class="insight-card">
            <div class="insight-number">{num}</div>
            <div class="insight-title">{title}</div>
            <div class="insight-body">{body}</div>
        </div>
        """, unsafe_allow_html=True)

    # ROC curve
    st.markdown('<div class="section-header">Model Performance — ROC Curve</div>',
                unsafe_allow_html=True)
    if os.path.exists(ROC_PATH):
        st.image(ROC_PATH, use_column_width=True)

    st.markdown(f"""
    <div style="background:{NAVY}; color:{WHITE}; border-radius:4px;
                padding:12px 20px; font-size:13px; margin-top:16px;
                display:flex; gap:32px; flex-wrap:wrap;">
        <div><span style="color:#A8C4E8; font-weight:700;">Model</span>&nbsp;&nbsp;Random Forest (GridSearchCV)</div>
        <div><span style="color:#A8C4E8; font-weight:700;">Best Params</span>&nbsp;&nbsp;max_depth=6 · n_estimators=100 · min_samples_leaf=10</div>
        <div><span style="color:#A8C4E8; font-weight:700;">RF AUC</span>&nbsp;&nbsp;0.9515</div>
        <div><span style="color:#A8C4E8; font-weight:700;">LR AUC</span>&nbsp;&nbsp;0.9203</div>
        <div><span style="color:#A8C4E8; font-weight:700;">Test Set</span>&nbsp;&nbsp;{len(scored):,} policies</div>
    </div>
    """, unsafe_allow_html=True)
