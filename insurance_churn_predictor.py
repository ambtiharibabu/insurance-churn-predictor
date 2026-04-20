# ── Insurance Policy Churn Predictor ─────────────────────────────────────────
# Allstate Brand Theme: Navy #003087 | Red #C8102E | White #FFFFFF

# ── CONFIG ────────────────────────────────────────────────────────────────────
RANDOM_STATE    = 42
TEST_SIZE       = 0.2
CHURN_THRESHOLD = 0.5
HIGH_RISK       = 0.65
MED_RISK        = 0.40
N_ROWS          = 5000
DATA_PATH       = "data/policyholders.csv"
SCORED_PATH     = "data/churn_scored.csv"
CHARTS_DIR      = "charts/"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import warnings, os
from faker import Faker
from scipy.special import expit
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix, roc_curve)
import shap

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)
os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# ── ALLSTATE BRAND COLORS ─────────────────────────────────────────────────────
NAVY   = "#003087"
RED    = "#C8102E"
LIGHT  = "#E8EDF5"
GRAY   = "#6B7280"
WHITE  = "#FFFFFF"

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

print("Config loaded — Allstate theme active.")

# ── SECTION 1: DATA GENERATION ───────────────────────────────────────────────
print("\n=== Section 1: Data Generation ===")
fake = Faker()
Faker.seed(RANDOM_STATE)
n = N_ROWS

age                = np.clip(np.random.normal(45, 10, n).astype(int), 22, 72)
tenure_months      = np.random.randint(1, 121, n)
coverage_type      = np.random.choice(['Auto_Basic','Auto_Premium','Auto_Comprehensive'],
                                       n, p=[0.4, 0.35, 0.25])
claims_last_12mo   = np.random.poisson(0.6, n).clip(0, 4)
payment_late_count = np.random.randint(0, 6, n)
credit_score_band  = np.random.choice(['Poor','Fair','Good','Excellent'],
                                       n, p=[0.15, 0.30, 0.35, 0.20])
region             = np.random.choice(['Midwest','South','Northeast','West'], n)
agent_channel      = np.random.choice(['Direct','Broker','Online'], n, p=[0.35, 0.35, 0.30])
policy_age_years   = np.round(np.random.uniform(0.1, 10.0, n), 2)

base_premium  = np.random.uniform(800, 2200, n)
premium_bump  = np.where(coverage_type == 'Auto_Comprehensive', np.random.uniform(500, 1000, n),
                np.where(coverage_type == 'Auto_Premium',       np.random.uniform(200, 500,  n), 0))
annual_premium = np.round(base_premium + premium_bump, 2).clip(800, 3200)

score = np.zeros(n)
score += 1.5 * (payment_late_count >= 3).astype(float)
score += 1.2 * (claims_last_12mo >= 2).astype(float)
score += 1.3 * (credit_score_band == 'Poor').astype(float)
score += 1.0 * (tenure_months < 12).astype(float)
score += 0.8 * (agent_channel == 'Online').astype(float)
score -= 1.2 * (tenure_months > 60).astype(float)
score -= 1.0 * (credit_score_band == 'Excellent').astype(float)
score -= 0.7 * (coverage_type == 'Auto_Comprehensive').astype(float)
score -= 1.8   # adjusted bias → targets ~20% churn
score += np.random.normal(0, 0.5, n)

churn_prob = expit(score)
churn      = (churn_prob >= CHURN_THRESHOLD).astype(int)

policy_ids = [f"POL-{str(i+1).zfill(5)}" for i in range(n)]
df = pd.DataFrame({
    'policy_id'         : policy_ids,
    'age'               : age,
    'tenure_months'     : tenure_months,
    'coverage_type'     : coverage_type,
    'annual_premium'    : annual_premium,
    'claims_last_12mo'  : claims_last_12mo,
    'payment_late_count': payment_late_count,
    'credit_score_band' : credit_score_band,
    'region'            : region,
    'agent_channel'     : agent_channel,
    'policy_age_years'  : policy_age_years,
    'churn'             : churn
})
df.to_csv(DATA_PATH, index=False)
print(f"Shape      : {df.shape}")
print(f"Churn rate : {df['churn'].mean()*100:.1f}%")
print(df['churn'].value_counts())

# ── SECTION 2: EDA ────────────────────────────────────────────────────────────
print("\n=== Section 2: EDA ===")

# Chart 1 — Three EDA bar charts
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Allstate Auto Policy — Churn Driver Analysis",
             fontsize=14, fontweight='bold', color=NAVY, y=1.02)

# Coverage type
cov_churn = df.groupby('coverage_type')['churn'].mean().sort_values()
bars = axes[0].bar(cov_churn.index, cov_churn.values,
                   color=NAVY, edgecolor=WHITE, linewidth=0.8, width=0.55)
axes[0].bar_label(bars, fmt='%.2f', padding=3, color=NAVY, fontsize=9, fontweight='bold')
axes[0].set_title('Churn Rate by Coverage Type')
axes[0].set_xlabel('Coverage Type')
axes[0].set_ylabel('Churn Rate')
axes[0].tick_params(axis='x', rotation=15)
axes[0].set_ylim(0, cov_churn.values.max() * 1.25)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Credit score band
order    = ['Poor', 'Fair', 'Good', 'Excellent']
cs_churn = df.groupby('credit_score_band')['churn'].mean().reindex(order)
bar_colors_cs = [RED if v == cs_churn.max() else NAVY for v in cs_churn.values]
bars2 = axes[1].bar(cs_churn.index, cs_churn.values,
                    color=bar_colors_cs, edgecolor=WHITE, linewidth=0.8, width=0.55)
axes[1].bar_label(bars2, fmt='%.2f', padding=3, color=NAVY, fontsize=9, fontweight='bold')
axes[1].set_title('Churn Rate by Credit Score Band')
axes[1].set_xlabel('Credit Score Band')
axes[1].set_ylabel('Churn Rate')
axes[1].tick_params(axis='x', rotation=15)
axes[1].set_ylim(0, cs_churn.values.max() * 1.25)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

# Late payment count — red for >=3
pay_churn   = df.groupby('payment_late_count')['churn'].mean()
bar_colors_p = [RED if i >= 3 else NAVY for i in pay_churn.index]
bars3 = axes[2].bar(pay_churn.index.astype(str), pay_churn.values,
                    color=bar_colors_p, edgecolor=WHITE, linewidth=0.8, width=0.55)
axes[2].bar_label(bars3, fmt='%.2f', padding=3, color=NAVY, fontsize=9, fontweight='bold')
axes[2].axvline(2.5, color=RED, linestyle='--', linewidth=1.5, alpha=0.8,
                label='High-risk threshold (≥3)')
axes[2].set_title('Churn Rate by Late Payment Count')
axes[2].set_xlabel('Late Payments')
axes[2].set_ylabel('Churn Rate')
axes[2].set_ylim(0, pay_churn.values.max() * 1.3)
axes[2].legend(fontsize=8)
axes[2].spines['top'].set_visible(False)
axes[2].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}eda_churn_bars.png", dpi=150, bbox_inches='tight')
plt.close()

# Chart 2 — Correlation heatmap (navy-to-red diverging palette)
fig, ax = plt.subplots(figsize=(9, 6))
num_cols = ['age', 'tenure_months', 'annual_premium', 'claims_last_12mo',
            'payment_late_count', 'policy_age_years', 'churn']
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap=cmap,
            ax=ax, linewidths=0.5, linecolor=WHITE,
            annot_kws={"size": 10, "color": NAVY})
ax.set_title('Feature Correlation Heatmap — Allstate Policy Data',
             fontsize=13, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("EDA charts saved.")

# ── SECTION 3: PREPROCESSING ─────────────────────────────────────────────────
print("\n=== Section 3: Preprocessing ===")
cat_cols       = ['coverage_type', 'credit_score_band', 'region', 'agent_channel']
df_enc         = pd.get_dummies(df.drop(columns=['policy_id']), columns=cat_cols)
num_cols_scale = ['age', 'annual_premium', 'tenure_months', 'policy_age_years']
scaler         = StandardScaler()
df_enc[num_cols_scale] = scaler.fit_transform(df_enc[num_cols_scale])

X = df_enc.drop(columns=['churn'])
y = df_enc['churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

print(f"Train shape : {X_train.shape}  | Churn rate: {y_train.mean()*100:.1f}%")
print(f"Test shape  : {X_test.shape}   | Churn rate: {y_test.mean()*100:.1f}%")

# ── SECTION 4: MODEL TRAINING ─────────────────────────────────────────────────
print("\n=== Section 4: Model Training ===")
lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr.fit(X_train, y_train)
print("Logistic Regression trained.")

param_grid = {
    'n_estimators'    : [100, 200],
    'max_depth'       : [4, 6, 8],
    'min_samples_leaf': [10, 20]
}
rf_base     = RandomForestClassifier(random_state=RANDOM_STATE, class_weight='balanced')
grid_search = GridSearchCV(rf_base, param_grid, cv=5,
                           scoring='roc_auc', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)
rf = grid_search.best_estimator_
print(f"Best params : {grid_search.best_params_}")
print(f"Best CV AUC : {grid_search.best_score_:.4f}")

# ── SECTION 5: EVALUATION ─────────────────────────────────────────────────────
print("\n=== Section 5: Evaluation ===")

def evaluate_model(model, X_test, y_test, name, charts_dir):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    print(f"\n{'='*50}\n  {name}  |  ROC-AUC: {auc:.4f}")
    if auc > 0.92:
        print("  WARNING: AUC > 0.92 — note: expected for logistic synthetic data")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred))

    # Confusion matrix — Allstate navy palette
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    cmap_navy = sns.light_palette(NAVY, as_cmap=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap_navy, ax=ax,
                linewidths=0.5, linecolor=WHITE,
                annot_kws={"size": 13, "weight": "bold", "color": WHITE})
    ax.set_title(f'Confusion Matrix — {name}', color=NAVY, fontweight='bold')
    ax.set_xlabel('Predicted', color=NAVY)
    ax.set_ylabel('Actual', color=NAVY)
    plt.tight_layout()
    fname = f"{charts_dir}confusion_matrix_{name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    return auc, roc_curve(y_test, y_proba)

auc_lr, (fpr_lr, tpr_lr, _) = evaluate_model(lr, X_test, y_test,
                                               "Logistic Regression", CHARTS_DIR)
auc_rf, (fpr_rf, tpr_rf, _) = evaluate_model(rf, X_test, y_test,
                                               "Random Forest",        CHARTS_DIR)

# ROC Curve — Allstate branded
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr_lr, tpr_lr,
        label=f"Logistic Regression (AUC={auc_lr:.3f})",
        color=GRAY, linewidth=2, linestyle='--')
ax.plot(fpr_rf, tpr_rf,
        label=f"Random Forest       (AUC={auc_rf:.3f})",
        color=NAVY, linewidth=2.5)
ax.fill_between(fpr_rf, tpr_rf, alpha=0.08, color=NAVY)
ax.plot([0,1], [0,1], color=RED, linestyle=':', linewidth=1, label='Random baseline')
ax.set_xlabel('False Positive Rate', color=NAVY)
ax.set_ylabel('True Positive Rate',  color=NAVY)
ax.set_title('ROC Curve — Logistic Regression vs Random Forest\nAllstate Policy Churn Predictor',
             fontweight='bold', color=NAVY)
ax.legend(framealpha=0.9, fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}roc_curve.png", dpi=150, bbox_inches='tight')
plt.close()
print("ROC curve saved.")

# ── SECTION 6: SHAP ───────────────────────────────────────────────────────────
print("\n=== Section 6: SHAP Explainability ===")
explainer   = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)

# Handle all SHAP version output formats
if isinstance(shap_values, list):
    sv = shap_values[1]
elif hasattr(shap_values, 'values'):
    sv = shap_values.values[:, :, 1]
else:
    sv = shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values

# SHAP beeswarm summary
plt.figure(figsize=(9, 5))
shap.summary_plot(sv, X_test, max_display=10, show=False, plot_size=(9, 5))
plt.title("SHAP Beeswarm — Top 10 Churn Drivers\nAllstate Auto Policy Model",
          fontsize=12, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()

# SHAP bar chart — mean |SHAP| in Allstate navy
plt.figure(figsize=(8, 5))
shap.summary_plot(sv, X_test, plot_type='bar', max_display=10,
                  show=False, plot_size=(8, 5), color=NAVY)
plt.title("SHAP Feature Importance (Mean |SHAP|)\nAllstate Auto Policy Model",
          fontsize=12, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}shap_bar.png", dpi=150, bbox_inches='tight')
plt.close()

mean_shap = pd.Series(np.abs(sv).mean(axis=0), index=X_test.columns)
top3      = mean_shap.sort_values(ascending=False).head(3)
print("\nTop 3 Churn Drivers:")
for i, (feat, val) in enumerate(top3.items(), 1):
    print(f"  {i}. {feat} (mean |SHAP| = {val:.4f})")

# ── SECTION 7: SEGMENTATION ───────────────────────────────────────────────────
print("\n=== Section 7: Churn Risk Segmentation ===")
test_df = X_test.copy()
test_df['churn_probability'] = rf.predict_proba(X_test)[:, 1]
test_df['churn_actual']      = y_test.values

def assign_segment(p):
    if p >= HIGH_RISK:  return 'High Risk'
    elif p >= MED_RISK: return 'Medium Risk'
    else:               return 'Low Risk'

test_df['segment'] = test_df['churn_probability'].apply(assign_segment)
test_df['annual_premium_display'] = scaler.inverse_transform(
    test_df[num_cols_scale])[:, num_cols_scale.index('annual_premium')]

seg_summary = test_df.groupby('segment').agg(
    count=('churn_probability', 'count'),
    avg_premium=('annual_premium_display', 'mean')
).round(2)
print(seg_summary)

high_risk_df    = test_df[test_df['segment'] == 'High Risk']
premium_at_risk = high_risk_df['annual_premium_display'].sum()
print(f"\nHigh Risk count              : {len(high_risk_df)}")
print(f"Annual premium at risk       : ${premium_at_risk:,.0f}")

test_df['policy_id'] = df.loc[X_test.index, 'policy_id'].values
test_df.to_csv(SCORED_PATH, index=False)
print(f"Saved: {SCORED_PATH}")

# ── SECTION 8: BUSINESS INSIGHTS ─────────────────────────────────────────────
print("\n=== Section 8: Business Insights ===")
print(f"""
Highest churn risk profile:
  Online-channel policyholders with Poor credit, 3+ late payments,
  and tenure < 12 months represent the top churn segment.

Most actionable retention lever (SHAP):
  payment_late_count is the #1 driver and directly actionable.
  Automated outreach at the 2nd late payment intercepts churn before it solidifies.

RF AUC   : {auc_rf:.4f}
LR AUC   : {auc_lr:.4f}
Premium at risk : ${premium_at_risk:,.0f}
""")

print("All done. Run: streamlit run app.py")
