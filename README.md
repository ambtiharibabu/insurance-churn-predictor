# 🛡️ Insurance Policy Churn Predictor

**Predicting auto insurance policy non-renewal using machine learning, SHAP explainability, and an interactive Streamlit dashboard — built for P&C insurance underwriting decisions.**

---

## Overview

Auto insurance churn (policy non-renewal) is a direct revenue risk for P&C carriers. This project builds an end-to-end ML classification pipeline that identifies high-risk policyholders before renewal, quantifies premium exposure, and surfaces actionable retention levers through SHAP-based explainability.

The pipeline covers synthetic data generation, exploratory analysis, feature engineering, model training with hyperparameter tuning, SHAP explainability, and a branded Streamlit dashboard for underwriting teams.

---

## Business Problem

A P&C insurer needs to proactively identify policyholders likely to lapse or not renew before the renewal cycle. Reactive retention — waiting for a cancellation request — is too late. This model enables:

- **Early identification** of high-risk policyholders (30+ days before renewal)
- **Premium-at-risk quantification** by segment ($261,168 exposed in test set alone)
- **Actionable driver insights** via SHAP — not just predictions, but *why*

---

## Dataset Schema

Synthetic dataset of 5,000 auto policyholders generated with Faker + NumPy. Churn engineered via logistic function on weighted risk scores — no random assignment.

| Column | Type | Description |
|---|---|---|
| `policy_id` | string | Unique ID (POL-00001 format) |
| `age` | int | Policyholder age, 22–72 |
| `tenure_months` | int | Months with carrier, 1–120 |
| `coverage_type` | categorical | Auto_Basic / Auto_Premium / Auto_Comprehensive |
| `annual_premium` | float | Annual premium $800–$3,200 |
| `claims_last_12mo` | int | Claims filed in past 12 months, 0–4 |
| `payment_late_count` | int | Late payments, 0–5 |
| `credit_score_band` | categorical | Poor / Fair / Good / Excellent |
| `region` | categorical | Midwest / South / Northeast / West |
| `agent_channel` | categorical | Direct / Broker / Online |
| `policy_age_years` | float | Policy age in years, 0.1–10.0 |
| `churn` | int | Target — 1 = non-renewal, 0 = retained |

**Churn rate:** 18.3% (915 of 5,000 policies)

---

## Pipeline

```
Data Generation → EDA → Preprocessing → Model Training → Evaluation → SHAP → Segmentation → Dashboard
```

| Stage | Details |
|---|---|
| Data Generation | Faker + NumPy, logistic churn engineering, 5,000 rows |
| EDA | Churn by coverage, credit band, late payments; correlation heatmap |
| Preprocessing | One-hot encoding, StandardScaler, 80/20 stratified split |
| Model A | Logistic Regression (baseline) |
| Model B | Random Forest + GridSearchCV (cv=5, scoring=roc_auc) |
| Evaluation | Classification report, ROC-AUC, confusion matrix, ROC curve |
| Explainability | SHAP TreeExplainer — beeswarm + bar chart, top 3 drivers |
| Segmentation | High / Medium / Low Risk bins, premium-at-risk calculation |
| Dashboard | 3-page Streamlit app — Overview, Risk Segments, SHAP Insights |

---

## Results

### Model Performance

| Model | ROC-AUC | Accuracy | Precision (Churn) | Recall (Churn) | F1 (Churn) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9370 | 0.88 | 0.73 | 0.57 | 0.64 |
| **Random Forest** | **0.9750** | **0.90** | **0.66** | **0.96** | **0.78** |

> **Note on AUC:** High AUC values are expected for synthetic datasets generated via a logistic function — the model architecture matches the data-generating process by design. In production, AUC would reflect real-world noise and omitted variables.

### ROC Curve

![ROC Curve](charts/roc_curve.png)

### Confusion Matrices

| Logistic Regression | Random Forest |
|---|---|
| ![CM LR](charts/confusion_matrix_logistic_regression.png) | ![CM RF](charts/confusion_matrix_random_forest.png) |

---

## SHAP Findings

### Feature Importance (Mean \|SHAP\|)

![SHAP Bar](charts/shap_bar.png)

### Beeswarm — Top 10 Churn Drivers

![SHAP Summary](charts/shap_summary.png)

### Top 3 Drivers — Business Interpretation

| Rank | Feature | Mean \|SHAP\| | Business Interpretation |
|---|---|---|---|
| 1 | `payment_late_count` | 0.1559 | 3+ late payments is the single strongest churn signal. Automated outreach at the 2nd missed payment is the highest-leverage retention intervention. |
| 2 | `tenure_months` | 0.1407 | Short-tenure customers (<12 months) churn at disproportionately high rates. First-year onboarding programs and 6-month loyalty check-ins can materially improve early retention. |
| 3 | `credit_score_band_Poor` | 0.0884 | Poor credit correlates with financial stress and policy lapsing. Flexible installment plans for this segment may reduce involuntary churn without increasing underwriting risk. |

---

## EDA Charts

### Churn Rate by Key Segments

![EDA Churn Bars](charts/eda_churn_bars.png)

### Feature Correlation Heatmap

![Correlation Heatmap](charts/correlation_heatmap.png)

---

## Churn Risk Segments (Test Set — 1,000 Policies)

| Segment | Count | Avg Annual Premium |
|---|---|---|
| 🔴 High Risk (≥0.65) | 154 | $1,695.90 |
| 🟠 Medium Risk (0.40–0.64) | 168 | $1,787.48 |
| 🔵 Low Risk (<0.40) | 678 | $1,810.78 |

**Estimated annual premium at risk (High Risk segment): $261,168**

---

## Dashboard

3-page Streamlit app built in Allstate brand colors (Navy #003087 · Red #C8102E).

**Page 1 — Churn Overview**
KPI cards (Total Policies, Churn Rate, High Risk Count, Premium at Risk) + churn rate bar charts by coverage type, credit band, and late payment count.

**Page 2 — Risk Segments**
Filterable policy-level table by segment, churn probability histogram, CSV export.

**Page 3 — SHAP Insights**
SHAP bar chart + beeswarm, top 3 driver interpretations, model performance summary.

---

## Tech Stack

| Category | Tools |
|---|---|
| Data Generation | Python, Faker, NumPy, SciPy |
| Data Processing | Pandas, Scikit-learn |
| Modeling | Scikit-learn (LogisticRegression, RandomForestClassifier, GridSearchCV) |
| Explainability | SHAP (TreeExplainer) |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Environment | Python 3.10+, VS Code |

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/ambtiharibabu/insurance-churn-predictor.git
cd insurance-churn-predictor
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the pipeline** (generates data, trains models, saves charts)
```bash
python insurance_churn_predictor.py
```

**4. Launch the dashboard**
```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Project Structure

```
insurance-churn-predictor/
├── insurance_churn_predictor.py   # Full ML pipeline
├── app.py                         # Streamlit dashboard
├── requirements.txt
├── data/
│   ├── policyholders.csv          # Generated dataset (5,000 rows)
│   └── churn_scored.csv           # Test set with churn probability + segment
└── charts/
    ├── eda_churn_bars.png
    ├── correlation_heatmap.png
    ├── confusion_matrix_logistic_regression.png
    ├── confusion_matrix_random_forest.png
    ├── roc_curve.png
    ├── shap_bar.png
    └── shap_summary.png
```

---

## Author

**Haribabu Ambati** · MSBA, Wichita State University (May 2026)  
[GitHub](https://github.com/ambtiharibabu) · [LinkedIn](https://linkedin.com/in/haribabu-ambati)

*Work-authorized on OPT beginning July 2026. Open to Data Scientist, ML Engineer, and Analytics roles.*
