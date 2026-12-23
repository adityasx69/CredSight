<div align="center">

# CredSight

**Explainable credit default prediction with a calibrated XGBoost ensemble.**

[**credsight.tech**](https://credsight.tech) &nbsp;·&nbsp; [Architecture](#architecture) &nbsp;·&nbsp; [Performance](#model-performance) &nbsp;·&nbsp; [Getting started](#getting-started) &nbsp;·&nbsp; [API](#api-reference)

![Python](https://img.shields.io/badge/Python-3.13-1f2937?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-1f2937?style=flat-square&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-calibrated-1f2937?style=flat-square)
![React](https://img.shields.io/badge/React_%2B_TypeScript-1f2937?style=flat-square&logo=react&logoColor=white)

</div>

<br>

CredSight estimates the probability of loan default and explains what drove every estimate. A five-fold, sigmoid-calibrated XGBoost ensemble is served through FastAPI to a React dashboard.

- **Calibrated scoring** from a five-fold ensemble
- **Per-applicant explanations** with SHAP
- **What-if, comparison and batch** workflows
- **Built-in evaluation** of curves, errors and thresholds

<br>

## Product

### Risk assessment

Score an applicant and see default probability, decision threshold and the strongest factors raising or lowering risk.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/hero-dark.png">
  <img src="docs/screenshots/hero-light.png" alt="Risk assessment screen showing applicant inputs and default probability">
</picture>

<br><br>

### Profile comparison

Compare up to four applicants side by side, with probabilities, feature contributions and input parameters in one view.

<img src="docs/screenshots/compare.png" alt="Three applicant profiles compared side by side">

<br>

## Architecture

The project has two halves. An **offline pipeline** trains the model and precomputes diagnostics. An **online service** loads those artifacts and answers requests, so no training happens at runtime.

![System architecture](docs/architecture/system-architecture.svg)

<br>

### Request lifecycle

Pydantic validates the application and derives the loan-to-income ratio. Each of the five fold pipelines preprocesses and scores it, and the calibrated probabilities are averaged and compared with the saved cutoff.

![Inference pipeline](docs/architecture/prediction-pipeline.svg)

<br>

### Training pipeline

Cleaning removes duplicates, rows missing employment length and implausible values. A logistic regression baseline sets the bar, XGBoost is tuned for average precision, and the winner is calibrated.

![Model development pipeline](docs/architecture/model-training.svg)

<br>

### Explainability

TreeSHAP explains the XGBoost margin **before** calibration, in log-odds, so its values are not percentage points. An optional permutation SHAP approximates the effect on the calibrated probability.

![Explainability paths](docs/architecture/shap-explainability.svg)

<details>
<summary><b>Sensitivity, batch scoring and analytics pipelines</b></summary>
<br>

![Sensitivity and batch scoring](docs/architecture/sensitivity-batch.svg)

![Analytics artifacts](docs/architecture/analytics-artifacts.svg)

</details>


<br>

## Model performance

Evaluated on 6,305 held-out records from 31,522 cleaned loans.

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic regression @ 0.50 | 0.875 | 0.725 | 0.136 | 55.8% | 78.7% | 0.653 |
| Calibrated XGBoost @ 0.50 | 0.954 | 0.911 | 0.052 | 91.2% | 76.6% | 0.832 |
| **Calibrated XGBoost @ 0.696** | **0.954** | **0.911** | **0.052** | **97.4%** | **74.1%** | **0.842** |

<sub>The 0.696 cutoff maximises F1 on this holdout set, so its thresholded metrics are optimistic.</sub>

<br>

### ROC and precision–recall

XGBoost clearly outperforms the logistic regression baseline, reaching 0.954 ROC-AUC and 0.911 average precision on holdout.

<img src="docs/screenshots/roc-pr.png" alt="ROC and precision–recall chart">

<br>

### Probability calibration

Predicted probabilities plotted against observed default rates, alongside the distribution of model scores across all holdout applicants.

<img src="docs/screenshots/calibration.png" alt="Probability calibration chart">

<br>

### Confusion matrix

At the served cutoff, the model catches 1,009 defaults with only 27 false alarms, broken down by loan grade.

<img src="docs/screenshots/confusion-matrix.png" alt="Confusion matrix chart">

<br>

### Threshold analysis

Precision, recall and F1 across every cutoff, showing the trade-off behind the selected 0.696 decision threshold.

<img src="docs/screenshots/threshold.png" alt="Threshold analysis chart">

<br>

## Tech stack

| Layer | Tools |
| :--- | :--- |
| **Machine learning** | scikit-learn, XGBoost, SHAP, pandas, NumPy |
| **Backend** | FastAPI, Pydantic, Uvicorn |
| **Frontend** | React, TypeScript, Vite, TanStack Query, Recharts, Plotly, Tailwind CSS |

<br>

## Getting started

Requires Python 3.13 and Node.js 22.13+. No database or API keys needed.

```bash
git clone https://github.com/adityasx69/CredSight.git
cd CredSight

python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

npm --prefix frontend ci
npm --prefix frontend run build

uvicorn main:app --port 8000
```

Open `http://127.0.0.1:8000`.

> [!IMPORTANT]
> Load only trusted `.pkl` files, and keep `scikit-learn==1.6.1` for model compatibility.

<br>

## API reference

Interactive documentation is available at `/docs`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/predict` | Score and explain one application |
| `POST` | `/api/simulate` | Compare original and modified inputs |
| `POST` | `/api/compare` | Compare 2–4 profiles |
| `POST` | `/api/batch-predict` | Score a CSV (up to 2,000 rows, 5 MB) |
| `GET` | `/api/metrics` | Evaluation results |
| `GET` | `/api/explainability/global` | Global SHAP results |
| `GET` | `/api/health` | Readiness check |

### Example request

```bash
curl -X POST "http://127.0.0.1:8000/api/predict?mode=grouped" \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 27, "person_income": 39000, "person_home_ownership": "RENT",
    "person_emp_length": 4, "loan_intent": "PERSONAL", "loan_grade": "C",
    "loan_amnt": 7000, "loan_int_rate": 13.8,
    "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 7
  }'
```

<br>

## Project structure

```text
CredSight/
├── CredSight.ipynb           # EDA, tuning, calibration, export
├── credit_risk_dataset.csv   # Source data
├── credit_risk_model.pkl     # Calibrated ensemble
├── best_threshold.pkl        # Decision cutoff
├── main.py                   # API routes and static serving
├── backend/                  # Schemas, services, precompute, JSON artifacts
├── frontend/                 # React dashboard
├── static/                   # Fallback UI
└── docs/                     # Diagrams and screenshots
```

<br>

---

<div align="center">
Built by <a href="https://www.adityasaraswat.me/">Aditya Saraswat</a> · <a href="https://github.com/adityasx69">GitHub</a>
</div>
