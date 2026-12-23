"""Configuration, feature definitions, and synthetic sample profiles for CredSight."""

from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"
DATASET_PATH = BASE_DIR / "credit_risk_dataset.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

NUMERIC_COLS: list[str] = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_COLS: list[str] = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

ALL_FEATURES: list[str] = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

CATEGORY_VALUES: dict[str, list[str]] = {
    "person_home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent": [
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    ],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
    "cb_person_default_on_file": ["N", "Y"],
}

CATEGORY_DISPLAY_LABELS: dict[str, dict[str, str]] = {
    "person_home_ownership": {
        "MORTGAGE": "Mortgage",
        "OTHER": "Other",
        "OWN": "Own",
        "RENT": "Rent",
    },
    "loan_intent": {
        "DEBTCONSOLIDATION": "Debt Consolidation",
        "EDUCATION": "Education",
        "HOMEIMPROVEMENT": "Home Improvement",
        "MEDICAL": "Medical",
        "PERSONAL": "Personal",
        "VENTURE": "Venture",
    },
    "loan_grade": {g: f"Grade {g}" for g in ["A", "B", "C", "D", "E", "F", "G"]},
    "cb_person_default_on_file": {
        "N": "No",
        "Y": "Yes",
    },
}

FEATURE_META: dict[str, dict[str, Any]] = {
    "person_age": {
        "label": "Age",
        "short_label": "Age",
        "group": "applicant",
        "type": "numeric",
        "unit": "years",
        "description": "Applicant age in years (dataset cleaned range: 20–94).",
    },
    "person_income": {
        "label": "Annual Income",
        "short_label": "Annual Income",
        "group": "financial",
        "type": "numeric",
        "unit": "USD",
        "description": "Reported gross annual income in dollars.",
    },
    "person_home_ownership": {
        "label": "Home Ownership",
        "short_label": "Home Ownership",
        "group": "applicant",
        "type": "categorical",
        "unit": None,
        "description": "Housing tenure status (Rent, Mortgage, Own, Other).",
    },
    "person_emp_length": {
        "label": "Employment Length",
        "short_label": "Emp. Length",
        "group": "financial",
        "type": "numeric",
        "unit": "years",
        "description": "Duration of current employment in years (cleaned <= age and <= 60).",
    },
    "loan_intent": {
        "label": "Loan Purpose",
        "short_label": "Loan Intent",
        "group": "loan",
        "type": "categorical",
        "unit": None,
        "description": "Stated purpose for the loan request.",
    },
    "loan_grade": {
        "label": "Loan Grade",
        "short_label": "Loan Grade",
        "group": "loan",
        "type": "categorical",
        "unit": None,
        "description": "Assigned credit grade from A (lowest historical default rate) to G (highest).",
    },
    "loan_amnt": {
        "label": "Loan Amount",
        "short_label": "Loan Amount",
        "group": "loan",
        "type": "numeric",
        "unit": "USD",
        "description": "Requested loan principal in dollars.",
    },
    "loan_int_rate": {
        "label": "Interest Rate",
        "short_label": "Interest Rate",
        "group": "loan",
        "type": "numeric",
        "unit": "%",
        "description": "Annual interest rate assigned to the loan (%). Missing values imputed with fold median.",
    },
    "loan_percent_income": {
        "label": "Loan-to-Income Ratio",
        "short_label": "Loan / Income",
        "group": "loan",
        "type": "numeric",
        "unit": "ratio",
        "description": "Ratio of requested loan amount to annual income (derived as loan_amnt / person_income).",
    },
    "cb_person_default_on_file": {
        "label": "Historical Default",
        "short_label": "Prior Default",
        "group": "credit",
        "type": "categorical",
        "unit": None,
        "description": "Whether the credit bureau record shows a prior default on file (Y/N).",
    },
    "cb_person_cred_hist_length": {
        "label": "Credit History Length",
        "short_label": "Credit History",
        "group": "credit",
        "type": "numeric",
        "unit": "years",
        "description": "Length of recorded credit history in years.",
    },
}


SYNTHETIC_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "prime-homeowner",
        "name": "Low-Leverage Homeowner",
        "description": "Established borrower with mortgage, Grade A rate, low loan-to-income ratio, and no prior default.",
        "data": {
            "person_age": 34,
            "person_income": 90000,
            "person_home_ownership": "MORTGAGE",
            "person_emp_length": 9,
            "loan_intent": "HOMEIMPROVEMENT",
            "loan_grade": "A",
            "loan_amnt": 6000,
            "loan_int_rate": 7.5,
            "loan_percent_income": 0.07,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 10,
        },
    },
    {
        "id": "borderline-personal",
        "name": "Borderline Personal Loan",
        "description": "Moderate-income renter with Grade C pricing and prior default; sits between low and high risk near the cutoff.",
        "data": {
            "person_age": 27,
            "person_income": 39000,
            "person_home_ownership": "RENT",
            "person_emp_length": 4,
            "loan_intent": "PERSONAL",
            "loan_grade": "C",
            "loan_amnt": 7000,
            "loan_int_rate": 13.8,
            "loan_percent_income": 0.18,
            "cb_person_default_on_file": "Y",
            "cb_person_cred_hist_length": 7,
        },
    },
    {
        "id": "high-burden-renter",
        "name": "High-Burden Debt Consolidation",
        "description": "Younger renter with high loan-to-income ratio, Grade E pricing, and prior bureau default.",
        "data": {
            "person_age": 23,
            "person_income": 28000,
            "person_home_ownership": "RENT",
            "person_emp_length": 1,
            "loan_intent": "DEBTCONSOLIDATION",
            "loan_grade": "E",
            "loan_amnt": 14000,
            "loan_int_rate": 16.8,
            "loan_percent_income": 0.50,
            "cb_person_default_on_file": "Y",
            "cb_person_cred_hist_length": 2,
        },
    },
    {
        "id": "moderate-mortgage",
        "name": "Moderate Debt Consolidation",
        "description": "Employed mortgage holder requesting a modest Grade A consolidation loan with elevated sensitivity to loan ratio.",
        "data": {
            "person_age": 29,
            "person_income": 54000,
            "person_home_ownership": "MORTGAGE",
            "person_emp_length": 8,
            "loan_intent": "DEBTCONSOLIDATION",
            "loan_grade": "A",
            "loan_amnt": 7500,
            "loan_int_rate": 7.5,
            "loan_percent_income": 0.14,
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 9,
        },
    },
]
