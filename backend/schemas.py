"""Pydantic v2 schemas for CredSight API requests and responses."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, model_validator

HomeOwnership = Literal["MORTGAGE", "OTHER", "OWN", "RENT"]
LoanIntent = Literal[
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]
LoanGrade = Literal["A", "B", "C", "D", "E", "F", "G"]
DefaultOnFile = Literal["N", "Y"]


class LoanApplication(BaseModel):
    """Validated credit risk application schema matching the trained model input."""

    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    person_income: float = Field(..., gt=0, le=10_000_000, description="Annual income in USD")
    person_home_ownership: HomeOwnership = Field(..., description="Housing tenure status")
    person_emp_length: float = Field(..., ge=0, le=60, description="Years of employment")
    loan_intent: LoanIntent = Field(..., description="Stated loan purpose")
    loan_grade: LoanGrade = Field(..., description="Assigned loan grade (A–G)")
    loan_amnt: float = Field(..., gt=0, le=1_000_000, description="Requested loan amount in USD")
    loan_int_rate: float = Field(..., ge=0, le=40, description="Annual interest rate (%)")
    loan_percent_income: Optional[float] = Field(
        default=None,
        ge=0,
        le=25,
        description="Loan-to-income ratio; automatically derived from loan_amnt / person_income if omitted.",
    )
    cb_person_default_on_file: DefaultOnFile = Field(
        ..., description="Historical default on file (Y/N)"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="Credit history length in years"
    )

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> "LoanApplication":
        if self.person_emp_length > self.person_age:
            raise ValueError(
                f"Employment length ({self.person_emp_length}) cannot exceed applicant age ({self.person_age})."
            )
        if self.cb_person_cred_hist_length > self.person_age:
            raise ValueError(
                f"Credit history length ({self.cb_person_cred_hist_length}) cannot exceed applicant age ({self.person_age})."
            )

        derived = round(self.loan_amnt / self.person_income, 4)
        if self.loan_percent_income is None:
            self.loan_percent_income = round(derived, 2)
        else:
            if abs(self.loan_percent_income - derived) > 0.05:
                raise ValueError(
                    f"Provided loan_percent_income ({self.loan_percent_income:.2f}) deviates from "
                    f"loan_amnt / person_income ({derived:.4f}) by more than 0.05."
                )
        return self


class LegacyPredictResponse(BaseModel):
    """Response for POST /predict preserving exact backward compatibility."""

    default_probability: float
    default_prediction: int
    threshold: float
    Result: str
    loan_percent_income_used: float
    loan_percent_income_derived: float


class ContributionItem(BaseModel):
    feature: str
    label: str
    value: Any
    display_value: str
    shap_value: float
    abs_shap_value: float
    direction: Literal["increase", "decrease", "neutral"]
    is_grouped: bool = False
    sub_features: Optional[list[dict[str, Any]]] = None


class LocalExplanation(BaseModel):
    mode: Literal["grouped", "encoded"]
    unit: str
    unit_label: str
    explained_target: str
    base_value: float
    predicted_value: float
    sum_contributions: float
    additivity_error: float
    contributions: list[ContributionItem]
    waterfall: list[dict[str, Any]]
    narrative_summary: str
    caveat: str
    calibrated_probability: float
    uncalibrated_probability: float
    threshold: float
    probability_space_shap: Optional[dict[str, Any]] = None


class RichPredictResponse(BaseModel):
    default_probability: float
    uncalibrated_probability: float
    default_prediction: int
    threshold: float
    classification: Literal["High Risk", "Low Risk"]
    margin_above_threshold: float
    loan_percent_income_used: float
    loan_percent_income_derived: float
    inputs: dict[str, Any]
    explanation: LocalExplanation
    model_info: dict[str, Any]


class ExplainRequest(BaseModel):
    application: LoanApplication
    mode: Literal["grouped", "encoded"] = "grouped"
    include_probability_shap: bool = False


class SimulateRequest(BaseModel):
    original: LoanApplication
    modified: LoanApplication
    mode: Literal["grouped", "encoded"] = "grouped"


class SimulateResponse(BaseModel):
    original_probability: float
    modified_probability: float
    probability_delta_pp: float
    original_margin: float
    modified_margin: float
    margin_delta: float
    original_prediction: int
    modified_prediction: int
    classification_changed: bool
    threshold: float
    original_classification: str
    modified_classification: str
    original_loan_percent_income: float
    modified_loan_percent_income: float
    changed_inputs: list[dict[str, Any]]
    contribution_deltas: list[dict[str, Any]]
    original_explanation: LocalExplanation
    modified_explanation: LocalExplanation
    note: str


class CompareProfile(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=80)
    application: LoanApplication


class CompareRequest(BaseModel):
    profiles: list[CompareProfile] = Field(..., min_length=2, max_length=4)
    mode: Literal["grouped", "encoded"] = "grouped"
