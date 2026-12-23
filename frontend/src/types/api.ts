export type HomeOwnership = "MORTGAGE" | "OTHER" | "OWN" | "RENT";
export type LoanIntent =
  | "DEBTCONSOLIDATION"
  | "EDUCATION"
  | "HOMEIMPROVEMENT"
  | "MEDICAL"
  | "PERSONAL"
  | "VENTURE";
export type LoanGrade = "A" | "B" | "C" | "D" | "E" | "F" | "G";
export type DefaultOnFile = "N" | "Y";

export interface LoanApplication {
  person_age: number;
  person_income: number;
  person_home_ownership: HomeOwnership;
  person_emp_length: number;
  loan_intent: LoanIntent;
  loan_grade: LoanGrade;
  loan_amnt: number;
  loan_int_rate: number;
  loan_percent_income: number;
  cb_person_default_on_file: DefaultOnFile;
  cb_person_cred_hist_length: number;
}

export interface SampleProfile {
  id: string;
  name: string;
  description: string;
  data: LoanApplication;
}

export interface SubContribution {
  encoded_feature: string;
  category: string;
  label: string;
  active: boolean;
  shap_value: number;
}

export interface ContributionItem {
  feature: string;
  label: string;
  value: string | number | null;
  display_value: string;
  shap_value: number;
  abs_shap_value: number;
  direction: "increase" | "decrease" | "neutral";
  is_grouped: boolean;
  sub_features: SubContribution[] | null;
}

export interface WaterfallStep {
  label: string;
  feature: string;
  display_value: string;
  start: number;
  end: number;
  delta: number;
  kind: "base" | "increase" | "decrease" | "total";
}

export interface ProbabilityShap {
  method: string;
  explained_target: string;
  unit: string;
  unit_label: string;
  background_rows: number;
  base_probability: number;
  predicted_probability: number;
  sum_contributions: number;
  contributions: Array<{
    feature: string;
    label: string;
    display_value: string;
    shap_value: number;
    shap_pp: number;
    direction: "increase" | "decrease" | "neutral";
  }>;
  note: string;
}

export interface LocalExplanation {
  mode: "grouped" | "encoded";
  unit: string;
  unit_label: string;
  explained_target: string;
  base_value: number;
  predicted_value: number;
  sum_contributions: number;
  additivity_error: number;
  contributions: ContributionItem[];
  waterfall: WaterfallStep[];
  narrative_summary: string;
  caveat: string;
  calibrated_probability: number;
  uncalibrated_probability: number;
  threshold: number;
  probability_space_shap: ProbabilityShap | null;
}

export interface ModelInfo {
  model_name: string;
  artifact_file: string;
  threshold_file: string;
  wrapper_class: string;
  calibration_method: string;
  cv_folds: number;
  ensemble_mode: string;
  threshold: number;
  threshold_selection_note: string;
  base_estimator: string;
  base_xgb_params: Record<string, number | string | null>;
  calibration_params: Array<{ fold: number; a: number; b: number }>;
  input_features: number;
  numeric_features: string[];
  categorical_features: string[];
  transformed_features: number;
  shap_method: string;
  shap_unit: string;
  disclaimer: string;
}

export interface RichPredictResponse {
  default_probability: number;
  uncalibrated_probability: number;
  default_prediction: number;
  threshold: number;
  classification: "High Risk" | "Low Risk";
  margin_above_threshold: number;
  loan_percent_income_used: number;
  loan_percent_income_derived: number;
  inputs: LoanApplication;
  explanation: LocalExplanation;
  model_info: ModelInfo;
}

export interface SimulateResponse {
  original_probability: number;
  modified_probability: number;
  probability_delta_pp: number;
  original_margin: number;
  modified_margin: number;
  margin_delta: number;
  original_prediction: number;
  modified_prediction: number;
  classification_changed: boolean;
  threshold: number;
  original_classification: string;
  modified_classification: string;
  original_loan_percent_income: number;
  modified_loan_percent_income: number;
  changed_inputs: Array<{
    feature: string;
    label: string;
    original: string | number;
    modified: string | number;
    original_display: string;
    modified_display: string;
  }>;
  contribution_deltas: Array<{
    feature: string;
    label: string;
    original_shap: number;
    modified_shap: number;
    delta_shap: number;
    abs_delta: number;
    original_display: string;
    modified_display: string;
  }>;
  original_explanation: LocalExplanation;
  modified_explanation: LocalExplanation;
  note: string;
}

export interface CompareResponse {
  threshold: number;
  mode: "grouped" | "encoded";
  unit_label: string;
  profiles: Array<{
    id: string;
    label: string;
    inputs: LoanApplication;
    loan_percent_income_derived: number;
    default_probability: number;
    uncalibrated_probability: number;
    default_prediction: number;
    classification: "High Risk" | "Low Risk";
    base_margin: number;
    predicted_margin: number;
    contributions: ContributionItem[];
  }>;
}

export interface BatchPredictResponse {
  filename: string;
  threshold: number;
  total_rows: number;
  valid_count: number;
  error_count: number;
  errors: Array<{ row: number; field: string; message: string }>;
  summary: {
    high_risk_count: number;
    low_risk_count: number;
    high_risk_rate_pct: number;
    mean_probability: number;
    median_probability: number;
    max_probability: number;
    min_probability: number;
  };
  histogram: Array<{ bin: string; count: number }>;
  results: Array<
    LoanApplication & {
      row: number;
      default_probability: number;
      uncalibrated_probability: number;
      default_prediction: number;
      classification: "High Risk" | "Low Risk";
    }
  >;
}

export interface ModelMetricEntry {
  id: string;
  name: string;
  short_name: string;
  source: string;
  threshold_note: string;
  is_production: boolean;
  is_optimistic: boolean;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  roc_auc: number;
  pr_auc: number;
  brier_score: number;
  log_loss: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  support: { non_default: number; default: number; total: number };
}

export interface CurvePoint {
  x: number;
  y: number;
}

export interface MetricsResponse {
  evaluation_split: {
    train_rows: number;
    test_rows: number;
    test_positive: number;
    test_negative: number;
    test_positive_rate: number;
    scale_pos_weight: number;
    split_strategy: string;
  };
  saved_threshold: number;
  cleaning_audit: {
    raw_rows: number;
    raw_cols: number;
    duplicate_rows_removed: number;
    rows_after_dedup: number;
    age_outliers_removed: number;
    emp_length_missing_implicitly_dropped: number;
    emp_length_gt_age_removed: number;
    emp_length_gt_60_removed: number;
    cleaned_rows: number;
    total_rows_removed: number;
    loan_percent_income_vs_ratio: {
      mean_abs_diff: number;
      max_abs_diff: number;
      pct_diff_gt_0_01: number;
    };
  };
  models: ModelMetricEntry[];
  roc_curves: Record<string, CurvePoint[]>;
  pr_curves: Record<string, CurvePoint[]>;
  calibration_curves: Record<string, Array<{ predicted: number; observed: number }>>;
  probability_histogram: Array<{ bin: string; start: number; end: number; count: number }>;
  threshold_sweep: Array<{
    threshold: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    specificity: number;
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  }>;
  cross_validation: {
    strategy: string;
    note: string;
    logistic_regression: Record<string, { mean: number; std: number; folds: number[] }>;
    xgboost_cv_config: Record<string, { mean: number; std: number; folds: number[] }>;
  };
  error_analysis: {
    threshold_used: number;
    summary: { tn: number; fp: number; fn: number; tp: number };
    by_grade: Array<{
      grade: string;
      count: number;
      fp: number;
      fn: number;
      tp: number;
      tn: number;
      actual_default_rate: number;
    }>;
  };
  methodological_audit: Array<{
    severity: "high" | "medium" | "low";
    title: string;
    detail: string;
  }>;
}

export interface GlobalShapResponse {
  computed_on: string;
  sample_rows: number;
  method: string;
  unit: string;
  unit_label: string;
  base_value: number;
  compute_seconds: number;
  grouped_importance: Array<{
    feature: string;
    label: string;
    short_label: string;
    type: string;
    mean_abs_shap: number;
    mean_shap: number;
    std_shap: number;
    max_abs_shap: number;
    share_pct: number;
  }>;
  encoded_importance: Array<{
    feature: string;
    label: string;
    mean_abs_shap: number;
    mean_shap: number;
    std_shap: number;
  }>;
  sample_meta: {
    actual_default: number[];
    predicted_margin: number[];
  };
  beeswarm: Record<
    string,
    {
      shap_values: number[];
      feature_values: Array<string | number | null>;
      color_norm: number[];
    }
  >;
  dependence: Record<
    string,
    {
      x: Array<string | number | null>;
      y: number[];
      color_norm: number[];
    }
  >;
}

export interface DatasetInsightsResponse {
  dataset_name: string;
  cleaning_audit: MetricsResponse["cleaning_audit"];
  missing_values: Array<{
    column: string;
    label: string;
    missing_count: number;
    missing_pct: number;
    dtype: string;
    present_count: number;
  }>;
  outliers: Array<{ check: string; count: number; detail: string }>;
  target_distribution: {
    raw: Array<{ class: number; label: string; count: number; pct: number }>;
    cleaned: Array<{ class: number; label: string; count: number; pct: number }>;
  };
  numeric_summary: Array<{
    column: string;
    label: string;
    count: number;
    missing_in_clean: number;
    missing_in_raw: number;
    mean: number;
    std: number;
    min: number;
    p25: number;
    median: number;
    p75: number;
    p99: number;
    max: number;
    raw_max: number;
  }>;
  numeric_distributions: Record<
    string,
    {
      label: string;
      unit: string | null;
      clipped_upper: boolean;
      clip_note: string | null;
      bins: Array<{
        bin_start: number;
        bin_end: number;
        non_default: number;
        default: number;
        total: number;
        default_rate: number;
      }>;
    }
  >;
  categorical_stats: Record<
    string,
    {
      label: string;
      categories: Array<{
        category: string;
        label: string;
        count: number;
        share_pct: number;
        non_default: number;
        default: number;
        default_rate_pct: number;
      }>;
    }
  >;
  correlation: {
    columns: string[];
    labels: string[];
    matrix: number[][];
  };
  limitations_and_fairness: Array<{
    category: string;
    items: string[];
  }>;
}
