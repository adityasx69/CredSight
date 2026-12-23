import type {
  BatchPredictResponse,
  CompareResponse,
  DatasetInsightsResponse,
  GlobalShapResponse,
  LoanApplication,
  LocalExplanation,
  MetricsResponse,
  ModelInfo,
  RichPredictResponse,
  SampleProfile,
  SimulateResponse,
} from "@/types/api";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") {
        message = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        const first = body.detail[0];
        const loc = Array.isArray(first.loc) ? first.loc.filter((p: string) => p !== "body").join(".") : "";
        message = loc ? `${loc}: ${first.msg}` : first.msg;
      }
    } catch {

    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () =>
    request<{ status: string; model_loaded: boolean; threshold: number | null; cv_folds: number | null }>(
      "/api/health"
    ),
  modelInfo: () => request<ModelInfo>("/api/model-info"),
  samples: () => request<{ samples: SampleProfile[] }>("/api/samples"),
  metrics: () => request<MetricsResponse>("/api/metrics"),
  globalShap: () => request<GlobalShapResponse>("/api/explainability/global"),
  dataset: () => request<DatasetInsightsResponse>("/api/dataset"),

  predict: (application: LoanApplication, mode: "grouped" | "encoded" = "grouped") =>
    request<RichPredictResponse>(`/api/predict?mode=${mode}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(application),
    }),

  explain: (
    application: LoanApplication,
    mode: "grouped" | "encoded" = "grouped",
    includeProbabilityShap = false
  ) =>
    request<LocalExplanation>("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        application,
        mode,
        include_probability_shap: includeProbabilityShap,
      }),
    }),

  simulate: (
    original: LoanApplication,
    modified: LoanApplication,
    mode: "grouped" | "encoded" = "grouped"
  ) =>
    request<SimulateResponse>("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ original, modified, mode }),
    }),

  compare: (
    profiles: Array<{ id: string; label: string; application: LoanApplication }>,
    mode: "grouped" | "encoded" = "grouped"
  ) =>
    request<CompareResponse>("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profiles, mode }),
    }),

  batchPredict: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<BatchPredictResponse>("/api/batch-predict", {
      method: "POST",
      body: formData,
    });
  },
};
