import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
  BarChart,
  Bar,
} from "recharts";
import { api } from "@/services/api";
import { useChartColors } from "@/hooks/useChartColors";
import { formatNumber, formatPct } from "@/lib/utils";
import { RangeSlider } from "@/components/ui/controls";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

type EvalTab = "curves" | "calibration" | "confusion" | "threshold" | "cv";

const CURVE_SERIES = [
  { key: "xgboost_calibrated", label: "Calibrated XGBoost" },
  { key: "xgboost_tuned_uncal", label: "Tuned XGBoost (uncal.)" },
  { key: "xgboost_default", label: "XGBoost (default)" },
  { key: "logistic_regression", label: "Logistic Regression" },
] as const;

export function EvaluationPage() {
  const palette = useChartColors();
  const metricsQ = useQuery({ queryKey: ["metrics"], queryFn: api.metrics });
  const [tab, setTab] = useState<EvalTab>("curves");
  const [cmModelId, setCmModelId] = useState("xgboost_calibrated");
  const [thresh, setThresh] = useState(0.7);

  const sweepPoint = useMemo(() => {
    const sweep = metricsQ.data?.threshold_sweep;
    if (!sweep?.length) return null;
    return sweep.reduce((b, c) =>
      Math.abs(c.threshold - thresh) < Math.abs(b.threshold - thresh) ? c : b
    );
  }, [metricsQ.data, thresh]);

  const rocPlotly = useMemo(() => {
    const m = metricsQ.data;
    if (!m) return null;
    const traces: Plotly.Data[] = CURVE_SERIES.map((c, idx) => {
      const pts = m.roc_curves[c.key] ?? [];
      const mod = m.models.find((x) => x.id === c.key);
      return {
        type: "scatter",
        mode: "lines",
        name: `${c.label} (${mod?.roc_auc.toFixed(4)})`,
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        line: { color: palette.series[idx % palette.series.length], width: idx === 0 ? 2.4 : 1.6 },
      };
    });
    traces.push({
      type: "scatter",
      mode: "lines",
      name: "Random",
      x: [0, 1],
      y: [0, 1],
      line: { color: palette.muted, width: 1, dash: "dot" },
      hoverinfo: "skip",
    });
    return {
      data: traces,
      layout: {
        height: 360,
        margin: { t: 12, r: 16, l: 48, b: 60 },
        legend: { orientation: "h" as const, y: -0.25, font: { size: 10.5, color: palette.ink } },
        xaxis: { title: { text: "False Positive Rate", font: { size: 11, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.axis }, range: [0, 1] as [number, number], automargin: true },
        yaxis: { title: { text: "True Positive Rate", font: { size: 11, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.axis }, range: [0, 1.02] as [number, number], automargin: true },
        hoverlabel: { bgcolor: palette.tooltipBg, bordercolor: palette.tooltipBorder, font: { color: palette.ink, size: 11 } },
      },
    };
  }, [metricsQ.data, palette]);

  const prPlotly = useMemo(() => {
    const m = metricsQ.data;
    if (!m) return null;
    const traces: Plotly.Data[] = CURVE_SERIES.map((c, idx) => {
      const pts = m.pr_curves[c.key] ?? [];
      const mod = m.models.find((x) => x.id === c.key);
      return {
        type: "scatter",
        mode: "lines",
        name: `${c.label} (${mod?.pr_auc.toFixed(4)})`,
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        line: { color: palette.series[idx % palette.series.length], width: idx === 0 ? 2.4 : 1.6 },
      };
    });
    return {
      data: traces,
      layout: {
        height: 360,
        margin: { t: 12, r: 16, l: 48, b: 60 },
        legend: { orientation: "h" as const, y: -0.25, font: { size: 10.5, color: palette.ink } },
        xaxis: { title: { text: "Recall", font: { size: 11, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.axis }, range: [0, 1] as [number, number], automargin: true },
        yaxis: { title: { text: "Precision", font: { size: 11, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.axis }, range: [0, 1.02] as [number, number], automargin: true },
        hoverlabel: { bgcolor: palette.tooltipBg, bordercolor: palette.tooltipBorder, font: { color: palette.ink, size: 11 } },
      },
    };
  }, [metricsQ.data, palette]);

  const calPlotly = useMemo(() => {
    const m = metricsQ.data;
    if (!m) return null;
    const traces: Plotly.Data[] = [
      {
        type: "scatter",
        mode: "lines",
        name: "Ideal calibration",
        x: [0, 1],
        y: [0, 1],
        line: { color: palette.muted, width: 1, dash: "dot" },
        hoverinfo: "skip",
      },
      ...["xgboost_calibrated", "xgboost_tuned_uncal", "logistic_regression"].map((k, idx) => {
        const meta = CURVE_SERIES.find((c) => c.key === k)!;
        const pts = m.calibration_curves[k] ?? [];
        const color = idx === 0 ? palette.ink : idx === 1 ? palette.warning : palette.slate;
        return {
          type: "scatter" as const,
          mode: "lines+markers" as const,
          name: meta.label,
          x: pts.map((p) => p.predicted),
          y: pts.map((p) => p.observed),
          line: { color, width: idx === 0 ? 2.4 : 1.6 },
          marker: { size: 6, color },
        };
      }),
    ];
    return {
      data: traces,
      layout: {
        height: 350,
        margin: { t: 12, r: 16, l: 48, b: 60 },
        legend: { orientation: "h" as const, y: -0.25, font: { size: 10.5, color: palette.ink } },
        xaxis: { title: { text: "Mean Predicted Probability", font: { size: 11, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.axis }, range: [0, 1] as [number, number], automargin: true },
        yaxis: { title: { text: "Observed Default Rate", font: { size: 11, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.axis }, range: [0, 1] as [number, number], automargin: true },
        hoverlabel: { bgcolor: palette.tooltipBg, bordercolor: palette.tooltipBorder, font: { color: palette.ink, size: 11 } },
      },
    };
  }, [metricsQ.data, palette]);

  if (!metricsQ.data) {
    return <div className="sheet p-10 text-center text-sm text-[var(--muted)]">Loading evaluation metrics…</div>;
  }

  const m = metricsQ.data;
  const prod = m.models.find((x) => x.is_production)!;
  const cmModel = m.models.find((x) => x.id === cmModelId) ?? prod;
  const cm = cmModel.confusion_matrix;

  const cvKeys = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"] as const;
  const cvLabels: Record<(typeof cvKeys)[number], string> = {
    roc_auc: "ROC-AUC",
    pr_auc: "PR-AUC",
    accuracy: "Accuracy",
    precision: "Precision",
    recall: "Recall",
    f1: "F1",
  };
  const cvData = cvKeys.map((k) => ({
    metric: cvLabels[k],
    lr: Number((m.cross_validation.logistic_regression[k].mean * 100).toFixed(2)),
    lrStd: Number((m.cross_validation.logistic_regression[k].std * 100).toFixed(2)),
    xgb: Number((m.cross_validation.xgboost_cv_config[k].mean * 100).toFixed(2)),
    xgbStd: Number((m.cross_validation.xgboost_cv_config[k].std * 100).toFixed(2)),
  }));

  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="font-serif-editorial text-3xl font-medium tracking-tight text-[var(--ink)] sm:text-[2.2rem]">
          Model Evaluation &amp; Calibration
        </h1>
        <p className="mt-1 text-sm text-[var(--muted)]">
          Exact stratified holdout split (<span className="font-mono-num">{formatNumber(m.evaluation_split.test_rows)}</span> rows).
          Metrics marked <span className="font-medium text-[var(--warning)]">*</span> use the notebook cutoff <span className="font-mono-num">0.696</span> tuned on <span className="font-mono-num">y_test</span>.
        </p>
      </div>


      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        {[
          ["ROC-AUC", prod.roc_auc.toFixed(4), "X_test holdout"],
          ["PR-AUC", prod.pr_auc.toFixed(4), "Avg precision"],
          ["Brier Score", prod.brier_score.toFixed(4), "Platt calibrated"],
          ["Accuracy*", formatPct(prod.accuracy, 2), "cutoff 0.696"],
          ["F1 Score*", prod.f1.toFixed(4), "cutoff 0.696"],
          ["Precision*", formatPct(prod.precision, 2), `recall ${formatPct(prod.recall, 1)}`],
        ].map(([lbl, val, note]) => (
          <div key={lbl} className="sheet px-5 py-4">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">{lbl}</div>
            <div className="font-mono-num mt-1.5 text-2xl font-semibold tracking-tight text-[var(--ink)]">{val}</div>
            <div className="mt-0.5 text-[11px] text-[var(--muted)]">{note}</div>
          </div>
        ))}
      </div>


      <div className="sheet p-6 sm:p-7">
        <div className="flex flex-wrap items-center gap-x-7 gap-y-1 border-b border-[var(--border)]">
          {(
            [
              ["curves", "ROC & PR Curves"],
              ["calibration", "Calibration"],
              ["confusion", "Confusion Matrix"],
              ["threshold", "Threshold Explorer"],
              ["cv", "5-Fold CV"],
            ] as Array<[EvalTab, string]>
          ).map(([id, label]) => (
            <button key={id} type="button" className="tab-line" data-active={tab === id} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </div>

        <div className="mt-6 min-h-[370px]">
          {tab === "curves" && (
            <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
              <div className="min-w-0">
                <p className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">ROC Curve</p>
                {rocPlotly && <PlotlyChart data={rocPlotly.data} layout={rocPlotly.layout} />}
              </div>
              <div className="min-w-0">
                <p className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">Precision–Recall Curve</p>
                {prPlotly && <PlotlyChart data={prPlotly.data} layout={prPlotly.layout} />}
              </div>
            </div>
          )}

          {tab === "calibration" && (
            <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
              <div className="min-w-0">
                <p className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                  Reliability Diagram (Platt Sigmoid)
                </p>
                {calPlotly && <PlotlyChart data={calPlotly.data} layout={calPlotly.layout} />}
              </div>
              <div className="min-w-0">
                <p className="mb-1 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                  Predicted Probability Distribution (X_test)
                </p>
                <div className="h-[340px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m.probability_histogram} margin={{ top: 14, right: 12, left: -10, bottom: 26 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} vertical={false} />
                      <XAxis dataKey="bin" angle={-35} textAnchor="end" tick={{ fontSize: 10, fill: palette.axis }} />
                      <YAxis tick={{ fontSize: 10.5, fill: palette.axis }} />
                      <Tooltip contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                      <Bar dataKey="count" name="Records" fill={palette.ink} fillOpacity={0.85} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {tab === "confusion" && (
            <div className="grid grid-cols-1 gap-10 lg:grid-cols-2">
              <div>
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Confusion Matrix
                  </span>
                  <select aria-label="Select model" value={cmModelId} onChange={(e) => setCmModelId(e.target.value)} className="field-input max-w-[240px] text-xs">
                    {m.models.map((mod) => (
                      <option key={mod.id} value={mod.id}>{mod.name}</option>
                    ))}
                  </select>
                </div>
                <div className="grid grid-cols-3 overflow-hidden rounded-lg border border-[var(--border)] text-center text-xs">
                  <div className="border-r border-b border-[var(--border)] bg-[var(--surface-subtle)]/50 p-3" />
                  <div className="border-r border-b border-[var(--border)] bg-[var(--surface-subtle)]/50 p-3 text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Predicted 1
                  </div>
                  <div className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/50 p-3 text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Predicted 0
                  </div>
                  <div className="border-r border-b border-[var(--border)] bg-[var(--surface-subtle)]/50 p-4 text-left text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Actual 1
                  </div>
                  <div className="border-r border-b border-[var(--border)] bg-[var(--positive-subtle)] p-5">
                    <div className="font-mono-num text-2xl font-semibold text-[var(--positive)]">{formatNumber(cm.tp)}</div>
                    <div className="mt-0.5 text-[11px] text-[var(--muted)]">True Positive</div>
                  </div>
                  <div className="border-b border-[var(--border)] p-5">
                    <div className="font-mono-num text-2xl font-semibold text-[var(--negative)]">{formatNumber(cm.fn)}</div>
                    <div className="mt-0.5 text-[11px] text-[var(--muted)]">False Negative</div>
                  </div>
                  <div className="border-r border-[var(--border)] bg-[var(--surface-subtle)]/50 p-4 text-left text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Actual 0
                  </div>
                  <div className="border-r border-[var(--border)] p-5">
                    <div className="font-mono-num text-2xl font-semibold text-[var(--warning)]">{formatNumber(cm.fp)}</div>
                    <div className="mt-0.5 text-[11px] text-[var(--muted)]">False Positive</div>
                  </div>
                  <div className="bg-[var(--surface-subtle)]/60 p-5">
                    <div className="font-mono-num text-2xl font-semibold text-[var(--ink)]">{formatNumber(cm.tn)}</div>
                    <div className="mt-0.5 text-[11px] text-[var(--muted)]">True Negative</div>
                  </div>
                </div>
              </div>

              <div>
                <p className="mb-4 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                  Errors by Loan Grade (cutoff {(m.error_analysis.threshold_used * 100).toFixed(1)}%)
                </p>
                <div className="h-[290px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={m.error_analysis.by_grade} margin={{ top: 6, right: 12, left: -12, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} vertical={false} />
                      <XAxis dataKey="grade" tick={{ fontSize: 11, fill: palette.axis }} />
                      <YAxis tick={{ fontSize: 10.5, fill: palette.axis }} />
                      <Tooltip contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="fp" name="False Positives" fill={palette.warning} maxBarSize={26} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                      <Bar dataKey="fn" name="False Negatives" fill={palette.negative} maxBarSize={26} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {tab === "threshold" && (
            <div className="flex flex-col gap-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="w-full max-w-md">
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="font-medium text-[var(--muted)]">Probe classification cutoff</span>
                    <span className="font-mono-num font-semibold text-[var(--ink)]">{thresh.toFixed(2)}</span>
                  </div>
                  <RangeSlider min={0.05} max={0.95} step={0.01} value={[thresh]} onValueChange={([v]) => setThresh(Number(v.toFixed(2)))} />
                </div>
                {sweepPoint && (
                  <div className="flex flex-wrap gap-5 font-mono-num text-xs">
                    <span>P <strong>{formatPct(sweepPoint.precision, 1)}</strong></span>
                    <span>R <strong>{formatPct(sweepPoint.recall, 1)}</strong></span>
                    <span>F1 <strong>{sweepPoint.f1.toFixed(4)}</strong></span>
                    <span className="text-[var(--muted)]">TP {sweepPoint.tp} · FP {sweepPoint.fp} · FN {sweepPoint.fn}</span>
                  </div>
                )}
              </div>

              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={m.threshold_sweep} margin={{ top: 24, right: 16, left: -10, bottom: 14 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} />
                    <XAxis dataKey="threshold" interval={4} tick={{ fontSize: 10.5, fill: palette.axis }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10.5, fill: palette.axis }} />
                    <ReferenceLine x={Number(m.saved_threshold.toFixed(2))} stroke={palette.warning} strokeDasharray="3 3" label={{ value: "saved 0.70", position: "top", fill: palette.warning, fontSize: 10.5 }} />
                    <ReferenceLine x={thresh} stroke={palette.ink} />
                    <Tooltip contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="precision" name="Precision" stroke={palette.ink} dot={false} strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="recall" name="Recall" stroke={palette.negative} dot={false} strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="f1" name="F1" stroke={palette.positive} dot={false} strokeWidth={2.4} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {tab === "cv" && (
            <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
              <div className="h-[310px] lg:col-span-7">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cvData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} vertical={false} />
                    <XAxis dataKey="metric" tick={{ fontSize: 11, fill: palette.axis }} />
                    <YAxis domain={[45, 100]} unit="%" tick={{ fontSize: 10.5, fill: palette.axis }} />
                    <Tooltip contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="lr" name="Logistic Reg." fill={palette.slate} maxBarSize={26} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="xgb" name="XGBoost CV" fill={palette.ink} maxBarSize={26} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto lg:col-span-5">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-strong)] text-[11px] uppercase tracking-wider text-[var(--muted)]">
                      <th className="py-2.5 font-medium">Metric</th>
                      <th className="py-2.5 text-right font-medium">LR <span className="normal-case">(μ ± σ)</span></th>
                      <th className="py-2.5 text-right font-medium">XGB <span className="normal-case">(μ ± σ)</span></th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {cvData.map((r) => (
                      <tr key={r.metric}>
                        <td className="py-2.5 font-medium text-[var(--ink)]">{r.metric}</td>
                        <td className="font-mono-num py-2.5 text-right text-[var(--muted)]">{r.lr.toFixed(2)}% ± {r.lrStd.toFixed(2)}</td>
                        <td className="font-mono-num py-2.5 text-right font-medium text-[var(--ink)]">{r.xgb.toFixed(2)}% ± {r.xgbStd.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>


      <div className="sheet overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-6 py-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
            Model Comparison Table (X_test, n = {formatNumber(m.evaluation_split.test_rows)})
          </h2>
          <span className="chip chip-warning">* Threshold tuned on test set</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/70 text-[11px] uppercase tracking-wider text-[var(--muted)]">
                <th className="px-6 py-3 font-medium">Model</th>
                <th className="px-3 py-3 text-right font-medium">Cutoff</th>
                <th className="px-3 py-3 text-right font-medium">Accuracy</th>
                <th className="px-3 py-3 text-right font-medium">Precision</th>
                <th className="px-3 py-3 text-right font-medium">Recall</th>
                <th className="px-3 py-3 text-right font-medium">F1</th>
                <th className="px-3 py-3 text-right font-medium">ROC-AUC</th>
                <th className="px-3 py-3 text-right font-medium">PR-AUC</th>
                <th className="px-6 py-3 text-right font-medium">Brier</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {m.models.map((mod) => (
                <tr
                  key={mod.id}
                  className={
                    mod.is_production
                      ? "bg-[var(--surface-subtle)]/80 font-medium text-[var(--ink)]"
                      : "text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)]/40"
                  }
                >
                  <td className="px-6 py-3">
                    {mod.name}
                    {mod.is_optimistic && <span className="ml-1 text-[var(--warning)]">*</span>}
                  </td>
                  <td className="font-mono-num px-3 py-3 text-right">{mod.threshold.toFixed(3)}</td>
                  <td className="font-mono-num px-3 py-3 text-right">{formatPct(mod.accuracy, 2)}</td>
                  <td className="font-mono-num px-3 py-3 text-right">{formatPct(mod.precision, 2)}</td>
                  <td className="font-mono-num px-3 py-3 text-right">{formatPct(mod.recall, 2)}</td>
                  <td className="font-mono-num px-3 py-3 text-right">{mod.f1.toFixed(4)}</td>
                  <td className="font-mono-num px-3 py-3 text-right">{mod.roc_auc.toFixed(4)}</td>
                  <td className="font-mono-num px-3 py-3 text-right">{mod.pr_auc.toFixed(4)}</td>
                  <td className="font-mono-num px-6 py-3 text-right">{mod.brier_score.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>


      <details className="sheet px-6 py-4">
        <summary className="cursor-pointer select-none text-xs font-semibold uppercase tracking-wider text-[var(--muted)] hover:text-[var(--ink)]">
          Notebook audit notes ({m.methodological_audit.length})
        </summary>
        <ul className="mt-4 grid grid-cols-1 gap-x-10 gap-y-3 text-xs leading-relaxed text-[var(--ink-secondary)] md:grid-cols-2">
          {m.methodological_audit.map((a) => (
            <li key={a.title}>
              <strong className="font-semibold text-[var(--ink)]">{a.title}.</strong>{" "}
              <span className="text-[var(--muted)]">{a.detail}</span>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}
