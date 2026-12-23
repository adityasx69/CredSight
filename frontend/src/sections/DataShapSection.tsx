import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart,
  Bar,
  ComposedChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { api } from "@/services/api";
import { useChartColors } from "@/hooks/useChartColors";
import { formatNumber } from "@/lib/utils";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

type DataTab = "importance" | "beeswarm" | "dependence" | "dataset" | "corr" | "limits";

function seededJitter(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x) - 0.5;
}

export function InsightsPage() {
  const palette = useChartColors();
  const shapQ = useQuery({ queryKey: ["global-shap"], queryFn: api.globalShap });
  const dsQ = useQuery({ queryKey: ["dataset"], queryFn: api.dataset });

  const [tab, setTab] = useState<DataTab>("beeswarm");
  const [impMode, setImpMode] = useState<"grouped" | "encoded">("grouped");
  const [depFeature, setDepFeature] = useState("loan_percent_income");
  const [colorBy, setColorBy] = useState("loan_grade");
  const [numFeature, setNumFeature] = useState("loan_percent_income");
  const [catFeature, setCatFeature] = useState("loan_grade");

  const beeswarmPlotly = useMemo(() => {
    const gs = shapQ.data;
    if (!gs) return null;
    const features = [...gs.grouped_importance].reverse();
    const x: number[] = [];
    const y: number[] = [];
    const c: number[] = [];
    const text: string[] = [];
    features.forEach((f, fIdx) => {
      const b = gs.beeswarm[f.feature];
      if (!b) return;
      for (let i = 0; i < b.shap_values.length; i++) {
        x.push(b.shap_values[i]);
        y.push(fIdx + seededJitter(fIdx * 1000 + i) * 0.54);
        c.push(b.color_norm[i]);
        text.push(
          `<b>${f.label}</b><br>Value: ${b.feature_values[i] ?? "Missing"}<br>SHAP: ${
            b.shap_values[i] >= 0 ? "+" : ""
          }${b.shap_values[i].toFixed(3)} log-odds`
        );
      }
    });
    return {
      data: [
        {
          type: "scatter" as const,
          mode: "markers" as const,
          x,
          y,
          text,
          hoverinfo: "text" as const,
          marker: {
            size: 5,
            opacity: 0.74,
            color: c,
            colorscale: [
              [0, palette.positive],
              [0.5, palette.slate],
              [1, palette.negative],
            ] as Plotly.ColorScale,
            colorbar: {
              title: { text: "Value", font: { size: 10, color: palette.muted } },
              tickvals: [0, 1],
              ticktext: ["Low", "High"],
              tickfont: { size: 10, color: palette.axis },
              thickness: 12,
              len: 0.6,
            },
          },
        },
      ],
      layout: {
        height: 400,
        margin: { t: 14, r: 58, l: 16, b: 48 },
        xaxis: {
          title: { text: "SHAP value (log-odds margin)", font: { size: 11.5, color: palette.muted } },
          gridcolor: palette.grid,
          zerolinecolor: palette.axis,
          tickfont: { size: 10.5, color: palette.axis },
          automargin: true,
        },
        yaxis: {
          tickvals: features.map((_, i) => i),
          ticktext: features.map((f) => f.label),
          gridcolor: palette.grid,
          tickfont: { size: 11.5, color: palette.ink },
          automargin: true,
        },
        hoverlabel: { bgcolor: palette.tooltipBg, bordercolor: palette.tooltipBorder, font: { color: palette.ink, size: 11 } },
      },
    };
  }, [shapQ.data, palette]);

  const depPlotly = useMemo(() => {
    const gs = shapQ.data;
    if (!gs) return null;
    const dep = gs.dependence[depFeature];
    if (!dep) return null;
    const fInfo = gs.grouped_importance.find((f) => f.feature === depFeature);
    const isCat = fInfo?.type === "categorical";
    const featLabel = fInfo?.label ?? depFeature;
    const colorVals =
      colorBy === "__target__"
        ? gs.sample_meta.actual_default
        : gs.beeswarm[colorBy]?.color_norm ?? dep.color_norm;
    const colorLabel =
      colorBy === "__target__"
        ? "Default"
        : gs.grouped_importance.find((f) => f.feature === colorBy)?.short_label ?? colorBy;

    return {
      data: [
        {
          type: isCat ? "box" : "scatter",
          mode: isCat ? undefined : "markers",
          x: isCat ? dep.x.map((v) => String(v ?? "Missing")) : dep.x.map((v) => (v == null ? null : Number(v))),
          y: dep.y,
          boxpoints: isCat ? "all" : undefined,
          jitter: isCat ? 0.35 : undefined,
          pointpos: isCat ? 0 : undefined,
          marker: isCat
            ? { size: 4.5, color: palette.ink, opacity: 0.42 }
            : {
                size: 5.5,
                opacity: 0.75,
                color: colorVals,
                colorscale: [
                  [0, palette.positive],
                  [0.5, palette.slate],
                  [1, palette.negative],
                ],
                colorbar: {
                  title: { text: colorLabel, font: { size: 10, color: palette.muted } },
                  tickvals: [0, 1],
                  ticktext: colorBy === "__target__" ? ["0", "1"] : ["Low", "High"],
                  tickfont: { size: 10, color: palette.axis },
                  thickness: 12,
                  len: 0.6,
                },
              },
          line: isCat ? { color: palette.ink, width: 1.25 } : undefined,
        } as Plotly.Data,
      ],
      layout: {
        height: 410,
        margin: { t: 14, r: 58, l: 16, b: 48 },
        xaxis: { title: { text: featLabel, font: { size: 11.5, color: palette.muted } }, gridcolor: palette.grid, tickfont: { size: 10.5, color: palette.ink }, automargin: true },
        yaxis: { title: { text: "SHAP (log-odds)", font: { size: 11.5, color: palette.muted } }, gridcolor: palette.grid, zerolinecolor: palette.axis, tickfont: { size: 10.5, color: palette.axis }, automargin: true },
        hoverlabel: { bgcolor: palette.tooltipBg, bordercolor: palette.tooltipBorder, font: { color: palette.ink, size: 11 } },
      },
    };
  }, [shapQ.data, depFeature, colorBy, palette]);

  const corrPlotly = useMemo(() => {
    const ds = dsQ.data;
    if (!ds) return null;
    const { labels, matrix } = ds.correlation;
    return {
      data: [
        {
          type: "heatmap" as const,
          z: matrix,
          x: labels,
          y: labels,
          zmin: -1,
          zmax: 1,
          colorscale: (palette.isDark
            ? [
                [0, "#63b28c"],
                [0.5, "#201e1b"],
                [1, "#e07158"],
              ]
            : [
                [0, "#bed6ca"],
                [0.5, "#f7f5f0"],
                [1, "#e8c3bb"],
              ]) as Plotly.ColorScale,
          text: matrix.map((r) => r.map((v) => v.toFixed(2))) as unknown as string[],
          texttemplate: "%{text}",
          textfont: { size: 11, color: palette.ink },
          colorbar: { tickfont: { size: 10.5, color: palette.axis }, thickness: 12 },
        },
      ],
      layout: {
        height: 440,
        margin: { t: 14, r: 44, l: 16, b: 68 },
        xaxis: { tickangle: -28, tickfont: { size: 11, color: palette.ink }, automargin: true },
        yaxis: { autorange: "reversed" as const, tickfont: { size: 11, color: palette.ink }, automargin: true },
      },
    };
  }, [dsQ.data, palette]);

  if (!shapQ.data || !dsQ.data) {
    return <div className="sheet p-10 text-center text-sm text-[var(--muted)]">Loading global SHAP and dataset analytics…</div>;
  }

  const gs = shapQ.data;
  const ds = dsQ.data;
  const impData: Array<{ name: string; value: number; share: number | null }> =
    impMode === "grouped"
      ? gs.grouped_importance.map((f) => ({ name: f.label, value: Number(f.mean_abs_shap.toFixed(4)), share: f.share_pct }))
      : gs.encoded_importance.slice(0, 16).map((f) => ({ name: f.label, value: Number(f.mean_abs_shap.toFixed(4)), share: null }));

  const numDist = ds.numeric_distributions[numFeature];
  const histData = numDist.bins.map((b) => ({
    label:
      numFeature === "person_income" || numFeature === "loan_amnt"
        ? `$${Math.round(b.bin_start / 1000)}k`
        : numFeature === "loan_percent_income"
          ? `${(b.bin_start * 100).toFixed(0)}%`
          : b.bin_start.toFixed(1),
    nonDefault: b.non_default,
    default: b.default,
    defaultRate: b.default_rate,
  }));
  const catData = ds.categorical_stats[catFeature];

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="font-serif-editorial text-3xl font-medium tracking-tight text-[var(--ink)] sm:text-[2.2rem]">
            Global SHAP &amp; Dataset Insights
          </h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            Precomputed exact 5-fold TreeSHAP explanations across <span className="font-mono-num">6,305</span> holdout rows and full EDA for <code className="font-mono-num text-xs">credit_risk_dataset.csv</code>.
          </p>
        </div>
      </div>


      <div className="sheet p-6 sm:p-7">
        <div className="flex flex-wrap items-center gap-x-7 gap-y-1 border-b border-[var(--border)]">
          {(
            [
              ["beeswarm", "Beeswarm"],
              ["importance", "Importance"],
              ["dependence", "Dependence"],
              ["dataset", "Dataset & EDA"],
              ["corr", "Correlations"],
              ["limits", "Limitations"],
            ] as Array<[DataTab, string]>
          ).map(([id, label]) => (
            <button key={id} type="button" className="tab-line" data-active={tab === id} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </div>

        <div className="mt-6 min-h-[450px]">
          {tab === "beeswarm" && (
            <div>
              <p className="mb-3 text-xs text-[var(--muted)]">
                Stratified sample of {gs.sample_rows} holdout rows. Horizontal position shows log-odds impact; color encodes feature value from low (pine) to high (terracotta).
              </p>
              {beeswarmPlotly && <PlotlyChart data={beeswarmPlotly.data} layout={beeswarmPlotly.layout} />}
            </div>
          )}

          {tab === "importance" && (
            <div>
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted)]">
                <span className="font-mono-num">
                  Exact 5-fold TreeSHAP on X_test · baseline {gs.base_value.toFixed(4)} log-odds
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setImpMode("grouped")}
                    className={impMode === "grouped" ? "font-semibold text-[var(--ink)] underline underline-offset-4 cursor-pointer" : "hover:text-[var(--ink)] cursor-pointer"}
                  >
                    Grouped (11)
                  </button>
                  <span className="opacity-40">/</span>
                  <button
                    type="button"
                    onClick={() => setImpMode("encoded")}
                    className={impMode === "encoded" ? "font-semibold text-[var(--ink)] underline underline-offset-4 cursor-pointer" : "hover:text-[var(--ink)] cursor-pointer"}
                  >
                    Encoded Top 16
                  </button>
                </div>
              </div>
              <div style={{ width: "100%", height: Math.max(320, impData.length * 30 + 44) }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={impData} layout="vertical" margin={{ top: 4, right: 28, left: 6, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11, fill: palette.axis }} />
                    <YAxis type="category" dataKey="name" width={165} tick={{ fontSize: 11.5, fill: palette.ink }} axisLine={false} tickLine={false} />
                    <Tooltip
                      formatter={(v: unknown, _n: unknown, p: { payload?: { share?: number | null } }) => [
                        p?.payload?.share != null ? `${Number(v).toFixed(4)} log-odds (${p.payload.share}%)` : `${Number(v).toFixed(4)} log-odds`,
                        "Mean |SHAP|",
                      ]}
                      contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }}
                    />
                    <Bar dataKey="value" fill={palette.ink} fillOpacity={0.86} maxBarSize={18} radius={[0, 2, 2, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {tab === "dependence" && (
            <div>
              <div className="mb-4 flex flex-wrap items-center gap-6">
                <label className="flex items-center gap-2 text-xs">
                  <span className="font-medium text-[var(--muted)]">Feature</span>
                  <select value={depFeature} onChange={(e) => setDepFeature(e.target.value)} className="field-input w-48 text-xs">
                    {gs.grouped_importance.map((f) => (
                      <option key={f.feature} value={f.feature}>{f.label}</option>
                    ))}
                  </select>
                </label>
                <label className="flex items-center gap-2 text-xs">
                  <span className="font-medium text-[var(--muted)]">Color by</span>
                  <select value={colorBy} onChange={(e) => setColorBy(e.target.value)} className="field-input w-44 text-xs">
                    <option value="__target__">Actual default (0/1)</option>
                    {gs.grouped_importance.map((f) => (
                      <option key={f.feature} value={f.feature}>{f.short_label}</option>
                    ))}
                  </select>
                </label>
              </div>
              {depPlotly && <PlotlyChart data={depPlotly.data} layout={depPlotly.layout} />}
            </div>
          )}

          {tab === "dataset" && (
            <div className="flex flex-col gap-8">
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                {[
                  ["Raw CSV", formatNumber(ds.cleaning_audit.raw_rows), "12 columns"],
                  ["Cleaned", formatNumber(ds.cleaning_audit.cleaned_rows), `${formatNumber(ds.cleaning_audit.total_rows_removed)} removed`],
                  ["Duplicates", formatNumber(ds.cleaning_audit.duplicate_rows_removed), "Exact matches"],
                  ["Dropped NaN emp.", formatNumber(ds.cleaning_audit.emp_length_missing_implicitly_dropped), "895 raw missing"],
                  ["Default Rate", `${ds.target_distribution.cleaned[1].pct}%`, "Cleaned target"],
                ].map(([l, v, sub]) => (
                  <div key={l} className="rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)]/60 px-4 py-3">
                    <div className="text-[11px] uppercase tracking-wider text-[var(--muted)]">{l}</div>
                    <div className="font-mono-num mt-1 text-xl font-semibold text-[var(--ink)]">{v}</div>
                    <div className="text-[11px] text-[var(--muted)]">{sub}</div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
                <div className="lg:col-span-7">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                      Distribution &amp; Default Rate
                    </span>
                    <select value={numFeature} onChange={(e) => setNumFeature(e.target.value)} className="field-input max-w-[200px] text-xs">
                      {ds.numeric_summary.map((n) => (
                        <option key={n.column} value={n.column}>{n.label}</option>
                      ))}
                    </select>
                  </div>
                  <div className="h-[280px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={histData} margin={{ top: 6, right: 12, left: -10, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} vertical={false} />
                        <XAxis dataKey="label" tick={{ fontSize: 10, fill: palette.axis }} />
                        <YAxis yAxisId="left" tick={{ fontSize: 10, fill: palette.axis }} />
                        <YAxis yAxisId="right" orientation="right" unit="%" domain={[0, 100]} tick={{ fontSize: 10, fill: palette.warning }} />
                        <Tooltip contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                        <Bar yAxisId="left" dataKey="nonDefault" stackId="a" name="Non-default" fill={palette.slate} fillOpacity={0.5} isAnimationActive={false} />
                        <Bar yAxisId="left" dataKey="default" stackId="a" name="Default" fill={palette.negative} fillOpacity={0.82} isAnimationActive={false} />
                        <Line yAxisId="right" type="monotone" dataKey="defaultRate" name="Default %" stroke={palette.warning} strokeWidth={2} dot={false} isAnimationActive={false} />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="lg:col-span-5">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                      Default Rate by Category
                    </span>
                    <select value={catFeature} onChange={(e) => setCatFeature(e.target.value)} className="field-input max-w-[180px] text-xs">
                      {Object.entries(ds.categorical_stats).map(([k, v]) => (
                        <option key={k} value={k}>{v.label}</option>
                      ))}
                    </select>
                  </div>
                  <div className="h-[280px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={catData.categories} margin={{ top: 6, right: 10, left: -12, bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} vertical={false} />
                        <XAxis dataKey="label" angle={-20} textAnchor="end" tick={{ fontSize: 10, fill: palette.axis }} />
                        <YAxis unit="%" tick={{ fontSize: 10, fill: palette.axis }} />
                        <Tooltip formatter={(v: unknown) => [`${Number(v).toFixed(2)}%`, "Default rate"]} contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                        <Bar dataKey="default_rate_pct" fill={palette.negative} fillOpacity={0.84} maxBarSize={36} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[600px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-strong)] bg-[var(--surface-subtle)]/70 text-[11px] uppercase tracking-wider text-[var(--muted)]">
                      <th className="px-4 py-2.5 font-medium">Feature</th>
                      <th className="px-3 py-2.5 text-right font-medium">Count</th>
                      <th className="px-3 py-2.5 text-right font-medium">Mean</th>
                      <th className="px-3 py-2.5 text-right font-medium">Std</th>
                      <th className="px-3 py-2.5 text-right font-medium">Median</th>
                      <th className="px-3 py-2.5 text-right font-medium">P99</th>
                      <th className="px-4 py-2.5 text-right font-medium">Max</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {ds.numeric_summary.map((n) => (
                      <tr key={n.column} className="hover:bg-[var(--surface-subtle)]/50">
                        <td className="px-4 py-2.5 font-medium text-[var(--ink)]">{n.label}</td>
                        <td className="font-mono-num px-3 py-2.5 text-right text-[var(--muted)]">{formatNumber(n.count)}</td>
                        <td className="font-mono-num px-3 py-2.5 text-right">{formatNumber(n.mean, 2)}</td>
                        <td className="font-mono-num px-3 py-2.5 text-right text-[var(--muted)]">{formatNumber(n.std, 2)}</td>
                        <td className="font-mono-num px-3 py-2.5 text-right font-semibold text-[var(--ink)]">{formatNumber(n.median, 2)}</td>
                        <td className="font-mono-num px-3 py-2.5 text-right">{formatNumber(n.p99, 2)}</td>
                        <td className="font-mono-num px-4 py-2.5 text-right">{formatNumber(n.max, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === "corr" && corrPlotly && (
            <PlotlyChart data={corrPlotly.data} layout={corrPlotly.layout} />
          )}

          {tab === "limits" && (
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
              {[
                {
                  title: "Representativeness",
                  points: [
                    "32,581 historical records; skewed young (median age 26).",
                    "No macro, geographic, or observation-date features.",
                  ],
                },
                {
                  title: "Leakage & Collinearity",
                  points: [
                    "loan_grade & loan_int_rate reflect lender underwriting outputs.",
                    "loan_percent_income is derived from loan_amnt / person_income.",
                  ],
                },
                {
                  title: "Fairness & Governance",
                  points: [
                    "Age, housing, and intent may act as socioeconomic proxies.",
                    "No disparate-impact testing or adverse-action reason codes.",
                  ],
                },
                {
                  title: "Imbalance & Calibration",
                  points: [
                    "21.6% default rate; scale_pos_weight=3.63 skews raw margins.",
                    "Platt sigmoid calibration restores probability interpretation.",
                  ],
                },
              ].map((grp) => (
                <div key={grp.title} className="rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)]/60 p-5">
                  <h4 className="font-serif-editorial text-xl font-medium text-[var(--ink)]">{grp.title}</h4>
                  <ul className="mt-2.5 flex flex-col gap-1.5 text-xs leading-relaxed text-[var(--muted)] list-disc pl-4">
                    {grp.points.map((pt) => (
                      <li key={pt}>{pt}</li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
