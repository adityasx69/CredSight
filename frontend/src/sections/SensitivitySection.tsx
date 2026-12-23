import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  Cell,
  Legend,
} from "recharts";
import { ArrowRight, Download, Loader2, RotateCcw, Upload } from "lucide-react";
import { api } from "@/services/api";
import { useDebounce } from "@/hooks/useDebounce";
import { useChartColors } from "@/hooks/useChartColors";
import type {
  BatchPredictResponse,
  CompareResponse,
  LoanApplication,
  SimulateResponse,
} from "@/types/api";
import {
  DEFAULT_ON_FILE_OPTIONS,
  HOME_OWNERSHIP_OPTIONS,
  LOAN_GRADE_OPTIONS,
  LOAN_INTENT_OPTIONS,
  downloadTextFile,
  formatCurrency,
  formatPct,
  formatSigned,
} from "@/lib/utils";
import { RangeSlider } from "@/components/ui/controls";
import { RiskScale } from "@/components/charts/RiskScale";

const SAMPLE_CSV = `person_age,person_income,person_home_ownership,person_emp_length,loan_intent,loan_grade,loan_amnt,loan_int_rate,loan_percent_income,cb_person_default_on_file,cb_person_cred_hist_length
34,90000,MORTGAGE,9,HOMEIMPROVEMENT,A,6000,7.5,0.07,N,10
27,39000,RENT,4,PERSONAL,C,7000,13.8,0.18,Y,7
23,28000,RENT,1,DEBTCONSOLIDATION,E,14000,16.8,0.50,Y,2
29,54000,MORTGAGE,8,DEBTCONSOLIDATION,A,7500,7.5,0.14,N,9
31,64000,OWN,6,VENTURE,B,8000,10.2,0.13,N,6
`;

type SensTab = "whatif" | "compare" | "batch";

export function SensitivityPage() {
  const palette = useChartColors();
  const samplesQ = useQuery({ queryKey: ["samples"], queryFn: api.samples });
  const [tab, setTab] = useState<SensTab>("whatif");

  const [baseId, setBaseId] = useState("borderline-personal");
  const [original, setOriginal] = useState<LoanApplication | null>(null);
  const [modified, setModified] = useState<LoanApplication | null>(null);
  const [simResult, setSimResult] = useState<SimulateResponse | null>(null);
  const [simLoading, setSimLoading] = useState(false);

  const [compareIds, setCompareIds] = useState<string[]>([
    "prime-homeowner",
    "borderline-personal",
    "high-burden-renter",
  ]);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);

  const fileRef = useRef<HTMLInputElement | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);
  const [batchError, setBatchError] = useState<string | null>(null);

  useEffect(() => {
    const list = samplesQ.data?.samples;
    if (!list?.length || original) return;
    const found = list.find((s) => s.id === baseId) ?? list[0];
    setBaseId(found.id);
    setOriginal({ ...found.data });
    setModified({ ...found.data });
  }, [samplesQ.data, original, baseId]);

  const debouncedMod = useDebounce(modified, 240);

  useEffect(() => {
    if (!original || !debouncedMod) return;
    let cancelled = false;
    setSimLoading(true);
    api
      .simulate(original, debouncedMod, "grouped")
      .then((res) => {
        if (!cancelled) setSimResult(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setSimLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [original, debouncedMod]);

  useEffect(() => {
    if (tab !== "compare" || !samplesQ.data?.samples) return;
    const list = samplesQ.data.samples;
    const profiles = compareIds
      .map((id) => list.find((s) => s.id === id))
      .filter((x): x is NonNullable<typeof x> => Boolean(x))
      .map((s) => ({ id: s.id, label: s.name, application: s.data }));
    if (profiles.length < 2) return;
    api.compare(profiles, "grouped").then(setCompareResult).catch(() => {});
  }, [tab, compareIds, samplesQ.data]);

  const batchMut = useMutation({
    mutationFn: (f: File) => api.batchPredict(f),
    onSuccess: (data) => {
      setBatchResult(data);
      setBatchError(null);
    },
    onError: (err: Error) => setBatchError(err.message),
  });

  const updateMod = <K extends keyof LoanApplication>(key: K, value: LoanApplication[K]) => {
    setModified((prev) => {
      if (!prev) return prev;
      const next = { ...prev, [key]: value };
      if (key === "person_income" || key === "loan_amnt") {
        const inc = key === "person_income" ? Number(value) : next.person_income;
        const amt = key === "loan_amnt" ? Number(value) : next.loan_amnt;
        next.loan_percent_income = inc > 0 && amt > 0 ? Number((amt / inc).toFixed(2)) : 0;
      }
      return next;
    });
  };

  const samples = samplesQ.data?.samples ?? [];
  const deltaData =
    simResult?.contribution_deltas.slice(0, 10).map((d) => ({
      name: d.label,
      delta: Number(d.delta_shap.toFixed(4)),
      origDisplay: d.original_display,
      modDisplay: d.modified_display,
    })) ?? [];

  const ppDelta = simResult?.probability_delta_pp ?? 0;

  const compareColors = [palette.positive, palette.warning, palette.negative];
  const compareChartData = (() => {
    if (!compareResult) return [];
    const keys = new Map<string, string>();
    compareResult.profiles.forEach((p) => p.contributions.forEach((c) => keys.set(c.feature, c.label)));
    return Array.from(keys.entries())
      .map(([feature, label]) => {
        const row: Record<string, string | number> = { name: label };
        let maxAbs = 0;
        compareResult.profiles.forEach((p) => {
          const val = p.contributions.find((c) => c.feature === feature)?.shap_value ?? 0;
          row[p.id] = Number(val.toFixed(3));
          maxAbs = Math.max(maxAbs, Math.abs(val));
        });
        return { row, maxAbs };
      })
      .sort((a, b) => b.maxAbs - a.maxAbs)
      .slice(0, 9)
      .map((x) => x.row);
  })();

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
        <div>
          <h1 className="font-serif-editorial text-3xl font-medium tracking-tight text-[var(--ink)] sm:text-[2rem]">
            Sensitivity &amp; Batch Scoring
          </h1>
          <p className="mt-1 text-sm text-[var(--muted)]">
            Stress-test synthetic profiles with live sliders, compare applications side-by-side, or score a CSV batch.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-6 border-b border-[var(--border)]">
          {(
            [
              ["whatif", "What-If Simulator"],
              ["compare", "Compare Profiles"],
              ["batch", "Batch CSV"],
            ] as Array<[SensTab, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className="tab-line"
              data-active={tab === id}
              onClick={() => setTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>


      {tab === "whatif" && original && modified && (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="sheet flex flex-col gap-4 p-5 sm:p-6 xl:col-span-5">
            <div className="flex items-center justify-between gap-3 border-b border-[var(--border)] pb-3">
              <div className="flex-1">
                <label htmlFor="base_profile" className="mb-1 block text-[11px] uppercase tracking-wider text-[var(--muted)]">
                  Base Profile
                </label>
                <select
                  id="base_profile"
                  value={baseId}
                  onChange={(e) => {
                    const found = samples.find((s) => s.id === e.target.value);
                    if (!found) return;
                    setBaseId(found.id);
                    setOriginal({ ...found.data });
                    setModified({ ...found.data });
                  }}
                  className="field-input"
                >
                  {samples.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                onClick={() => setModified({ ...original })}
                className="mt-5 inline-flex h-[2.4rem] items-center gap-1.5 rounded-md border border-[var(--border)] px-3 text-xs font-medium text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>

            <div className="flex flex-col gap-3">
              <div>
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-[var(--ink-secondary)]">Annual Income</span>
                  <span className="font-mono-num font-medium text-[var(--ink)]">
                    {formatCurrency(modified.person_income)}
                  </span>
                </div>
                <RangeSlider min={10000} max={200000} step={1000} value={[modified.person_income]} onValueChange={([v]) => updateMod("person_income", v)} />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-[var(--ink-secondary)]">Loan Amount</span>
                  <span className="font-mono-num font-medium text-[var(--ink)]">
                    {formatCurrency(modified.loan_amnt)}{" "}
                    <span className="text-[var(--muted)]">({(modified.loan_percent_income * 100).toFixed(0)}%)</span>
                  </span>
                </div>
                <RangeSlider min={1000} max={35000} step={500} value={[modified.loan_amnt]} onValueChange={([v]) => updateMod("loan_amnt", v)} />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-[var(--ink-secondary)]">Interest Rate</span>
                  <span className="font-mono-num font-medium text-[var(--ink)]">
                    {modified.loan_int_rate.toFixed(2)}%
                  </span>
                </div>
                <RangeSlider min={5.4} max={23.5} step={0.1} value={[modified.loan_int_rate]} onValueChange={([v]) => updateMod("loan_int_rate", Number(v.toFixed(2)))} />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-[var(--ink-secondary)]">Employment Length</span>
                  <span className="font-mono-num font-medium text-[var(--ink)]">
                    {modified.person_emp_length} yrs
                  </span>
                </div>
                <RangeSlider min={0} max={Math.min(30, modified.person_age)} step={1} value={[modified.person_emp_length]} onValueChange={([v]) => updateMod("person_emp_length", v)} />
              </div>

              <div className="grid grid-cols-2 gap-3.5 border-t border-[var(--border)] pt-4">
                <label className="block">
                  <span className="mb-1 block text-xs font-medium text-[var(--muted)]">Loan Grade</span>
                  <select className="field-input" value={modified.loan_grade} onChange={(e) => updateMod("loan_grade", e.target.value as LoanApplication["loan_grade"])}>
                    {LOAN_GRADE_OPTIONS.map((g) => (
                      <option key={g} value={g}>Grade {g}</option>
                    ))}
                  </select>
                </label>
                <label className="block">
                  <span className="mb-1 block text-xs font-medium text-[var(--muted)]">Housing</span>
                  <select className="field-input" value={modified.person_home_ownership} onChange={(e) => updateMod("person_home_ownership", e.target.value as LoanApplication["person_home_ownership"])}>
                    {HOME_OWNERSHIP_OPTIONS.map((o) => (
                      <option key={o.value} value={o.value}>{o.label}</option>
                    ))}
                  </select>
                </label>
                <label className="block">
                  <span className="mb-1 block text-xs font-medium text-[var(--muted)]">Purpose</span>
                  <select className="field-input" value={modified.loan_intent} onChange={(e) => updateMod("loan_intent", e.target.value as LoanApplication["loan_intent"])}>
                    {LOAN_INTENT_OPTIONS.map((o) => (
                      <option key={o.value} value={o.value}>{o.label}</option>
                    ))}
                  </select>
                </label>
                <label className="block">
                  <span className="mb-1 block text-xs font-medium text-[var(--muted)]">Prior Default</span>
                  <select className="field-input" value={modified.cb_person_default_on_file} onChange={(e) => updateMod("cb_person_default_on_file", e.target.value as LoanApplication["cb_person_default_on_file"])}>
                    {DEFAULT_ON_FILE_OPTIONS.map((o) => (
                      <option key={o.value} value={o.value}>{o.label}</option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
          </div>

          <div className="sheet flex flex-col justify-between gap-4 p-5 sm:p-6 xl:col-span-7">
            {simResult && (
              <>
                <div className="grid grid-cols-1 items-center gap-4 sm:grid-cols-3">
                  <div className="rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)]/70 p-4">
                    <span className="text-[11px] uppercase tracking-wider text-[var(--muted)]">Original</span>
                    <div className="font-serif-editorial tabular-nums mt-1 text-4xl font-medium text-[var(--ink-secondary)]">
                      {formatPct(simResult.original_probability, 1)}
                    </div>
                    <span className="font-mono-num text-[11px] text-[var(--muted)]">
                      {simResult.original_classification}
                    </span>
                  </div>

                  <div className="flex flex-col items-center justify-center rounded-lg border border-[var(--border)] p-4 text-center">
                    <ArrowRight className="h-4 w-4 text-[var(--muted)]" />
                    <div
                      className="font-mono-num mt-1 text-2xl font-semibold"
                      style={{
                        color: Math.abs(ppDelta) < 0.05 ? "var(--muted)" : ppDelta > 0 ? "var(--negative)" : "var(--positive)",
                      }}
                    >
                      {ppDelta >= 0 ? "+" : ""}
                      {ppDelta.toFixed(1)} pp
                    </div>
                    <div className="font-mono-num text-[11px] text-[var(--muted)]">
                      Δ margin {formatSigned(simResult.margin_delta, 3)}
                      {simLoading ? " · updating" : ""}
                    </div>
                  </div>

                  <div className="rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)]/70 p-4">
                    <span className="text-[11px] uppercase tracking-wider text-[var(--muted)]">Modified</span>
                    <div
                      className="font-serif-editorial tabular-nums mt-1 text-4xl font-medium"
                      style={{ color: simResult.modified_prediction === 1 ? "var(--negative)" : "var(--ink)" }}
                    >
                      {formatPct(simResult.modified_probability, 1)}
                    </div>
                    <span className="font-mono-num text-[11px] text-[var(--muted)]">
                      {simResult.modified_classification}
                    </span>
                  </div>
                </div>

                <RiskScale
                  probability={simResult.modified_probability}
                  threshold={simResult.threshold}
                  comparisonProbability={simResult.original_probability}
                  comparisonLabel="orig"
                />

                <div>
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                      Δ SHAP Contributions (Modified − Original)
                    </span>
                    {simResult.changed_inputs.length === 0 && (
                      <button
                        type="button"
                        onClick={() => updateMod("loan_grade", modified.loan_grade === "A" ? "E" : "A")}
                        className="text-xs font-medium text-[var(--ink)] underline decoration-[var(--border-strong)] underline-offset-4 hover:decoration-[var(--ink)] cursor-pointer"
                      >
                        Try Grade {modified.loan_grade} → {modified.loan_grade === "A" ? "E" : "A"}
                      </button>
                    )}
                  </div>

                  {simResult.changed_inputs.length === 0 ? (
                    <div className="flex h-[200px] items-center justify-center rounded-lg border border-dashed border-[var(--border-strong)] bg-[var(--surface-subtle)]/50 px-6 text-center text-sm text-[var(--muted)]">
                      Adjust any control on the left to visualize contribution deltas.
                    </div>
                  ) : (
                    <div className="h-[235px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={deltaData} layout="vertical" margin={{ top: 4, right: 24, left: 6, bottom: 14 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} horizontal={false} />
                          <XAxis type="number" tick={{ fontSize: 11, fill: palette.axis }} axisLine={{ stroke: palette.grid }} tickLine={false} />
                          <YAxis type="category" dataKey="name" width={168} tick={{ fontSize: 11.5, fill: palette.ink }} axisLine={false} tickLine={false} />
                          <ReferenceLine x={0} stroke={palette.axis} />
                          <Tooltip
                            content={({ active, payload }) => {
                              if (!active || !payload?.length) return null;
                              const d = payload[0].payload as (typeof deltaData)[number];
                              return (
                                <div className="rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-2 text-xs shadow-sm">
                                  <div className="font-semibold text-[var(--ink)]">{d.name}</div>
                                  <div className="text-[var(--muted)]">{d.origDisplay} → {d.modDisplay}</div>
                                  <div className="font-mono-num mt-1 font-medium" style={{ color: d.delta >= 0 ? palette.negative : palette.positive }}>
                                    {formatSigned(d.delta, 4)} log-odds
                                  </div>
                                </div>
                              );
                            }}
                          />
                          <Bar dataKey="delta" maxBarSize={16} radius={[2, 2, 2, 2]} isAnimationActive={false}>
                            {deltaData.map((entry) => (
                              <Cell
                                key={entry.name}
                                fill={Math.abs(entry.delta) < 1e-4 ? palette.slate : entry.delta > 0 ? palette.negative : palette.positive}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      )}


      {tab === "compare" && (
        <div className="flex flex-col gap-6">
          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            {compareIds.map((id, idx) => {
              const evalP = compareResult?.profiles.find((p) => p.id === id);
              return (
                <div key={idx} className="sheet flex min-w-0 flex-col gap-4 p-5">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-num text-[11px] uppercase tracking-wider text-[var(--muted)]">
                      Profile {idx + 1}
                    </span>
                    <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: compareColors[idx % compareColors.length] }} />
                  </div>
                  <select
                    className="field-input"
                    value={id}
                    onChange={(e) => setCompareIds((prev) => prev.map((cur, i) => (i === idx ? e.target.value : cur)))}
                  >
                    {samples.map((s) => (
                      <option key={s.id} value={s.id}>{s.name}</option>
                    ))}
                  </select>
                  {evalP && (
                    <>
                      <div className="flex items-baseline justify-between gap-2">
                        <span
                          className="font-serif-editorial tabular-nums text-4xl font-medium"
                          style={{ color: evalP.default_prediction === 1 ? "var(--negative)" : "var(--ink)" }}
                        >
                          {formatPct(evalP.default_probability, 1)}
                        </span>
                        <span className={evalP.default_prediction === 1 ? "chip chip-negative" : "chip chip-positive"}>
                          {evalP.classification}
                        </span>
                      </div>
                      <RiskScale probability={evalP.default_probability} threshold={compareResult!.threshold} />
                    </>
                  )}
                </div>
              );
            })}
          </div>

          {compareResult && (
            <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
              <div className="sheet p-6 xl:col-span-7">
                <h3 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                  Grouped TreeSHAP Comparison (Log-Odds)
                </h3>
                <div className="h-[340px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={compareChartData} layout="vertical" margin={{ top: 4, right: 20, left: 6, bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: palette.axis }} />
                      <YAxis type="category" dataKey="name" width={168} tick={{ fontSize: 11, fill: palette.ink }} axisLine={false} tickLine={false} />
                      <ReferenceLine x={0} stroke={palette.axis} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: palette.tooltipBg,
                          borderColor: palette.tooltipBorder,
                          borderRadius: 6,
                          fontSize: 12,
                          color: palette.ink,
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {compareResult.profiles.map((p, idx) => (
                        <Bar key={p.id} dataKey={p.id} name={p.label} fill={compareColors[idx % compareColors.length]} maxBarSize={12} radius={[0, 2, 2, 0]} isAnimationActive={false} />
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="sheet overflow-hidden p-0 xl:col-span-5">
                <div className="border-b border-[var(--border)] px-5 py-3.5">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Parameter Matrix
                  </h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[420px] text-left text-xs">
                    <tbody className="divide-y divide-[var(--border)]">
                      {[
                        ["Income", (a: LoanApplication) => formatCurrency(a.person_income)],
                        ["Loan Amount", (a: LoanApplication) => formatCurrency(a.loan_amnt)],
                        ["Loan / Income", (a: LoanApplication) => `${(a.loan_percent_income * 100).toFixed(1)}%`],
                        ["Interest Rate", (a: LoanApplication) => `${a.loan_int_rate.toFixed(2)}%`],
                        ["Grade", (a: LoanApplication) => a.loan_grade],
                        ["Purpose", (a: LoanApplication) => a.loan_intent],
                        ["Housing", (a: LoanApplication) => a.person_home_ownership],
                        ["Prior Default", (a: LoanApplication) => a.cb_person_default_on_file],
                        ["Employment", (a: LoanApplication) => `${a.person_emp_length} yrs`],
                        ["Credit History", (a: LoanApplication) => `${a.cb_person_cred_hist_length} yrs`],
                      ].map(([label, getter]) => (
                        <tr key={label as string} className="hover:bg-[var(--surface-subtle)]/60">
                          <td className="px-4 py-2 font-medium text-[var(--muted)]">{label as string}</td>
                          {compareResult.profiles.map((p) => (
                            <td key={p.id} className="px-3 py-2 font-mono-num text-[var(--ink)]">
                              {(getter as (a: LoanApplication) => string)(p.inputs)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </div>
      )}


      {tab === "batch" && (
        <div className="flex flex-col gap-6">
          <div className="sheet flex flex-col items-center justify-center gap-4 p-10 text-center">
            <input
              ref={fileRef}
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) batchMut.mutate(f);
              }}
            />
            <div className="max-w-xl">
              <h3 className="font-serif-editorial text-2xl font-medium text-[var(--ink)]">
                Score a CSV batch
              </h3>
              <p className="mt-1 text-xs text-[var(--muted)]">
                Validate and predict up to 2,000 rows (max 5 MB) with row-level Pydantic schema checks and CSV export.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                disabled={batchMut.isPending}
                className="inline-flex h-10 items-center gap-2 rounded-md bg-[var(--ink)] px-5 text-xs font-medium text-[var(--surface)] hover:opacity-88 cursor-pointer"
              >
                {batchMut.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
                Upload CSV File
              </button>
              <button
                type="button"
                onClick={() => {
                  const f = new File([SAMPLE_CSV], "sample-synthetic.csv", { type: "text/csv" });
                  batchMut.mutate(f);
                }}
                className="inline-flex h-10 items-center rounded-md border border-[var(--border)] px-4 text-xs font-medium text-[var(--ink)] hover:bg-[var(--surface-subtle)] cursor-pointer"
              >
                Run 5-row sample
              </button>
              <button
                type="button"
                onClick={() => downloadTextFile("credsight-sample.csv", SAMPLE_CSV, "text/csv;charset=utf-8")}
                className="inline-flex items-center gap-1.5 px-2 text-xs text-[var(--muted)] underline underline-offset-4 hover:text-[var(--ink)] cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                Template CSV
              </button>
            </div>
            {batchError && <p className="text-xs font-medium text-[var(--negative)]">{batchError}</p>}
          </div>

          {batchResult && (
            <>
              <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
                {[
                  ["Valid Rows", `${batchResult.valid_count} / ${batchResult.total_rows}`],
                  ["High Risk", `${batchResult.summary.high_risk_count} (${batchResult.summary.high_risk_rate_pct}%)`],
                  ["Mean Probability", formatPct(batchResult.summary.mean_probability, 1)],
                  ["Validation Errors", String(batchResult.error_count)],
                ].map(([lbl, val]) => (
                  <div key={lbl} className="sheet px-5 py-4">
                    <div className="text-[11px] uppercase tracking-wider text-[var(--muted)]">{lbl}</div>
                    <div className="font-mono-num mt-1 text-2xl font-semibold text-[var(--ink)]">{val}</div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                <div className="sheet p-6 xl:col-span-4">
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Probability Distribution
                  </h3>
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={batchResult.histogram} margin={{ top: 6, right: 8, left: -16, bottom: 22 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} vertical={false} />
                        <XAxis dataKey="bin" angle={-35} textAnchor="end" tick={{ fontSize: 10, fill: palette.axis }} />
                        <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: palette.axis }} />
                        <Tooltip contentStyle={{ backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder, borderRadius: 6, fontSize: 12, color: palette.ink }} />
                        <Bar dataKey="count" fill={palette.ink} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="sheet overflow-hidden p-0 xl:col-span-8">
                  <div className="flex items-center justify-between border-b border-[var(--border)] px-5 py-3.5">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                      Scored Records ({batchResult.results.length})
                    </h3>
                    <button
                      type="button"
                      onClick={() => {
                        const cols = ["row", "person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income", "cb_person_default_on_file", "cb_person_cred_hist_length", "default_probability", "classification"];
                        const csv = [cols.join(","), ...batchResult.results.map((r) => cols.map((c) => r[c as keyof typeof r]).join(","))].join("\n");
                        downloadTextFile("credsight-batch-output.csv", csv, "text/csv;charset=utf-8");
                      }}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--ink)] underline underline-offset-4 cursor-pointer"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Export CSV
                    </button>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[520px] text-left text-xs">
                      <thead>
                        <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/70 text-[11px] uppercase tracking-wider text-[var(--muted)]">
                          <th className="px-4 py-2.5 font-medium">Row</th>
                          <th className="px-3 py-2.5 font-medium">Income</th>
                          <th className="px-3 py-2.5 font-medium">Loan</th>
                          <th className="px-3 py-2.5 font-medium">Grade</th>
                          <th className="px-3 py-2.5 text-right font-medium">Probability</th>
                          <th className="px-4 py-2.5 text-right font-medium">Class</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border)]">
                        {batchResult.results.slice(0, 100).map((r) => (
                          <tr key={r.row} className="hover:bg-[var(--surface-subtle)]/60">
                            <td className="font-mono-num px-4 py-2.5 text-[var(--muted)]">{r.row}</td>
                            <td className="font-mono-num px-3 py-2.5">{formatCurrency(r.person_income)}</td>
                            <td className="font-mono-num px-3 py-2.5">{formatCurrency(r.loan_amnt)}</td>
                            <td className="px-3 py-2.5">{r.loan_grade}</td>
                            <td className="font-mono-num px-3 py-2.5 text-right font-medium">{formatPct(r.default_probability, 1)}</td>
                            <td className="px-4 py-2.5 text-right">
                              <span className={r.default_prediction === 1 ? "chip chip-negative" : "chip chip-positive"}>
                                {r.classification}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
