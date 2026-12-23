import { lazy, Suspense, useMemo } from "react";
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
} from "recharts";
import { useChartColors } from "@/hooks/useChartColors";
import type { ContributionItem, ProbabilityShap, WaterfallStep } from "@/types/api";
import { formatSigned } from "@/lib/utils";

const PlotlyChart = lazy(() =>
  import("./PlotlyChart").then(({ PlotlyChart }) => ({ default: PlotlyChart }))
);

export function ShapBarChart({
  contributions,
  maxItems = 11,
  unitLabel = "SHAP contribution (log-odds margin)",
}: {
  contributions: ContributionItem[];
  maxItems?: number;
  unitLabel?: string;
}) {
  const palette = useChartColors();
  const chartData = useMemo(
    () =>
      contributions.slice(0, maxItems).map((c) => ({
        name: c.label,
        value: Number(c.shap_value.toFixed(4)),
        displayValue: c.display_value,
        feature: c.feature,
        isGrouped: c.is_grouped,
      })),
    [contributions, maxItems]
  );

  const height = Math.max(260, chartData.length * 32 + 48);

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={chartData} layout="vertical" margin={{ top: 6, right: 28, left: 6, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} horizontal={false} />
          <XAxis
            type="number"
            tick={{ fontSize: 11, fill: palette.axis }}
            axisLine={{ stroke: palette.grid }}
            tickLine={false}
            label={{
              value: unitLabel,
              position: "insideBottom",
              offset: -12,
              style: { fontSize: 11, fill: palette.muted },
            }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={168}
            tick={{ fontSize: 11.5, fill: palette.ink }}
            axisLine={false}
            tickLine={false}
          />
          <ReferenceLine x={0} stroke={palette.axis} strokeWidth={1.2} />
          <Tooltip
            cursor={{ fill: palette.isDark ? "rgba(255,255,255,0.035)" : "rgba(23,22,20,0.035)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const d = payload[0].payload as (typeof chartData)[number];
              return (
                <div className="rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-2 text-xs shadow-sm">
                  <div className="font-semibold text-[var(--ink)]">{d.name}</div>
                  <div className="mt-0.5 text-[var(--muted)]">{d.displayValue}</div>
                  <div
                    className="font-mono-num mt-1 font-medium"
                    style={{ color: d.value >= 0 ? palette.negative : palette.positive }}
                  >
                    {formatSigned(d.value, 4)} log-odds
                  </div>
                </div>
              );
            }}
          />
          <Bar dataKey="value" maxBarSize={18} radius={[2, 2, 2, 2]} isAnimationActive={false}>
            {chartData.map((entry) => (
              <Cell
                key={entry.feature}
                fill={entry.value >= 0 ? palette.negative : palette.positive}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ShapWaterfallChart({
  steps,
  unitLabel = "Log-odds margin",
}: {
  steps: WaterfallStep[];
  unitLabel?: string;
}) {
  const palette = useChartColors();

  const { data, layout } = useMemo(() => {
    const labels = steps.map((s) =>
      s.label === "Baseline (E[margin])"
        ? "Baseline"
        : s.label === "Predicted margin"
          ? "Final margin"
          : s.label
    );
    const measures = steps.map((s) =>
      s.kind === "base" ? "absolute" : s.kind === "total" ? "total" : "relative"
    );
    const values = steps.map((s) => (s.kind === "total" ? 0 : s.delta));
    const texts = steps.map((s) =>
      s.kind === "base" || s.kind === "total"
        ? s.end.toFixed(2)
        : `${s.delta >= 0 ? "+" : ""}${s.delta.toFixed(2)}`
    );
    const hoverText = steps.map(
      (s) =>
        `<b>${s.label}</b><br>${s.display_value}<br>` +
        (s.kind === "base"
          ? `Baseline: ${s.end.toFixed(4)} log-odds`
          : s.kind === "total"
            ? `Predicted: ${s.end.toFixed(4)} log-odds`
            : `SHAP: ${s.delta >= 0 ? "+" : ""}${s.delta.toFixed(4)}<br>Running: ${s.end.toFixed(4)}`)
    );

    const trace: Plotly.Data = {
      type: "waterfall",
      orientation: "v",
      measure: measures as ("absolute" | "relative" | "total")[],
      x: labels,
      y: values,
      text: texts,
      textposition: "outside",
      textfont: { size: 10, color: palette.muted },
      hovertext: hoverText,
      hoverinfo: "text",
      connector: { line: { color: palette.grid, width: 1, dash: "dot" } },
      increasing: { marker: { color: palette.negative } },
      decreasing: { marker: { color: palette.positive } },
      totals: { marker: { color: palette.accent } },
    };

    const lay: Partial<Plotly.Layout> = {
      height: 380,
      margin: { t: 24, r: 20, l: 48, b: 24 },
      xaxis: {
        tickangle: -28,
        tickfont: { size: 10.5, color: palette.ink },
        gridcolor: "transparent",
        linecolor: palette.grid,
        automargin: true,
      },
      yaxis: {
        title: { text: unitLabel, font: { size: 11, color: palette.muted } },
        tickfont: { size: 10.5, color: palette.axis },
        gridcolor: palette.grid,
        zerolinecolor: palette.axis,
        automargin: true,
      },
      hoverlabel: {
        bgcolor: palette.tooltipBg,
        bordercolor: palette.tooltipBorder,
        font: { color: palette.ink, size: 11 },
      },
    };
    return { data: [trace], layout: lay };
  }, [steps, palette, unitLabel]);

  return (
    <Suspense fallback={<p role="status" className="text-sm text-[var(--muted)]">Loading waterfall…</p>}>
      <PlotlyChart data={data} layout={layout} />
    </Suspense>
  );
}

export function ProbabilityShapChart({ probShap }: { probShap: ProbabilityShap }) {
  const palette = useChartColors();
  const data = useMemo(
    () =>
      probShap.contributions.map((c) => ({
        name: c.label,
        value: Number(c.shap_pp.toFixed(2)),
        displayValue: c.display_value,
        feature: c.feature,
      })),
    [probShap]
  );

  return (
    <div style={{ width: "100%", height: Math.max(260, data.length * 30 + 48) }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 6, right: 28, left: 6, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={palette.grid} horizontal={false} />
          <XAxis
            type="number"
            tick={{ fontSize: 11, fill: palette.axis }}
            axisLine={{ stroke: palette.grid }}
            tickLine={false}
            label={{
              value: "Calibrated probability contribution (percentage points)",
              position: "insideBottom",
              offset: -12,
              style: { fontSize: 11, fill: palette.muted },
            }}
          />
          <YAxis type="category" dataKey="name" width={168} tick={{ fontSize: 11.5, fill: palette.ink }} axisLine={false} tickLine={false} />
          <ReferenceLine x={0} stroke={palette.axis} />
          <Tooltip
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const d = payload[0].payload as (typeof data)[number];
              return (
                <div className="rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-2 text-xs shadow-sm">
                  <div className="font-semibold text-[var(--ink)]">{d.name}</div>
                  <div className="mt-0.5 text-[var(--muted)]">{d.displayValue}</div>
                  <div
                    className="font-mono-num mt-1 font-medium"
                    style={{ color: d.value >= 0 ? palette.negative : palette.positive }}
                  >
                    {d.value >= 0 ? "+" : ""}
                    {d.value.toFixed(2)} pp
                  </div>
                </div>
              );
            }}
          />
          <Bar dataKey="value" maxBarSize={18} radius={[2, 2, 2, 2]} isAnimationActive={false}>
            {data.map((entry) => (
              <Cell
                key={entry.feature}
                fill={entry.value >= 0 ? palette.negative : palette.positive}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
