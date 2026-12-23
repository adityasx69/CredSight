import { cn } from "@/lib/utils";

interface RiskScaleProps {
  probability: number;
  threshold: number;
  comparisonProbability?: number;
  comparisonLabel?: string;
}

export function RiskScale({
  probability,
  threshold,
  comparisonProbability,
  comparisonLabel = "Original",
}: RiskScaleProps) {
  const pct = Math.min(Math.max(probability * 100, 0), 100);
  const cut = Math.min(Math.max(threshold * 100, 0), 100);
  const isHighRisk = probability >= threshold;
  const compPct =
    comparisonProbability != null
      ? Math.min(Math.max(comparisonProbability * 100, 0), 100)
      : null;

  return (
    <div className="w-full select-none">
      <div className="mb-2 flex items-center justify-between text-[11px] text-[var(--muted)]">
        <span className="font-mono-num">0%</span>
        <span className="font-mono-num">
          Threshold <strong className="font-semibold text-[var(--ink)]">{cut.toFixed(1)}%</strong>
        </span>
        <span className="font-mono-num">100%</span>
      </div>

      <div
        className={cn(
          "relative h-3 w-full rounded-full bg-[var(--surface-subtle)] border border-[var(--border)]",
          compPct != null && "mt-7"
        )}
      >

        {[25, 50, 75].map((t) => (
          <div
            key={t}
            className="pointer-events-none absolute inset-y-0 w-px bg-[var(--border-strong)]/60"
            style={{ left: `${t}%` }}
          />
        ))}


        <div
          className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-300 ease-out"
          style={{
            width: `${pct}%`,
            backgroundColor: isHighRisk ? "var(--negative)" : "var(--positive)",
          }}
        />


        {compPct != null && (
          <div
            className="absolute -top-2 -bottom-2 w-[2px] rounded-full bg-[var(--muted)]"
            style={{ left: `${compPct}%` }}
            title={`${comparisonLabel}: ${compPct.toFixed(1)}%`}
          >
            <span className="font-mono-num absolute -top-5 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-secondary)] border border-[var(--border)]">
              {comparisonLabel} {compPct.toFixed(0)}%
            </span>
          </div>
        )}


        <div
          className="absolute -top-2 -bottom-2 w-[2.5px] rounded-full bg-[var(--ink)] shadow-sm"
          style={{ left: `${cut}%` }}
          aria-label={`Classification threshold at ${cut.toFixed(1)} percent`}
        />
      </div>

      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] text-[var(--muted)]">
        <span className="text-[var(--positive)]">Low Risk zone</span>
        <span className="font-mono-num">
          <strong style={{ color: isHighRisk ? "var(--negative)" : "var(--positive)" }}>
            {pct - cut >= 0 ? "+" : ""}
            {(pct - cut).toFixed(1)} pp
          </strong>{" "}
          vs cutoff
        </span>
        <span className="text-[var(--negative)]">High Risk zone</span>
      </div>
    </div>
  );
}
