export function CredSightLogo({ showWordmark = true }: { showWordmark?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2.5 select-none">

      <span
        className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
        style={{
          backgroundColor: "var(--ink)",
          color: "var(--surface)",
        }}
        aria-hidden="true"
      >
        <svg viewBox="0 0 28 28" className="h-[19px] w-[19px]" fill="none">
          <path
            d="M5.5 18.5a8.5 8.5 0 1 1 17 0"
            stroke="currentColor"
            strokeWidth="2.1"
            strokeLinecap="round"
            opacity="0.92"
          />
          <line
            x1="14"
            y1="18.5"
            x2="19.2"
            y2="10.8"
            stroke="var(--gold)"
            strokeWidth="2.2"
            strokeLinecap="round"
          />
          <circle cx="14" cy="18.5" r="2" fill="currentColor" />
        </svg>
      </span>
      {showWordmark && (
        <span className="flex flex-col leading-none">
          <span className="font-serif-editorial text-[20px] font-medium tracking-[-0.02em] text-[var(--ink)]">
            CredSight
          </span>
          <span className="font-mono-num text-[9px] uppercase tracking-[0.14em] text-[var(--muted)] mt-[1px]">
            Risk Analytics
          </span>
        </span>
      )}
    </span>
  );
}
