import { lazy, Suspense } from "react";
import { BrowserRouter, NavLink, Navigate, Route, Routes, Link } from "react-router-dom";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { Sun, Moon } from "lucide-react";
import { Analytics } from "@vercel/analytics/react";
import { api } from "@/services/api";
import { ThemeProvider, useTheme } from "@/hooks/useTheme";
import { CredSightLogo } from "@/components/ui/CredSightLogo";
import { AssessPage } from "@/sections/AssessSection";
import { SensitivityPage } from "@/sections/SensitivitySection";

const EvaluationPage = lazy(() =>
  import("@/sections/EvaluationSection").then(({ EvaluationPage }) => ({ default: EvaluationPage }))
);
const InsightsPage = lazy(() =>
  import("@/sections/DataShapSection").then(({ InsightsPage }) => ({ default: InsightsPage }))
);

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5 * 60_000,
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

const NAV = [
  { to: "/", label: "Assess" },
  { to: "/sensitivity", label: "Sensitivity" },
  { to: "/evaluation", label: "Evaluation" },
  { to: "/insights", label: "Data & SHAP" },
] as const;

function Shell() {
  const { theme, toggleTheme } = useTheme();

  const healthQ = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    staleTime: 60_000,
  });

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg)] text-[var(--ink)]">

      <header className="sticky top-0 z-40 border-b border-[var(--border)] bg-[var(--surface)]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-[58px] w-full max-w-[1480px] items-center justify-between gap-4 px-5 sm:px-8 lg:px-12">
          <Link to="/" className="shrink-0 focus:outline-none">
            <CredSightLogo />
          </Link>

          <nav aria-label="Primary" className="hidden items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] p-1 sm:flex">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  isActive
                    ? "rounded-md bg-[var(--surface)] px-3.5 py-1.5 text-xs font-medium text-[var(--ink)] shadow-[var(--shadow-sm)] whitespace-nowrap"
                    : "rounded-md px-3.5 py-1.5 text-xs font-medium text-[var(--muted)] transition-colors hover:text-[var(--ink)] whitespace-nowrap"
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="flex shrink-0 items-center gap-2.5">
            {healthQ.data?.threshold != null && (
              <span className="chip font-mono-num hidden md:inline-flex">
                Cutoff {(healthQ.data.threshold * 100).toFixed(1)}%
              </span>
            )}
            <a
              href="https://github.com/adityasx69/CredSight"
              target="_blank"
              rel="noreferrer"
              aria-label="View CredSight on GitHub"
              title="GitHub repository"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border)] bg-[var(--surface)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink)]"
            >
              <svg viewBox="0 0 24 24" className="h-[15px] w-[15px] fill-current" aria-hidden="true">
                <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z" />
              </svg>
            </a>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border)] bg-[var(--surface)] text-[var(--ink-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--ink)] cursor-pointer"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>


        <nav aria-label="Mobile" className="flex items-center justify-between border-t border-[var(--border)] px-5 py-2 text-xs sm:hidden">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                isActive ? "font-semibold text-[var(--ink)] underline underline-offset-4" : "text-[var(--muted)]"
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </header>


      <main className="mx-auto w-full max-w-[1480px] flex-1 px-5 py-5 sm:px-8 sm:py-6 lg:px-12">
        <Suspense fallback={<p role="status" className="text-sm text-[var(--muted)]">Loading analytics…</p>}>
          <Routes>
            <Route path="/" element={<AssessPage />} />
            <Route path="/sensitivity" element={<SensitivityPage />} />
            <Route path="/evaluation" element={<EvaluationPage />} />
            <Route path="/insights" element={<InsightsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </main>

      <footer className="mt-auto border-t border-[var(--border)] bg-[var(--surface)]/60">
        <div className="mx-auto flex w-full max-w-[1480px] flex-col justify-between gap-2 px-5 py-3.5 text-xs text-[var(--muted)] sm:flex-row sm:items-center sm:px-8 lg:px-12">
          <span>
            CredSight · Built by{" "}
            <a
              href="https://www.adityasaraswat.me/"
              target="_blank"
              rel="noreferrer"
              className="font-medium text-[var(--ink-secondary)] underline decoration-[var(--border-strong)] underline-offset-4 transition-colors hover:text-[var(--ink)]"
            >
              Aditya Saraswat
            </a>
          </span>
          <div className="flex items-center gap-5">
            <a href="https://github.com/adityasx69/CredSight" target="_blank" rel="noreferrer" className="hover:text-[var(--ink)]">
              GitHub
            </a>
            <a href="https://www.adityasaraswat.me/" target="_blank" rel="noreferrer" className="hover:text-[var(--ink)]">
              Portfolio
            </a>
            <a href="/docs" target="_blank" rel="noreferrer" className="hover:text-[var(--ink)]">
              API Docs
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <BrowserRouter>
          <Shell />
        </BrowserRouter>
      </ThemeProvider>
      <Analytics />
    </QueryClientProvider>
  );
}

export default App;
