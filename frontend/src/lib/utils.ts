import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatPct(value: number, decimals = 1): string {
  return `${(value * 100).toFixed(decimals)}%`;
}

export function formatCurrency(value: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(value);
}

export function formatNumber(value: number, decimals = 0): string {
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

export function formatSigned(value: number, decimals = 3): string {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(decimals)}`;
}

export const HOME_OWNERSHIP_OPTIONS = [
  { value: "MORTGAGE", label: "Mortgage" },
  { value: "RENT", label: "Rent" },
  { value: "OWN", label: "Own" },
  { value: "OTHER", label: "Other" },
] as const;

export const LOAN_INTENT_OPTIONS = [
  { value: "HOMEIMPROVEMENT", label: "Home Improvement" },
  { value: "EDUCATION", label: "Education" },
  { value: "MEDICAL", label: "Medical" },
  { value: "VENTURE", label: "Venture" },
  { value: "PERSONAL", label: "Personal" },
  { value: "DEBTCONSOLIDATION", label: "Debt Consolidation" },
] as const;

export const LOAN_GRADE_OPTIONS = ["A", "B", "C", "D", "E", "F", "G"] as const;

export const DEFAULT_ON_FILE_OPTIONS = [
  { value: "N", label: "No" },
  { value: "Y", label: "Yes" },
] as const;

export function downloadTextFile(filename: string, content: string, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
