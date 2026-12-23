import { useMemo } from "react";
import { useTheme } from "./useTheme";

export interface ChartPalette {
  isDark: boolean;
  bg: string;
  surface: string;
  grid: string;
  axis: string;
  ink: string;
  muted: string;
  accent: string;
  accentSoft: string;
  positive: string;
  negative: string;
  warning: string;
  slate: string;
  series: string[];
  tooltipBg: string;
  tooltipBorder: string;
}

export function useChartColors(): ChartPalette {
  const { theme } = useTheme();
  return useMemo(() => {
    if (theme === "dark") {
      return {
        isDark: true,
        bg: "#121210",
        surface: "#1a1917",
        grid: "#292723",
        axis: "#8f8a7f",
        ink: "#efede7",
        muted: "#8f8a7f",
        accent: "#efede7",
        accentSoft: "rgba(239, 237, 231, 0.14)",
        positive: "#63b28c",
        negative: "#e07158",
        warning: "#d8a956",
        slate: "#7a756b",
        series: ["#efede7", "#d8a956", "#63b28c", "#8f8a7f", "#e07158"],
        tooltipBg: "#22201d",
        tooltipBorder: "#454139",
      };
    }
    return {
      isDark: false,
      bg: "#f6f4ef",
      surface: "#ffffff",
      grid: "#e8e4da",
      axis: "#6d675c",
      ink: "#171614",
      muted: "#6d675c",
      accent: "#171614",
      accentSoft: "rgba(23, 22, 20, 0.1)",
      positive: "#1f5c42",
      negative: "#aa3824",
      warning: "#8c5e16",
      slate: "#8e8779",
      series: ["#171614", "#b8842e", "#1f5c42", "#9e9686", "#aa3824"],
      tooltipBg: "#ffffff",
      tooltipBorder: "#c9c2b3",
    };
  }, [theme]);
}
