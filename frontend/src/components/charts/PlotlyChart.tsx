import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  style?: React.CSSProperties;
}

export function PlotlyChart({ data, layout, config, className, style }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedConfig: Partial<Plotly.Config> = {
      responsive: false, // ResizeObserver handles container and window changes.
      displayModeBar: false,
      ...config,
    };

    const mergedLayout: Partial<Plotly.Layout> = {
      autosize: true,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, system-ui, sans-serif", size: 11 },
      ...layout,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig);

    const resizeObserver = new ResizeObserver(() => {
      if (!el.isConnected || !el.clientWidth || !el.clientHeight) return;
      // Navigation can detach the chart while Plotly debounces a resize.
      void Promise.resolve(Plotly.Plots.resize(el)).catch((error: unknown) => {
        if (el.isConnected && el.clientWidth && el.clientHeight) console.error(error);
      });
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
    };
  }, [data, layout, config]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={containerRef} className={className} style={{ width: "100%", minWidth: 0, overflow: "hidden", ...style }} />;
}
