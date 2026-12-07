import { useEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { Card } from "@/components/ui/card";
import { useResolvedTheme } from "@/features/theme/store";
import type { AlignedData } from "./metrics";

const HEIGHT = 180;

export interface ChartSeries {
  key: string;
  color: string;
  label?: string;
}

export function MetricChart({
  title,
  data,
  series,
  format,
  axis,
  x = "step",
}: {
  title: string;
  data: AlignedData;
  series: ChartSeries[];
  format: (value: number) => string;
  axis?: (value: number) => string;
  x?: "step" | "time";
}) {
  const container = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const latestData = useRef(data);
  const [cursor, setCursor] = useState<number | null>(null);
  const theme = useResolvedTheme();
  const signature = series.map((item) => item.key).join("|");
  latestData.current = data;

  // biome-ignore lint/correctness/useExhaustiveDependencies: rebuild only when the series set or theme changes
  useEffect(() => {
    const element = container.current;
    if (!element || !signature) return;
    const css = getComputedStyle(document.documentElement);
    const color = (name: string) => css.getPropertyValue(name).trim();
    const style: uPlot.Axis = {
      stroke: color("--faint"),
      grid: { stroke: color("--chart-grid"), width: 1 },
      ticks: { show: false },
      font: "11px ui-sans-serif, system-ui, sans-serif",
    };
    const options: uPlot.Options = {
      width: element.clientWidth,
      height: HEIGHT,
      padding: [10, 12, 0, 0],
      legend: { show: false },
      cursor: { drag: { x: true, y: false, setScale: true }, points: { size: 7 } },
      scales: { x: { time: x === "time" } },
      axes: [
        { ...style, size: 30 },
        axis
          ? { ...style, size: 64, values: (_plot, splits) => splits.map(axis) }
          : { ...style, size: 56 },
      ],
      series: [
        { label: x },
        ...signature.split("|").map((key, index) => ({
          label: key,
          stroke: color(series[index]?.color ?? "--chart-1"),
          width: 1.75,
          spanGaps: true,
          points: { show: (u: uPlot) => u.data[0].length < 40 },
        })),
      ],
      hooks: { setCursor: [(u) => setCursor(u.cursor.idx ?? null)] },
    };
    const instance = new uPlot(options, latestData.current as uPlot.AlignedData, element);
    plot.current = instance;
    const resize = new ResizeObserver(() =>
      instance.setSize({ width: element.clientWidth, height: HEIGHT }),
    );
    resize.observe(element);
    return () => {
      resize.disconnect();
      instance.destroy();
      plot.current = null;
    };
  }, [signature, theme]);

  useEffect(() => {
    plot.current?.setData(data as uPlot.AlignedData);
  }, [data]);

  const steps = data[0];
  const index = cursor ?? steps.length - 1;

  return (
    <Card className="p-4">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h3 className="text-sm font-semibold">{title}</h3>
        <div className="tabular flex flex-wrap items-center gap-x-3 text-xs text-muted">
          {cursor != null && (
            <span className="text-faint">
              {x === "time" ? clock(steps[index]) : `step ${steps[index]}`}
            </span>
          )}
          {series.map((item, position) => {
            const column = data[position + 1] ?? [];
            const value = valueAt(column, index, cursor == null);
            return (
              <span key={item.key} className="inline-flex items-center gap-1.5">
                <span
                  className="size-2 rounded-full"
                  style={{ background: `var(${item.color})` }}
                />
                <span className={item.label ? undefined : "font-mono"}>
                  {item.label ?? item.key}
                </span>
                <span className="font-medium text-fg">{value == null ? "—" : format(value)}</span>
              </span>
            );
          })}
        </div>
      </div>
      <div ref={container} role="img" aria-label={`${title} chart`} />
    </Card>
  );
}

function clock(seconds: number | undefined): string {
  return seconds == null ? "" : new Date(seconds * 1000).toLocaleTimeString();
}

function valueAt(column: (number | null)[], index: number, latest: boolean): number | null {
  if (!latest) return column[index] ?? null;
  for (let i = column.length - 1; i >= 0; i -= 1) {
    const value = column[i];
    if (value != null) return value;
  }
  return null;
}
