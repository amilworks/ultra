import { CartesianGrid, Scatter, ScatterChart, XAxis, YAxis } from "recharts";

import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";

import { scatterAxisNames } from "./formatters";

const CHART_CONFIG = {
  value: { label: "Value", color: "var(--chart-1)" },
};
const CHART_MARGIN = { top: 8, right: 8, bottom: 0, left: 0 };

/** Two columns against each other, with the name of each axis written at its end. */
export function Hdf5ScatterChart({
  chart,
}: {
  chart: { title: string; x_key: string; y_key: string; data: Array<Record<string, unknown>> };
}) {
  const names = scatterAxisNames(chart);
  return (
    <div className="grid min-w-0 text-caption text-muted-foreground">
      <p>{names.y}</p>
      <ChartContainer config={CHART_CONFIG} className="aspect-auto h-64 w-full">
        <ScatterChart data={chart.data} margin={CHART_MARGIN}>
          <CartesianGrid />
          <XAxis type="number" dataKey={chart.x_key} tickLine={false} axisLine={false} name={names.x} />
          <YAxis
            type="number"
            dataKey={chart.y_key}
            tickLine={false}
            axisLine={false}
            width="auto"
            name={names.y}
          />
          <ChartTooltip cursor={false} content={<ChartTooltipContent hideIndicator />} />
          <Scatter dataKey={chart.y_key} fill="var(--color-value)" />
        </ScatterChart>
      </ChartContainer>
      <p className="text-end">{names.x}</p>
    </div>
  );
}
