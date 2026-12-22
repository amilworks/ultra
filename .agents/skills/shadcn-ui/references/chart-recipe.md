# Ultra chart recipe (recharts 3 + shadcn chart wrapper)

Copy-paste scaffold and conventions for a brand-consistent chart. Target
**recharts 3.8.1**. Colors come from `--chart-*` tokens; chrome stays neutral.

## Minimal line/bar chart

```tsx
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts"
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart"

// One series per key. color is an UNRESOLVED var() so light/dark swap for free.
const chartConfig = {
  runs: { label: "Runs", color: "var(--chart-1)" },
  useful: { label: "Useful runs", color: "var(--chart-2)" },
} satisfies ChartConfig

export function RunsChart({ data }: { data: Array<{ week: string; runs: number; useful: number }> }) {
  return (
    <ChartContainer config={chartConfig} className="h-[220px] w-full">
      <LineChart data={data} margin={{ left: 4, right: 12, top: 8 }}>
        <CartesianGrid vertical={false} />          {/* y-only, recessive */}
        <XAxis dataKey="week" tickLine={false} axisLine={false} tickMargin={8} />
        <YAxis tickLine={false} axisLine={false} width={36} />
        <ChartTooltip cursor={false} content={<ChartTooltipContent />} />
        <Line dataKey="runs"   stroke="var(--color-runs)"   strokeWidth={2} dot={false} />
        <Line dataKey="useful" stroke="var(--color-useful)" strokeWidth={2} dot={false} />
      </LineChart>
    </ChartContainer>
  )
}
```

Rules baked in above: `CartesianGrid vertical={false}` (y-only, styled by
`ui/chart.tsx` to `--border/50`), axis lines/ticks off, `cursor={false}` on the
tooltip, series colored via `var(--color-<dataKey>)`. For ≥2 series add
`<ChartLegend content={<ChartLegendContent />} />`; for one series, no legend —
the title names it.

## The `--chart-*` token map
Defined once in `frontend/design-system/tokens.mjs`, for light and dark. Each
slot keeps its **hue** across themes (only L/C shift), so a series never changes
identity on theme toggle. Aliased to Tailwind as `--color-chart-N` in the
`@theme inline` block (enables `bg-chart-1` etc. for legend swatches).

| Slot | Name | Light | Dark |
|------|------|-------|------|
| 1 | blue       | `#1e65bd` | `#4a92f2` |
| 2 | terracotta | `#c14701` | `#e66933` |
| 3 | teal       | `#00948d` | `#00aca4` |
| 4 | ochre      | `#b97c00` | `#c18200` |
| 5 | rose       | `#bd394e` | `#d34b5d` |
| 6 | violet     | `#6e34a0` | `#935ccb` |
| 7 | green      | `#399743` | `#4eaa55` |
| 8 | graphite   | `#3c414b` | `#b8bec8` |

Use slots **1–4 for the common case** (most distinct); slot 8 is the neutral
context series. The hex comments beside each token in `styles.css` are
authoritative. Sequential + diverging ramp tokens (`--chart-seq-*`,
`--chart-div-*`) exist for heatmaps. Full palette + CVD validation:
`backend/deepagents_runtime/skills/plots-and-diagrams/references/palette.md`.

## Security caveat — the ChartStyle sink
`ui/chart.tsx` (`ChartStyle`, ~lines 92–111) injects `--color-<key>: <color>`
into a `<style>` via `dangerouslySetInnerHTML` with **raw string interpolation**.
For developer-authored constant configs this is fine. **Never feed it
agent/user-supplied color strings** without a strict allowlist (`var(--chart-N)`
only) — an arbitrary string can break out of the CSS value (inject `}` + rules,
`url()` exfil, UI redress). This matters if a chart is ever driven by runtime
agent output (see the deferred "chart-spec" track in the planning doc).

## In-repo exemplars to imitate
- `frontend/src/components/AdminConsole.tsx` — multi-series line/bar.
- `frontend/src/components/AdminPlatformValue.tsx` — north-star + cohort visuals
  (note: its power-user bars and cohort heatmap hardcode hex — do **not** copy
  that; it's the migration target, not the model).
- `frontend/src/components/viewer/hdf5/MaterialsHdf5Dashboard.tsx`,
  `Hdf5DatasetPreview.tsx` — histograms/dataset charts.

## Don't
- Don't hardcode hex in a component (breaks brand + dark mode). Use tokens.
- Don't build a dual-axis chart (two y-scales) — split into two charts.
- Don't add a value label to every point; use selective direct labels.
- Don't target recharts 2 APIs.
