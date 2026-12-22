---
name: shadcn-ui
description: Build or review Ultra frontend components, charts, and visual tokens using the vendored shadcn/ui, Tailwind v4, and recharts 3 setup. Applies to frontend UI development, not scientific plotting inside the product runtime.
---

# shadcn/ui in Ultra (frontend)

For scheduled work, inherit the [Ultra run’s model and reasoning effort](../../guidance/codex.md#scheduled-runs).

How we use shadcn/ui, Tailwind v4, and recharts in `frontend/`. Read this
before scaffolding a component or building a chart so what you add matches the
existing app instead of importing generic upstream assumptions.

Use current package manifests, tokens, and nearby component documentation over
dated examples. Follow an explicitly requested design change over these house
defaults. For composer work, read its current README when present; its Soft well
rules and portaled token scope are more specific than the generic radius/motion
guidance below.

## The setup here (facts, not defaults)
- **shadcn is a devDependency** (`shadcn` 4.8.3), config in `frontend/components.json`:
  `style: new-york`, `baseColor: neutral`, `cssVariables: true`, `rsc: false`,
  aliases `ui → @/components/ui`, `lib → @/lib`, `hooks → @/hooks`.
- **Tailwind v4** (`@tailwindcss/vite`) — there is **no `tailwind.config.*`**.
  Design tokens are written in `frontend/design-system/tokens.mjs` and generated into
  `frontend/src/tokens.css` by `pnpm design:tokens`. The `@theme` blocks in
  `frontend/src/styles.css` map them to Tailwind utilities.
- **Components are vendored into the repo** under `src/components/ui/` (and
  `src/components/prompt-kit/`). They are checked in and edited in place — they
  are **not** fetched at runtime.
- **recharts is pinned to 3.8.1** and `src/components/ui/chart.tsx` uses v3-only
  APIs (`initialDimension`, `DefaultTooltipContentProps`). Target recharts **3**,
  never v2 examples.

## Adding a component
Use the CLI (already installed); the component lands in `src/components/ui/`:

```
cd frontend && pnpm exec shadcn add <name>
```

- Review the generated file — align imports to our aliases (`@/components/ui`,
  `@/lib/utils` for `cn`) and make sure it uses **token** classes
  (`bg-background`, `text-muted-foreground`, `border-border`) not raw colors.
- Preserve local adaptations when using `shadcn add`; inspect the generated diff.
  Edit vendored components for shared behavior, and use a wrapper for a one-off
  variation. Do not overwrite an existing chart wrapper just to refresh a sample.

## House design defaults
Ultra is a near-monochrome, ink-forward, editorial system. Color is reserved for
defined meaning. The rules, the shared parts and a recipe for each screen are in
[`frontend/design-system/README.md`](../../../frontend/design-system/README.md);
read it before you style anything.
- **Chrome stays neutral.** Axes, gridlines, borders, labels use `--line`,
  `--border`, `--text-muted`, `--muted-foreground` — never a chart hue.
- **Color = data meaning only.** A series gets a `--chart-*` hue; a warning gets
  `--status-warn`; a failure gets `--danger`, beside a word or an icon.
  "Healthy is communicated by silence" — don't paint success green.
- **Ink is the brand.** The one filled button per view is near-black, not colored.
- **Tokens only, zero hue literals.** No hardcoded hex in components — reference
  `var(--chart-N)` / `--color-chart-N` and the semantic tokens.
- Reuse current radius, shadow, motion, and typography tokens; honor
  `prefers-reduced-motion`. The current product fonts are Ultra Sans and Ultra
  Mono. Use `tabular-nums` for aligned numeric columns and verify font provenance
  when changing font assets.

## Charts — the blessed template
All in-repo charts follow one pattern (see `AdminConsole.tsx`,
`AdminPlatformValue.tsx`, `viewer/hdf5/MaterialsHdf5Dashboard.tsx`). Colors flow
`--chart-N` (CSS) → `ChartConfig {color:'var(--chart-N)'}` → `ChartStyle` emits
`--color-<key>` → recharts marks use `var(--color-<key>)`. Full copy-paste
scaffold, the token map, and the security caveat are in
[`references/chart-recipe.md`](references/chart-recipe.md).

Choose sequential scales for ordered magnitude, diverging scales around a
meaningful center, and categorical series with non-color cues where necessary.
The Ultra brand palette values (the `--chart-*` tokens) are documented alongside
the runtime plotting skill at
`backend/deepagents_runtime/skills/plots-and-diagrams/references/palette.md` —
matplotlib and recharts share the same palette, so charts match across the
figure pipeline and the dashboards.

## shadcn CLI vs shadcn MCP — which to use
- **Installed CLI:** `pnpm exec shadcn add <name>` uses the version in the
  package manifest. Registry downloads may still require network access and can
  change; inspect generated source and dependency changes.
- **MCP:** use an already available shadcn server for registry research when it
  helps the task. Adding or changing a server is a separate configuration action;
  ordinary component work does not require it.

## Before you finish
- Run relevant component tests, typecheck, and lint for substantive UI changes;
  choose broader checks with the [verification guide](../../../.agents/guidance/verification.md).
- If you added a chart or touched `--chart-*`, re-check it in **both** light and
  dark (the `.dark` class), and confirm no raw hex crept in.
