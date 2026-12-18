# Ultra frontend

Read the repository [working agreement](../AGENTS.md). Use
[shadcn UI](../.agents/skills/shadcn-ui/SKILL.md) for components, charts, and tokens.
`package.json`, `components.json`, `src/styles.css`, and nearby component docs are
the current tool and design authority.

- Use pnpm and the CI Node major. Run focused tests with `pnpm test:unit <paths>` from this directory; an extra `--` can change argument forwarding. Inspect scripts before inventing command names.
- Components in `src/components/ui/` are vendored source. Preserve local adaptations. Use the installed shadcn CLI when adding a component and inspect its generated diff.
- Use the existing Ultra font and semantic tokens. Chrome stays neutral; color conveys a defined data or product meaning. Do not infer current fonts, radii, or palette values from an old incident note.
- For composer work, read `src/components/composer/README.md` when present. Preserve the single mounted editor, atomic inline references, draft recovery, IME/undo, and queue/steer semantics. Include portaled menus in shared token scopes.
- Bind cached and async results to the current owner, source, selectors, and generation. Discard stale responses without erasing unresolved mutation recovery. Runtime-decode mutation receipts before reporting success.
- Preserve account isolation across storage, toasts, delayed callbacks, and recovery. A UI timeout does not cancel an in-flight server mutation.
- Keep scientific units, calibration, categorical sampling, physical extents, and selector identity consistent across slices, volume rendering, measurements, and exports. Use numeric fixtures as well as rendered checks.
- Validate visible changes in the affected themes, viewport sizes, and interaction states. Prefer the existing isolated smoke fixture; verify its nonce through the mock and Vite proxy before browser interaction. Use current browser-tool documentation instead of stored API names.
- A build and a bundle budget check establish different things. App-shell, typography, and chunk changes need the relevant build/typography checks and `pnpm bundle:check`.

Use the [verification guide](../.agents/guidance/verification.md) for checks and
their limits. Do not run every suite repeatedly after a small reversible edit.

## Code Review Rules

Flag owner/selection mismatch, stale mutation receipts, lost drafts, missing
keyboard/focus behavior, and semantic information lost in API normalization.
For visual changes, look for opaque surfaces in both themes, bounded overflow,
and tokens that also reach portals. Do not equate jsdom success with browser
layout or scientific rendering proof.
