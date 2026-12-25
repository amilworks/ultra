# Meridian — design system source

Meridian is Ultra's visual language. This folder holds its source of truth and the
solver that derives its inks. `src/styles.css` carries a copy of these values, and
the tests below fail when the copy drifts or a contrast floor breaks.

| File | What it is |
|---|---|
| `tokens.mjs` | **The source of truth.** Day and Night palettes (surfaces, the ink ladder, pigments, edges, the float shadow), interaction and control values, radius roles, motion. |
| `tokens.d.mts` | Types for `tokens.mjs`, so tests import it under `strict`. |
| `ladder.mjs` | The WCAG contrast solver. `node design-system/ladder.mjs` prints every ink and pigment against every ground in both themes. |
| `ladder.d.mts` | Types for `ladder.mjs`. |

## Changing a value

1. Edit `tokens.mjs`. For an ink, solve it rather than picking it: `solveInk(ground, ratio)`.
2. Run `node design-system/ladder.mjs` from `frontend/` and read the tables. Every
   m0–m2 cell must be at least 4.5, and every pigment cell except `sunk`.
3. Copy the value into the `:root` block (Day) or the last `.dark` block (Night) of
   `src/styles.css`.
4. Run the tests listed under [What holds it](#what-holds-it).

## The rules

The rules below are drawn once, at the end of `src/styles.css`, in
`@layer meridian`. That layer is declared after Tailwind's, so it restyles the
shadcn primitives over their utility classes. As a layer it also loses to every
unlayered rule, so a component's own decision overrides the grammar at any
specificity. The composer's menus, for instance, are deliberately instant.

**The ladder.** Text sits on five rungs, m0 to m4, solved in contrast space against
the ground they are read on. Day is a geometric series: 1.80x per step, m2 at 5.16:1
on paper. Night is the charcoal ladder. Its m2 is solved on the raised float, the
lightest ground that carries text (4.57:1), which puts it at 5.22:1 on the working
surface, Day's own legibility. m0–m2 carry text. m3 is for large text and UI edges,
m4 for hairlines. A placeholder is m4 on purpose: it is inactive, not secondary.

**Pigments.** Danger, warn and success are set as text, so each clears 4.5:1 on every
ground it appears on: page, main, raised and sidebar. Pigments never sit in wells.
Brass (`--accent-live`) means *running* and nothing else. The tests count its literal,
so no other rule can borrow it.

**Elevation.** Surfaces *sit* (cards and tiles: a value step, plus a hairline edge
where the step is too small to see), *sink* (inputs, wells, tracks) or *float*
(menus, popovers, selects, hover cards, tooltips, dialogs, sheets, toasts). Only
floats cast a shadow, and they all cast the same one, `--shadow`. Day's raised value
is within 1.03x of the page, so a resting card keeps `--raised-edge` (a hairline).
Night's raised value is a real step, so its edge is transparent.

**Interaction.** Controls answer the pointer with a fill. Nothing lifts, scales or
gains a shadow. The fills are mixed from each theme's own ink, so one declaration
serves both themes:

| Token | Value | Used for |
|---|---|---|
| `--hover-fill` | ink 6% | ghost controls, rows on hover |
| `--active-fill` | ink 12% | pressed, open, toggled on |
| `--tonal-hover` / `--tonal-active` | sunk + ink 10% / 16% | outline and secondary buttons, select triggers |
| `--menu-highlight` | `--active-fill` | the highlighted row of a menu, select or command list |
| `--control-edge` | ink 50% | an unchecked checkbox or switch (3:1 on every ground) |

A highlighted row brightens its ground, so its muted detail text promotes one rung,
to m1. Otherwise that text would fall to 3.2:1 on Night's float.

**Fields** are sunk wells (`bg-muted`, no edge). They stay sunk in focus: a field does
not light up or rise, because the caret already says where typing goes.

**Focus locates; it never decorates.** Every control shows focus the same way: a 2px
outline in `--ring` (m2, at least 3:1 on every ground), 2px off the control and
following its radius. Rows and regions inside a scroller (the sidebar, tables, lists,
tab rails, scroll areas) take the ring inset, at −2px, so the scroller cannot clip it.
There is no halo, glow, lift or fill: hover may fill a control, but focus only rings it.
The only other ring colours are `currentColor` on glass over imagery and the launch
notice's foreground on its own colour.

- **One ring per control.** A field shell (the Resources search well, the Notes
  searches, the find bar, the note picker's search) rings as a whole. The input inside
  draws nothing, and the active field steps its icon to m1. A chip with two actions
  rings the chip for its main action and the second action by itself.
- **Pointer focus is calm.** Browsers match `:focus-visible` on every focus of a text
  field, a click included. So [`src/lib/focusSource.ts`](../src/lib/focusSource.ts)
  writes `data-focus-source="keyboard" | "pointer"` on `<html>`, and fields and shells
  ring only for the keyboard. Only navigation counts as keyboard: Tab anywhere, and
  arrows, Enter, Space or Escape outside a field. Typing and modifier shortcuts don't.
- **Writing surfaces carry no ring.** The composer keeps its faint composing
  perimeter, and a note's title and body show only the caret.
- **List rows highlight; they never ring.** Menus, selects and command lists show the
  keyboard position with `--menu-highlight`, and the composer's menus with
  `--composer-hover`.
- **Anything that states nothing** takes the baseline ring in `@layer base`, never the
  browser's auto ring.
- **A ring never animates in.** Nothing transitions `all`, and nothing transitions
  outline geometry.

In Tailwind v4, `focus-visible:outline-2` only sets the width. It reads
`--tw-outline-style`, which a base `outline-hidden` sets to `none`, so the outline
never paints. Always pair it with `focus-visible:outline-solid`.

**Motion.** There is one curve, `cubic-bezier(0.16, 1, 0.3, 1)`, and durations depend
on the kind of change. Hover arrives in 60ms and leaves in 160ms. A press answers in
40ms. Colour changes take 160ms and geometry 220ms. Floats *settle* 4px into place
over 200ms, from the side they open on (tooltips over 160ms). Dialogs settle 6px at
99% scale. Sheets slide 24px from their edge over 240ms. Anything leaving fades by
opacity in 120ms. Nothing zooms. Tailwind's own transitions ride the same curve and
duration (`--default-transition-*` in `@theme`). Under `prefers-reduced-motion`,
floats appear in place.

**Radius by role.** Marks are 4px, chips and rows 8px, controls 10px, cards and floats
12px, panels 16px, sheets and dialogs 20px, and pills fully round. Hand-written CSS
uses `var(--radius-<role>)`. Tailwind's `rounded-*` scale reaches the same values one
name lower: `rounded-sm` is 8px, `rounded-md` 10px, `rounded-lg` 12px, `rounded-xl`
16px and `rounded-2xl` 20px. A new literal radius is a bug.

**Cost.** Animate only `opacity` and `transform`. Never transition or animate
`box-shadow` or `filter` on chrome. A `backdrop-filter` under a fill that is 85% or
more opaque is invisible and still re-runs every time the content behind it repaints.
Layout transitions are reserved for deliberate geometry gestures (the sidebar, the
report canvas), and a drag turns its transition off.

## Decisions

On 2026-10-25, after a side-by-side review of Ultra Matte
(`Microscales/Ultra/frontend`), Meridian adopted Matte's *system layer* and kept its
own Day:

- **Adopted:** the charcoal Night ladder, re-solved so muted text clears AA on raised
  floats (Matte's own measured 4.01:1 there). Also the token source, the solver and
  their tests; the hover, pressed and open state values; the elevation rule; the motion
  vocabulary with settling floats; outline focus; radius roles; hairline scrollbars;
  and optical icon alignment.
- **Kept:** Meridian Day (the 1.80x paper ladder) and its brass reservation.
- **Rejected:** Matte's Day palette (pigments under AA on its own grounds, and a warm
  cast that dilutes the monochrome identity), film grain (a full-viewport overlay for
  no information), and the artboard generator (Ultra keeps no canvas).

## What holds it

| Test | Holds |
|---|---|
| `src/features/design-system-sync.test.ts` | `styles.css` against `tokens.mjs` in both themes. Also the chrome grammar (one float shadow, no hover lifts, settling floats, row promotion, radius roles, primitives free of zoom, shadow and ring utilities) and the focus grammar: every focus rule's ring, offset and colour, no focus fills or box-shadow rings, calm pointer focus, field shells, and no animated rings. |
| `src/lib/focusSource.test.ts` | How focus arrived: Tab and navigation keys mean keyboard, a press means pointer, and typing or shortcuts change nothing. |
| `src/features/design-system-contrast.test.ts` | Every contrast floor above, computed from `tokens.mjs` with `ladder.mjs`. |
| `src/features/light-theme-ink.test.ts`, `meridian-identity.test.ts`, `brand-identity-styles.test.ts` | The ladder's derivation, the brass reservation, retired colours, and the identity tokens. |
| `scripts/check-typography-contract.mjs` | The wordmark inks on each theme's sidebar. |
