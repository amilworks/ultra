// Meridian — the design system's source of truth.
//
// Every value the two theme blocks in src/styles.css declare for the palette
// lives here first. design-system-sync.test.ts fails when styles.css drifts
// from this file, and design-system-contrast.test.ts fails when a change here
// breaks a contrast floor, so a palette change starts here, is solved with
// ladder.mjs, and is then copied into the :root / .dark blocks.
//
// Day is Meridian's paper: a magnitude ladder solved in contrast space at a
// 1.80x step, m2 at 5.16:1. Night is the charcoal ladder, adopted 2026-10-25:
// surfaces separate by value instead of shadow, and the muted rung is solved
// to clear AA on the lightest ground that carries text (raised floats and
// cards), which puts it at 5.22:1 on the working surface, Day's own figure.

/** Grounds that carry text. Every text rung and pigment is checked on each. */
export const TEXT_GROUNDS = ["page", "main", "raised", "sunk", "sidebar"];

/** Grounds a status pigment is set on as text. Pigments never sit in wells. */
export const PIGMENT_GROUNDS = ["page", "main", "raised", "sidebar"];

export const DAY = {
  name: "Day",
  // Surfaces: the page the app sits on, the working surface, the raised value
  // (cards and floats), the sunk value (inputs, wells), the receding sidebar.
  page: "#f5f6f6",
  main: "#fafbfb",
  raised: "#ffffff",
  panelStrong: "#fefefe",
  sunk: "#edeeee",
  sidebar: "#f2f3f3",
  // The magnitude ladder on --bg-main: 16.73, 9.32, 5.16, 2.87, 1.60.
  ink0: "#171b1d",
  ink1: "#424547",
  ink2: "#696b6d",
  ink3: "#939697",
  ink4: "#c8c9ca",
  // A placeholder is inactive, not secondary: m4, deliberately below 3:1 (the
  // editor carries its own accessible name).
  placeholder: "#c8c9ca",
  line: "rgba(23, 27, 29, 0.12)",
  lineStrong: "rgba(23, 27, 29, 0.22)",
  ring: "#696b6d",
  selection: "#c8c9ca",
  // Pigments. Brass means running and nothing else.
  live: "#8a6a12",
  success: "#047857",
  warn: "#b45309",
  danger: "#c62828",
  viewer: "#e5e5e5",
  // The one shadow in the system: floats (menus, popovers, dialogs, sheets,
  // toasts). Cards and tiles sit by value and an edge, and cast none.
  floatShadow: "0 24px 48px -16px rgba(23, 27, 29, 0.22), 0 2px 6px -2px rgba(23, 27, 29, 0.1)",
  // Raised equals the page here to within 1.03x, so a resting card keeps a
  // hairline edge; Night's raised value is a real step and needs none.
  raisedEdge: "var(--line)",
};

export const NIGHT = {
  name: "Night",
  page: "#17191b",
  main: "#1c1e21",
  raised: "#26292c",
  panelStrong: "#26292c",
  sunk: "#141618",
  sidebar: "#212326",
  // The charcoal ladder on --bg-main: 14.12, 8.04, 5.22, 2.99, 1.51. m2 is
  // solved on the raised ground (4.57:1), the lightest that holds text.
  ink0: "#ebeced",
  ink1: "#b3b4b5",
  ink2: "#8f9091",
  ink3: "#676869",
  ink4: "#3b3c3d",
  // Matched to Day's ghost weight by lightness, not by ratio.
  placeholder: "color-mix(in oklab, var(--text-muted) 50%, var(--bg-panel-strong) 50%)",
  line: "rgba(235, 236, 237, 0.12)",
  lineStrong: "rgba(235, 236, 237, 0.22)",
  ring: "#8f9091",
  selection: "#3b3c3d",
  live: "#d9ad4a",
  success: "#7db78f",
  warn: "#d08b52",
  danger: "#d5766f",
  viewer: "#08090b",
  floatShadow: "0 24px 48px -16px rgba(0, 0, 0, 0.55), 0 2px 6px -2px rgba(0, 0, 0, 0.3)",
  raisedEdge: "transparent",
};

/**
 * Interaction and control values, mixed from the theme's own ink: hover, then
 * pressed or open; the same two steps on a tonal (sunk) control; the edge of
 * an unchecked checkbox or switch, which owes 3:1 on every ground; and the
 * highlighted row of a list.
 */
export const STATE = {
  hoverFill: "color-mix(in oklab, var(--text-main) 6%, transparent)",
  activeFill: "color-mix(in oklab, var(--text-main) 12%, transparent)",
  tonalHover: "color-mix(in oklab, var(--muted) 90%, var(--text-main) 10%)",
  tonalActive: "color-mix(in oklab, var(--muted) 84%, var(--text-main) 16%)",
  controlEdge: "color-mix(in oklab, var(--text-main) 50%, transparent)",
  // The highlighted row of a menu, select or command list: the pressed step,
  // which reads as a keyboard position where the hover step (1.10:1) did not.
  menuHighlight: "var(--active-fill)",
};

/** Corner radii by role (px). Marks, chips and rows, controls, cards, panels, sheets. */
export const RADIUS = { xs: 4, sm: 8, control: 10, md: 12, lg: 16, xl: 20, pill: 999 };

/**
 * One curve; durations by kind of change (ms). Hover arrives fast and leaves
 * calm; floats settle a few pixels into place rather than zoom; anything
 * leaving fades, opacity only.
 */
export const MOTION = {
  ease: "cubic-bezier(0.16, 1, 0.3, 1)",
  press: 40,
  hoverIn: 60,
  color: 160,
  exit: 120,
  tooltip: 160,
  float: 200,
  dialog: 200,
  geometry: 220,
  sheet: 240,
  sidebar: 280,
  floatSettlePx: 4,
  dialogSettlePx: 6,
};
