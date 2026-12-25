// Meridian: the design system's source of truth.
//
// `node design-system/build-tokens.mjs` writes src/tokens.css from this file, and
// design-system-sync.test.ts fails when the two differ. A palette change starts here, is solved with
// ladder.mjs, and is checked by design-system-contrast.test.ts, so nobody edits a value in CSS.
//
// Day is Meridian's paper: a ladder of ink solved in contrast space at a 1.80x step, ink 2 at 5.16:1.
// Night is the charcoal ladder adopted 2026-10-25: surfaces separate by value instead of shadow, and
// ink 2 is solved to clear 4.5:1 on the lightest ground that carries text (raised), which puts it at
// 5.22:1 on the working surface, Day's own figure.

/** Grounds that carry text. Every text rung is checked on each. */
export const TEXT_GROUNDS = ["page", "main", "raised", "sunk", "sidebar"];

/** Grounds a status pigment is set on as text. Pigments never sit in wells. */
export const PIGMENT_GROUNDS = ["page", "main", "raised", "sidebar"];

export const DAY = {
  name: "Day",
  // Surfaces: the page the app sits on, the working surface, the raised value (cards and floats), the
  // sunk value (inputs and wells), the receding sidebar.
  page: "#f5f6f6",
  main: "#fafbfb",
  raised: "#ffffff",
  sunk: "#edeeee",
  sidebar: "#f2f3f3",
  // The ladder on `main`: 16.73, 9.32, 5.16, 2.87, 1.60. 0 to 2 carry words; 3 and 4 are marks.
  ink0: "#171b1d",
  ink1: "#424547",
  ink2: "#696b6d",
  ink3: "#939697",
  ink4: "#c8c9ca",
  placeholder: "var(--text-muted)",
  line: "rgba(23, 27, 29, 0.12)",
  lineStrong: "rgba(23, 27, 29, 0.22)",
  ring: "#696b6d",
  selection: "var(--mark-faint)",
  // Pigments. Brass means running and nothing else.
  live: "#8a6a12",
  success: "#047857",
  warn: "#b45309",
  danger: "#c62828",
  // The thinking constellation. Ink 3 in Day, where 36px of moving brass would outweigh the words beside it.
  thinking: "#939697",
  // Words on a filled ink or danger control.
  onInk: "#ffffff",
  // Code inside a sentence. The violet belongs to code and appears nowhere else.
  codeInk: "#5b4bc4",
  codeFill: "rgba(103, 88, 220, 0.1)",
  // A highlighter on paper: only <mark> in answers and notes.
  highlight: "rgba(246, 205, 90, 0.38)",
  // Values in the text and data viewer, quiet enough to read a file by.
  syntaxString: "#0f6e56",
  syntaxNumber: "#185fa5",
  syntaxBool: "#993c1d",
  viewer: "#e5e5e5",
  // Where a picture has nothing to show: told from the ground around it and from the black in it.
  viewerPending: "#c3c5c7",
  // The one shadow in the system: floats (menus, popovers, dialogs, sheets, toasts).
  floatShadow: "0 24px 48px -16px rgba(23, 27, 29, 0.22), 0 2px 6px -2px rgba(23, 27, 29, 0.1)",
  // Raised is within 1.03x of the page here, so what sits keeps a hairline; Night's step needs none.
  raisedEdge: "var(--line)",
  // A field is told by its ground, so its edge shows only when someone asks for more contrast.
  fieldEdge: "transparent",
  segmentOn: "#ffffff",
};

export const NIGHT = {
  name: "Night",
  page: "#17191b",
  main: "#1c1e21",
  raised: "#26292c",
  sunk: "#141618",
  sidebar: "#212326",
  // The ladder on `main`: 14.12, 8.04, 5.22, 2.99, 1.51. Ink 2 is solved on `raised` (4.57:1).
  ink0: "#ebeced",
  ink1: "#b3b4b5",
  ink2: "#8f9091",
  ink3: "#676869",
  ink4: "#3b3c3d",
  placeholder: "var(--text-muted)",
  line: "rgba(235, 236, 237, 0.12)",
  lineStrong: "rgba(235, 236, 237, 0.22)",
  ring: "#8f9091",
  selection: "var(--mark-faint)",
  live: "#d9ad4a",
  success: "#7db78f",
  warn: "#d08b52",
  danger: "#d5766f",
  thinking: "var(--accent-live)",
  onInk: "#1c1e21",
  codeInk: "#a89ef2",
  codeFill: "rgba(158, 146, 246, 0.14)",
  highlight: "rgba(246, 205, 90, 0.26)",
  syntaxString: "#5dcaa5",
  syntaxNumber: "#85b7eb",
  syntaxBool: "#f0997b",
  viewer: "#08090b",
  viewerPending: "#303338",
  floatShadow: "0 24px 48px -16px rgba(0, 0, 0, 0.55), 0 2px 6px -2px rgba(0, 0, 0, 0.3)",
  raisedEdge: "transparent",
  fieldEdge: "transparent",
  segmentOn: "rgba(235, 236, 237, 0.16)",
};

/** Where each palette key lives in CSS. */
export const PALETTE_VARS = {
  page: "--bg-page",
  main: "--bg-main",
  raised: "--bg-raised",
  sunk: "--bg-sunk",
  sidebar: "--sidebar",
  ink0: "--text-main",
  ink1: "--text-secondary",
  ink2: "--text-muted",
  ink3: "--mark",
  ink4: "--mark-faint",
  placeholder: "--placeholder",
  line: "--line",
  lineStrong: "--line-strong",
  ring: "--ring",
  selection: "--selection-bg",
  live: "--accent-live",
  success: "--status-success",
  warn: "--status-warn",
  danger: "--danger",
  thinking: "--thinking-ink",
  onInk: "--on-ink",
  codeInk: "--inline-code-ink",
  codeFill: "--inline-code-bg",
  highlight: "--highlight-wash",
  syntaxString: "--tv-string",
  syntaxNumber: "--tv-number",
  syntaxBool: "--tv-bool",
  viewer: "--viewer-bg",
  viewerPending: "--viewer-pending",
  floatShadow: "--shadow",
  raisedEdge: "--raised-edge",
  fieldEdge: "--field-edge",
  segmentOn: "--segment-on",
};

/** For someone who asks their system for more contrast: every line and edge takes the one an unchecked box has, 3:1 on every ground. */
export const MORE_CONTRAST = { line: "var(--control-edge)", lineStrong: "var(--control-edge)", raisedEdge: "var(--control-edge)", fieldEdge: "var(--control-edge)" };

/** Controls drawn over an image. The same in both themes, because the image is. Its ink holds 8:1 even over pure white. */
export const GLASS = { fill: "rgba(20, 22, 24, 0.78)", hover: "rgba(255, 255, 255, 0.12)", ink: "#f2f3f3" };

/** Drawn in or over the picture in Lens, so the same in both themes: a volume is light in the dark, and the lines over
 *  a slice have to stand out from any tissue. */
export const LENS = { volume: "#08090b", crosshair: "rgba(115, 223, 255, 0.92)", measure: "#ffcb5c" };

/** The dimming behind a dialog, a sheet or the phone drawer. */
export const SCRIM = "rgba(11, 14, 15, 0.4)";

/** Steps of the theme's own ink, laid over whatever is underneath, so one declaration serves every ground in both themes. */
export const STATE = {
  fill1: 6, // tonal at rest, ghost and rows on hover, a segmented track
  fill2: 12, // tonal on hover, ghost pressed, anything selected or highlighted
  fill3: 18, // tonal pressed or open
  solidOver: 88, // a control filled with ink (or danger), under the pointer: the rest is the ground
  solidDown: 78, // the same control, pressed
  controlEdge: 50, // the edge of an unchecked checkbox or switch: at least 3:1 on every ground
};
/** Opacity of a whole control that is off. */
export const DISABLED = 0.4;

/** Seven sizes. [size, line, weight, tracking in em, what it is for]. px at a 16px root. */
export const TYPE = {
  display: [26, 32, 300, -0.018, "The question on Home, and the line on the sign-in picture"],
  figure: [26, 32, 500, -0.015, "A headline number, the name of a note, an answer's first heading"],
  title: [20, 28, 600, -0.012, "The name of the screen, and an answer's second heading"],
  heading: [16, 24, 600, -0.006, "Cards, dialogs, sections, empty states, and the name of the screen on a phone"],
  reading: [16, 26, 400, 0, "Answers and notes, at most 45rem wide"],
  body: [14, 20, 430, 0, "Everything else in the interface"],
  action: [14, 20, 500, 0, "Labels you can press: buttons, tabs, places"],
  small: [13, 18, 430, 0, "Second lines, file names, segments"],
  caption: [12, 16, 430, 0, "Metadata, group labels, table heads"],
  micro: [11, 16, 500, 0, "Readouts drawn over an image"],
  code: [13, 20, 400, 0, "Code, paths, identifiers. Ultra Mono"],
};

/** Nine steps, named by their value in px. 2 only separates stacked rows. */
export const SPACE = [2, 4, 8, 12, 16, 20, 24, 32, 48];

/** Control heights. A track holds the next size down with 4 around it. The largest is also the least a finger can hit. */
export const CONTROL = { sm: 28, md: 36, lg: 44 };

/** Corner radii by role (px). An inner corner is the outer one less the gap between them. */
export const RADIUS = { mark: 4, inset: 6, row: 8, control: 10, card: 12, panel: 16, dialog: 20, pill: 999 };

/** The frame every screen shares (px, except the two measures). */
export const FRAME = {
  sidebar: 260,
  header: 72,
  gutter: 32,
  tabs: 40,
  list: 320,
  phoneHeader: 56,
  phoneGutter: 16,
  phoneTabs: 44,
  reading: "45rem",
  chat: "49rem",
};

/** What changes on a phone, set in one place. Every control reads these instead of a size. A finger needs the phone's
 *  controls on a screen of any width, so those change on a touch screen too. The frame follows the width alone. */
export const FORM = {
  desktop: { control: "--control-md", controlIn: "--control-sm", corner: "--radius-control", cornerIn: "--radius-inset", entry: "--font-size-body", gutter: "--frame-gutter", head: "--frame-header", tabs: "--frame-tabs", lead: "--space-20", tick: "--space-16" },
  phone: { control: "--control-lg", controlIn: "--control-md", corner: "--radius-card", cornerIn: "--radius-row", entry: "--font-size-reading", gutter: "--frame-phone-gutter", head: "--frame-phone-header", tabs: "--frame-phone-tabs", lead: "--space-12", tick: "--space-20" },
};
export const FORM_FRAME = ["gutter", "head", "lead"];
export const FORM_VARS = { control: "--control", controlIn: "--control-in", corner: "--corner", cornerIn: "--corner-in", entry: "--entry-size", gutter: "--gutter", head: "--head", tabs: "--tabs", lead: "--lead", tick: "--tick" };

/** Stacking order. A menu or a tooltip can open from a dialog, so they sit above one. */
export const LAYER = { sticky: 10, nav: 20, dialog: 30, menu: 40, toast: 50 };

/** Two widths for the page. Anything finer is a container query on the component. */
export const BREAKPOINT = { phone: 720, wide: 1080 };

/** An icon is Lucide's at 16 (`size-4`), with Lucide's own stroke of 2: 1.33px there, beside the 1.40px stem of a
 *  500-weight label at 14. Of the controls, only those in the phone's top bar have a larger one. */
export const ICON = { phoneHeader: 20 };

/**
 * One curve; durations by kind of change (ms). Hover arrives fast and leaves calm; floats settle a few
 * pixels into place rather than zoom; anything leaving fades, opacity only.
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
  icon: 280,
  floatSettlePx: 4,
  dialogSettlePx: 6,
};

/** The colour-blind validated data palette. Series take 1 to 7 in order and 8 for "other"; amounts take seq. */
export const CHART = {
  day: {
    series: ["#1e65bd", "#c14701", "#00948d", "#b97c00", "#bd394e", "#6e34a0", "#399743", "#3c414b"],
    seq: ["#e4eefb", "#c1d6f2", "#96b7e2", "#6791ca", "#3a6aa8", "#1f4577", "#112845"],
  },
  night: {
    series: ["#4a92f2", "#e66933", "#00aca4", "#c18200", "#d34b5d", "#935ccb", "#4eaa55", "#b8bec8"],
    seq: ["#16223b", "#1f3a63", "#2f5991", "#4f7cbb", "#7ba0da", "#a8c4ec", "#d3e2f8"],
  },
};
