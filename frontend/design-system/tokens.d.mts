/* Types for tokens.mjs, so the app's tests import the source of truth under `strict`. Keep in step with it. */
export type Ground = "page" | "main" | "raised" | "sunk" | "sidebar";

export type PaletteKey =
  | Ground
  | "ink0" | "ink1" | "ink2" | "ink3" | "ink4"
  | "placeholder" | "line" | "lineStrong" | "ring" | "selection"
  | "live" | "success" | "warn" | "danger" | "thinking"
  | "onInk" | "codeInk" | "codeFill" | "highlight"
  | "syntaxString" | "syntaxNumber" | "syntaxBool"
  | "viewer" | "viewerPending" | "floatShadow" | "raisedEdge" | "fieldEdge" | "segmentOn";

export type MeridianTheme = { name: "Day" | "Night" } & Record<PaletteKey, string>;

export type TypeRole =
  | "display" | "figure" | "title" | "heading" | "reading"
  | "body" | "action" | "small" | "caption" | "micro" | "code";
type FormKey = "control" | "controlIn" | "corner" | "cornerIn" | "entry" | "gutter" | "head" | "tabs" | "lead" | "tick";

export declare const TEXT_GROUNDS: Ground[];
export declare const PIGMENT_GROUNDS: Ground[];
export declare const DAY: MeridianTheme;
export declare const NIGHT: MeridianTheme;
export declare const PALETTE_VARS: Record<PaletteKey, string>;
export declare const MORE_CONTRAST: Partial<Record<PaletteKey, string>>;
export declare const GLASS: { fill: string; hover: string; ink: string };
export declare const LENS: { volume: string; crosshair: string; measure: string };
export declare const SCRIM: string;
/** Percentages of the theme's own ink. */
export declare const STATE: { fill1: number; fill2: number; fill3: number; solidOver: number; solidDown: number; controlEdge: number };
export declare const DISABLED: number;
/** [size, line height, weight, tracking in em, use], px at a 16px root. */
export declare const TYPE: Record<TypeRole, [number, number, number, number, string]>;
export declare const SPACE: number[];
export declare const CONTROL: { sm: number; md: number; lg: number };
export declare const RADIUS: Record<"mark" | "inset" | "row" | "control" | "card" | "panel" | "dialog" | "pill", number>;
export declare const FRAME: Record<string, number | string>;
export declare const FORM: { desktop: Record<FormKey, string>; phone: Record<FormKey, string> };
export declare const FORM_FRAME: FormKey[];
export declare const FORM_VARS: Record<FormKey, string>;
export declare const LAYER: { sticky: number; nav: number; dialog: number; menu: number; toast: number };
export declare const BREAKPOINT: { phone: number; wide: number };
export declare const ICON: { phoneHeader: number };
export declare const MOTION: { ease: string } & Record<
  | "press" | "hoverIn" | "color" | "exit" | "tooltip" | "float" | "dialog"
  | "geometry" | "sheet" | "sidebar" | "floatSettlePx" | "dialogSettlePx",
  number
>;
type ChartPalette = { series: string[]; seq: string[] };
export declare const CHART: { day: ChartPalette; night: ChartPalette };
