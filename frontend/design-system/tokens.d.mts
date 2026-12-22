/* Types for tokens.mjs, so the app's tests import the design-side source of
   truth under `strict`. Keep in step with tokens.mjs. */
export type Ground = "page" | "main" | "raised" | "sunk" | "sidebar";

export interface MeridianTheme {
  name: "Day" | "Night";
  page: string;
  main: string;
  raised: string;
  panelStrong: string;
  sunk: string;
  sidebar: string;
  ink0: string;
  ink1: string;
  ink2: string;
  ink3: string;
  ink4: string;
  placeholder: string;
  line: string;
  lineStrong: string;
  ring: string;
  selection: string;
  live: string;
  success: string;
  warn: string;
  danger: string;
  viewer: string;
  floatShadow: string;
  raisedEdge: string;
}

export declare const TEXT_GROUNDS: Ground[];
export declare const PIGMENT_GROUNDS: Ground[];
export declare const DAY: MeridianTheme;
export declare const NIGHT: MeridianTheme;
export declare const STATE: {
  hoverFill: string;
  activeFill: string;
  tonalHover: string;
  tonalActive: string;
  controlEdge: string;
  menuHighlight: string;
};
export declare const RADIUS: {
  xs: number;
  sm: number;
  control: number;
  md: number;
  lg: number;
  xl: number;
  pill: number;
};
export declare const MOTION: {
  ease: string;
  press: number;
  hoverIn: number;
  color: number;
  exit: number;
  tooltip: number;
  float: number;
  dialog: number;
  geometry: number;
  sheet: number;
  sidebar: number;
  floatSettlePx: number;
  dialogSettlePx: number;
};
