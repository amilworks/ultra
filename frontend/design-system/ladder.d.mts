/* Types for ladder.mjs, so the app's tests import the solver under `strict`.
   Keep in step with ladder.mjs. */
export interface Rung {
  rung: string;
  target: number;
  hex: string;
  measured: number;
}

export declare const luminance: (hex: string) => number;
export declare const contrast: (a: string, b: string) => number;
export declare const over: (color: string, ground: string) => string;
export declare const solveInk: (
  ground: string,
  ratio: number,
  options?: { tint?: [number, number, number] }
) => string;
export declare const ladder: (
  ground: string,
  options: { anchor: number; step: number; tint?: [number, number, number] }
) => Rung[];
