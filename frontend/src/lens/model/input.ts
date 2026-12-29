/** What wheel, keys and drags mean. Moving a finger or a key says nothing by itself: these
 * functions turn it into one of the things that can be done with a picture. */

// --- The wheel ---

export interface WheelLike {
  deltaX: number;
  deltaY: number;
  deltaMode: number;
  ctrlKey: boolean;
  metaKey: boolean;
}

/** On a trackpad this many pixels are one slice. */
const PIXELS_PER_SLICE = 30;
/** What is left of a movement is forgotten after this long. */
const PAUSE_MS = 200;
/** One slow notch of a wheel at a Mac. Faster ones are multiples of it. A trackpad gives whole
 * or half pixels. */
const MAC_NOTCH = 4.000244140625;

const isNotch = ({ deltaY, deltaMode }: WheelLike): boolean =>
  deltaMode !== 0 || Math.abs(deltaY) >= PIXELS_PER_SLICE || Number.isInteger(deltaY / MAC_NOTCH);

/** Whether a wheel moves up and down. Sideways it does nothing. */
export const isUpright = ({ deltaX, deltaY }: WheelLike): boolean =>
  deltaY !== 0 && Math.abs(deltaY) >= Math.abs(deltaX);

/** Pinching a trackpad arrives as a wheel with Ctrl. */
export const isPinch = ({ ctrlKey, metaKey }: WheelLike): boolean => ctrlKey || metaKey;

/** Turns the movement of a wheel into slices: one for every notch, and one for every 30 pixels
 * on a trackpad. One event is never more than one slice. */
export class WheelSteps {
  private rest = 0;
  private last = Number.NEGATIVE_INFINITY;

  /** 1 is the next slice, −1 the one before, and 0 none. */
  take(event: WheelLike, now: number): -1 | 0 | 1 {
    if (!isUpright(event)) return 0;
    const direction = event.deltaY > 0 ? 1 : -1;
    if (now - this.last > PAUSE_MS || Math.sign(this.rest) === -direction) this.rest = 0;
    this.last = now;
    if (isNotch(event)) {
      this.rest = 0;
      return direction;
    }
    this.rest += event.deltaY;
    if (Math.abs(this.rest) < PIXELS_PER_SLICE) return 0;
    this.rest -= direction * PIXELS_PER_SLICE;
    return direction;
  }
}

/** So many pixels on a trackpad zoom as much as one press of +. A pinch then follows the
 * fingers: a browser counts 100 for every 2.7 times that they are further apart. */
const PIXELS_PER_PRESS = { pinch: 22.3, scroll: 110 };

/** How much a wheel zooms: a notch as much as one press of +, and a trackpad as far as the
 * fingers go. One event is never more than one press. */
export const wheelZoom = ({ deltaY, deltaMode, ctrlKey }: WheelLike): number => {
  const { pinch, scroll } = PIXELS_PER_PRESS;
  const isWheel = deltaMode !== 0 || Number.isInteger(deltaY / MAC_NOTCH);
  const presses = isWheel ? Math.sign(deltaY) : deltaY / (ctrlKey ? pinch : scroll);
  return ZOOM_STEP ** -Math.min(Math.max(presses, -1), 1);
};

/** With a finger that moves up and down through the slices, this many pixels are one slice. */
export const FINGER_PIXELS_PER_SLICE = 8;

// --- Keys ---

export type Command =
  | { kind: "slice"; steps: number }
  | { kind: "slice-end"; end: "first" | "last" }
  | { kind: "time"; steps: number }
  /** CSS pixels. */
  | { kind: "pan" | "orbit"; dx: number; dy: number }
  | { kind: "zoom"; factor: number }
  | { kind: "fit" }
  /** The channel in this line of the panel, counted from 0. */
  | { kind: "channel"; line: number }
  /** What a click does, in the middle of the picture. */
  | { kind: "act" }
  | { kind: "measure" }
  /** Goes on by itself, or stops. */
  | { kind: "play" }
  /** Another picture of the store: of a plate the next well, or the next field of this one. */
  | { kind: "picture"; step: 1 | -1; isInWell: boolean }
  | { kind: "full-screen" }
  /** Ends one thing. */
  | { kind: "back" }
  | { kind: "keys" };

export interface KeyLike {
  key: string;
  /** Where the key is on the keyboard: `KeyF`, `Digit1`. */
  code: string;
  shiftKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  repeat: boolean;
}

/** One press of + or −. */
export const ZOOM_STEP = 1.25;
/** How far one press of an arrow moves or turns the picture, in CSS pixels. */
const MOVE = 40;
const ARROWS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};
const ZOOMS: Record<string, number> = {
  "+": ZOOM_STEP,
  "=": ZOOM_STEP,
  "-": 1 / ZOOM_STEP,
  _: 1 / ZOOM_STEP,
};
/** Up is the higher number, as on a slider. */
const SLICES: Record<string, number> = { ArrowUp: 1, ArrowDown: -1, PageUp: 10, PageDown: -10 };
const ONCE: Record<string, Command> = {
  "0": { kind: "fit" },
  Enter: { kind: "act" },
  Escape: { kind: "back" },
  "?": { kind: "keys" },
  f: { kind: "full-screen" },
  m: { kind: "measure" },
  " ": { kind: "play" },
};

const IS_LATIN = /^[\p{Script=Latin}\p{ASCII}]$/u;

/** What a key stands for. A keyboard for another script, such as Cyrillic, has no F: there the
 * key in the same place counts. */
const nameOf = ({ key, code }: KeyLike): string => {
  if (key.length > 1) return key;
  const [, inPlace] = /^(?:Key|Digit)(.)$/.exec(code) ?? [];
  const isOther = /^[\p{L}\p{M}\p{Nd}]$/u.test(key) && !IS_LATIN.test(key);
  return (isOther && inPlace ? inPlace : key).toLowerCase();
};

/** Whether this is the key that is held while a drag sets the contrast. With ⌘ or Ctrl it
 * copies. */
export const isContrastKey = (event: KeyLike): boolean =>
  nameOf(event) === "c" && !event.ctrlKey && !event.metaKey && !event.altKey;

/** What a key does with the picture. `null` if it is not one of ours. */
export const commandOf = (
  event: KeyLike,
  { isVolume, hasTime }: { isVolume: boolean; hasTime: boolean },
): Command | null => {
  const { shiftKey, repeat } = event;
  const key = nameOf(event);
  // These belong to the browser.
  if (event.ctrlKey || event.metaKey || event.altKey) return null;
  const arrow = ARROWS[key];
  if (arrow) {
    const [x, y] = arrow;
    // The picture goes where the arrow points to; the volume turns as if pushed there.
    if (shiftKey) return { kind: "pan", dx: x * MOVE, dy: y * MOVE };
    if (isVolume) return { kind: "orbit", dx: x * MOVE, dy: y * MOVE };
    if (x !== 0) return { kind: hasTime ? "time" : "slice", steps: x };
  }
  if (!isVolume) {
    if (key in SLICES) return { kind: "slice", steps: SLICES[key] };
    if (key === "Home") return { kind: "slice-end", end: "first" };
    if (key === "End") return { kind: "slice-end", end: "last" };
  }
  if (key in ZOOMS) return { kind: "zoom", factor: ZOOMS[key] };
  if (key === "n" || key === "p") {
    return { kind: "picture", step: key === "n" ? 1 : -1, isInWell: shiftKey };
  }
  // The others do something once, however long they are held.
  if (repeat) return null;
  if (/^[1-9]$/.test(key)) return { kind: "channel", line: Number(key) - 1 };
  return ONCE[key] ?? null;
};
