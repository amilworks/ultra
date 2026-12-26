import { describe, expect, it } from "vitest";
import {
  commandOf,
  FINGER_PIXELS_PER_SLICE,
  isPinch,
  isUpright,
  WheelSteps,
  type Command,
  type KeyLike,
  type WheelLike,
} from "./input";

const wheel = (deltaY: number, more: Partial<WheelLike> = {}): WheelLike => ({
  deltaX: 0,
  deltaY,
  deltaMode: 0,
  ctrlKey: false,
  metaKey: false,
  ...more,
});

describe("a wheel goes through the slices", () => {
  /** The steps that these events make, 16 ms apart. */
  const steps = (...events: (WheelLike | number)[]) => {
    const all = new WheelSteps();
    return events.map((event, n) =>
      all.take(typeof event === "number" ? wheel(event) : event, 1000 + 16 * n),
    );
  };
  const total = (all: number[]) => all.reduce((sum, step) => sum + step, 0);

  it("one for a notch, and what scrolls a page down goes to the next", () => {
    expect(steps(100, 120, -100)).toEqual([1, 1, -1]);
    expect(steps(wheel(3, { deltaMode: 1 }), wheel(-1, { deltaMode: 2 }))).toEqual([1, -1]);
  });

  it("one for a slow notch at a Mac, and one for a fast one", () => {
    // Macs count in multiples of this, a trackpad in whole or half pixels.
    expect(steps(4.000244140625, 8.00048828125, -4.000244140625)).toEqual([1, 1, -1]);
    expect(steps(4, 4.5, 8)).toEqual([0, 0, 0]);
  });

  it("one for every 30 pixels on a trackpad, of which none is lost", () => {
    expect(steps(20, 20, 20)).toEqual([0, 1, 1]);
    expect(total(steps(...Array<number>(100).fill(7)))).toBe(23);
    expect(total(steps(...Array<number>(60).fill(0.5)))).toBe(1);
    expect(total(steps(...Array<number>(60).fill(-0.5)))).toBe(-1);
  });

  it("never more than one in one event", () => {
    expect(steps(29, 29, 900, wheel(12, { deltaMode: 1 }))).toEqual([0, 1, 1, 1]);
  });

  it("without what is left from before a pause or from the other direction", () => {
    const paused = new WheelSteps();
    expect([paused.take(wheel(20), 0), paused.take(wheel(20), 201)]).toEqual([0, 0]);
    const slow = new WheelSteps();
    expect([slow.take(wheel(20), 0), slow.take(wheel(20), 200)]).toEqual([0, 1]);
    expect(steps(20, -20, -20)).toEqual([0, 0, -1]);
    expect(steps(20, 100, 29)).toEqual([0, 1, 0]);
    expect(steps(-100, -20)).toEqual([-1, 0]);
  });

  it("not sideways", () => {
    expect(steps(wheel(100, { deltaX: 101 }), wheel(0), wheel(20, { deltaX: 900 }))).toEqual([
      0, 0, 0,
    ]);
    expect(isUpright(wheel(100, { deltaX: 100 }))).toBe(true);
    expect(isUpright(wheel(20, { deltaX: -900 }))).toBe(false);
  });
});

it("a pinch on a trackpad arrives as a wheel with Ctrl", () => {
  expect(isPinch(wheel(3, { ctrlKey: true }))).toBe(true);
  expect(isPinch(wheel(3, { metaKey: true }))).toBe(true);
  expect(isPinch(wheel(3))).toBe(false);
});

it("a finger goes through the slices, one every 8 pixels", () => {
  expect(FINGER_PIXELS_PER_SLICE).toBe(8);
});

const press = (key: string, more: Partial<KeyLike> = {}): KeyLike => ({
  key,
  code: "",
  shiftKey: false,
  ctrlKey: false,
  metaKey: false,
  altKey: false,
  repeat: false,
  ...more,
});

const SLICES = { isVolume: false, hasTime: false };
const OVER_TIME = { isVolume: false, hasTime: true };
const VOLUME = { isVolume: true, hasTime: true };

/** Where the four arrows move or turn something: each straight on, and far enough to be seen. */
const ways = (commandFor: (key: string) => Command | null) => {
  const commands = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].map(commandFor);
  return {
    kinds: [...new Set(commands.map((command) => command?.kind))],
    ways: commands.map((command) => {
      if (!command || !("dx" in command)) return null;
      const { dx, dy } = command;
      if (Math.min(Math.abs(dx), Math.abs(dy)) > 0 || Math.hypot(dx, dy) < 10) return null;
      return dx === 0 ? (dy < 0 ? "up" : "down") : dx < 0 ? "left" : "right";
    }),
  };
};

describe("a key", () => {
  it.each<[string, Command]>([
    ["ArrowUp", { kind: "slice", steps: 1 }],
    ["ArrowDown", { kind: "slice", steps: -1 }],
    ["PageUp", { kind: "slice", steps: 10 }],
    ["PageDown", { kind: "slice", steps: -10 }],
    ["ArrowRight", { kind: "slice", steps: 1 }],
    ["ArrowLeft", { kind: "slice", steps: -1 }],
    ["Home", { kind: "slice-end", end: "first" }],
    ["End", { kind: "slice-end", end: "last" }],
    ["0", { kind: "fit" }],
    ["1", { kind: "channel", line: 0 }],
    ["9", { kind: "channel", line: 8 }],
    ["Enter", { kind: "act" }],
    ["m", { kind: "measure" }],
    [" ", { kind: "play" }],
    ["f", { kind: "full-screen" }],
    ["Escape", { kind: "back" }],
    ["?", { kind: "keys" }],
  ])("%s means the same in 2D and in Slices", (key, command) => {
    expect(commandOf(press(key), SLICES)).toEqual(command);
  });

  it("← and → go through the time where there is one", () => {
    expect(commandOf(press("ArrowRight"), OVER_TIME)).toEqual({ kind: "time", steps: 1 });
    expect(commandOf(press("ArrowLeft"), OVER_TIME)).toEqual({ kind: "time", steps: -1 });
    expect(commandOf(press("ArrowUp"), OVER_TIME)).toEqual({ kind: "slice", steps: 1 });
  });

  it("+ or = zooms in, and − out by as much", () => {
    const zoom = (key: string) => {
      const command = commandOf(press(key), SLICES);
      return command?.kind === "zoom" ? command.factor : null;
    };
    expect(zoom("+")).toBeGreaterThan(1);
    expect([zoom("="), zoom("_")]).toEqual([zoom("+"), zoom("-")]);
    expect((zoom("+") ?? 0) * (zoom("-") ?? 0)).toBeCloseTo(1, 12);
  });

  it("turns a volume as if it was pushed in the direction of the arrow", () => {
    expect(ways((key) => commandOf(press(key), VOLUME))).toEqual({
      kinds: ["orbit"],
      ways: ["left", "right", "up", "down"],
    });
  });

  it("does nothing with slices where there are none", () => {
    expect(["Home", "End", "PageUp"].map((key) => commandOf(press(key), VOLUME))).toEqual([
      null,
      null,
      null,
    ]);
  });

  it.each([SLICES, OVER_TIME, VOLUME])("with Shift an arrow moves the picture: %j", (where) => {
    expect(ways((key) => commandOf(press(key, { shiftKey: true }), where))).toEqual({
      kinds: ["pan"],
      ways: ["left", "right", "up", "down"],
    });
  });

  it.each(["ctrlKey", "metaKey", "altKey"])("with %s belongs to the browser", (modifier) => {
    for (const key of ["f", "0", "+", "ArrowLeft", "1"]) {
      expect(commandOf(press(key, { [modifier]: true }), SLICES)).toBeNull();
    }
  });

  it("goes on while it is held if it moves something, and else acts once", () => {
    const held = (key: string) => commandOf(press(key, { repeat: true }), SLICES);
    expect(["ArrowUp", "PageDown", "+", "-"].map((key) => held(key) !== null)).toEqual([
      true,
      true,
      true,
      true,
    ]);
    expect(["m", "f", "1", "Enter", "Escape", "0"].map(held)).toEqual(Array(6).fill(null));
  });

  it("counts whatever its letter is written like", () => {
    expect(commandOf(press("F", { shiftKey: true }), SLICES)).toEqual({ kind: "full-screen" });
    expect(commandOf(press("M"), SLICES)).toEqual({ kind: "measure" });
    // Digits need Shift on a French keyboard.
    const three = press("3", { code: "Digit3", shiftKey: true });
    expect(commandOf(three, SLICES)).toEqual({ kind: "channel", line: 2 });
  });

  it.each<[string, string, string, Command | null]>([
    ["Russian", "а", "KeyF", { kind: "full-screen" }],
    ["Russian", "Ь", "KeyM", { kind: "measure" }],
    ["Greek", "μ", "KeyM", { kind: "measure" }],
    ["Arabic", "٣", "Digit3", { kind: "channel", line: 2 }],
    ["Thai", "ุ", "Digit6", { kind: "channel", line: 5 }],
    // In the place of a sign no key of ours is known by its place.
    ["Russian", "х", "BracketLeft", null],
    // These have letters of ours, so the letter decides and not its place.
    ["French", "m", "Semicolon", { kind: "measure" }],
    ["French", "é", "Digit2", null],
    ["French", ",", "KeyM", null],
    ["Turkish", "ğ", "BracketLeft", null],
    ["British", "£", "Digit3", null],
  ])("on a %s keyboard: %s", (_, key, code, command) => {
    expect(commandOf(press(key, { code }), SLICES)).toEqual(command);
  });

  it.each(["a", "Tab", "Shift", "Dead", "Unidentified", ""])("%j is not ours", (key) => {
    expect(commandOf(press(key, { code: "KeyF" }), SLICES)).toBeNull();
  });
});
