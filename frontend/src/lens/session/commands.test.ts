import { describe, expect, it } from "vitest";
import type { Vec2 } from "../engine/protocol";
import type { Command } from "../model/input";
import { middleOf, VOLUME } from "../model/layout";
import { chooseView, putPoint, setMeasuring, setSlice, toggleChannel } from "../model/state";
import {
  CELLS,
  GUESSED,
  ORGANS,
  PHOTO,
  reportOn,
  SCAN,
  sessionFor,
  SURFACE,
  type FileLike,
} from "../testing";
import type { LensState } from "../model/state";
import { actAt, channelLines, fit, run, stepSlices, zoomBy } from "./commands";

const open = (like: FileLike, change?: Partial<LensState>) => {
  const all = sessionFor(like, change);
  const { session, engine } = all;
  session.onReport(reportOn(session));
  engine.told.length = 0;
  const gestures = async () => {
    await new Promise((resolve) => requestAnimationFrame(resolve));
    return engine.told.filter((told) => "viewport" in told);
  };
  const press = (command: Command) => run(session, command);
  const state = () => session.state.get();
  return { ...all, gestures, press, state };
};
const MIDDLE = middleOf({ id: 2, look: "z", x: 0, y: 0, ...SURFACE });

describe("slices", () => {
  it("are gone through one by one and to the ends, and the new one is said", () => {
    const { press, state } = open(SCAN);
    expect(press({ kind: "slice", steps: 1 })).toBe("Slice 22 of 40");
    expect(press({ kind: "slice", steps: -10 })).toBe("Slice 12 of 40");
    expect(press({ kind: "slice-end", end: "first" })).toBe("Slice 1 of 40");
    expect(press({ kind: "slice-end", end: "last" })).toBe("Slice 40 of 40");
    expect(state().point).toEqual([256, 256, 39]);
  });

  it("move in the tile that has the focus", () => {
    const { session, press, state } = open(SCAN, { view: "slices" });
    session.setFocus(0);
    expect(press({ kind: "slice", steps: 1 })).toBe("Slice 258 of 512");
    expect(state().point).toEqual([257, 256, 20]);
    session.setFocus(VOLUME);
    expect(press({ kind: "slice", steps: 1 })).toBeNull();
    expect(press({ kind: "slice-end", end: "last" })).toBeNull();
  });

  it("are not there in a flat picture", () => {
    const { session, press } = open(PHOTO);
    expect(press({ kind: "slice", steps: 1 })).toBeNull();
    expect(press({ kind: "slice-end", end: "last" })).toBeNull();
    expect(stepSlices(session, session.tiles.get()[0], 1)).toBeNull();
  });
});

describe("the key that plays", () => {
  it("plays time, and stops what plays, and says where that is", () => {
    const { session, press } = open(CELLS, { time: 3 });
    expect(press({ kind: "play" })).toBe("Playing");
    expect(session.player.playing.get()).toBe("time");
    expect(press({ kind: "play" })).toBe("Paused. Time 4 of 12");
    session.player.play(2);
    expect(press({ kind: "play" })).toBe("Paused. Slice 49 of 96");
  });

  it("without time plays the slices of the tile that has the focus", () => {
    const { session, press } = open(SCAN, { view: "slices" });
    session.setFocus(0);
    press({ kind: "play" });
    expect(session.player.playing.get()).toBe(0);
  });

  it("does nothing where there is nothing to go through", () => {
    expect(open(PHOTO).press({ kind: "play" })).toBeNull();
    expect(open(SCAN, { view: "volume" }).press({ kind: "play" })).toBeNull();
  });
});

it("ends what plays when somebody goes along it, also where there is no step further on", () => {
  const { session, press } = open(CELLS, { time: 11 });
  session.player.play("time");
  expect(press({ kind: "slice-end", end: "last" })).toBe("Slice 96 of 96");
  expect(session.player.playing.get()).toBe("time");
  expect(press({ kind: "time", steps: 1 })).toBe("Time 12 of 12");
  expect(session.player.playing.get()).toBeNull();
  const commands: Command[] = [{ kind: "slice", steps: 1 }, { kind: "slice-end", end: "last" }];
  for (const command of commands) {
    session.player.play(2);
    expect(press(command)).toBe("Slice 96 of 96");
    expect(session.player.playing.get()).toBeNull();
  }
});

it("stands still for a line, and for a point if slices are played", () => {
  const { session } = open(CELLS);
  session.player.play("time");
  actAt(session, MIDDLE, 4);
  expect(session.player.playing.get()).toBe("time");
  session.player.play(2);
  actAt(session, MIDDLE, 0);
  expect(session.player.playing.get()).toBeNull();
  session.player.play("time");
  session.apply(setMeasuring(true));
  actAt(session, MIDDLE, 4);
  expect(session.player.playing.get()).toBeNull();
  expect(session.state.get().line).toMatchObject({ time: 0 });
});

it("goes through the time points and says which one it is", () => {
  const { press, state } = open(CELLS);
  expect(press({ kind: "time", steps: 3 })).toBe("Time 4 of 12");
  expect(state().time).toBe(3);
});

describe("the camera", () => {
  it("is moved and turned in the tile that has the focus", async () => {
    const { press, gestures } = open(SCAN);
    press({ kind: "pan", dx: 40, dy: 0 });
    expect(await gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 40, dy: 0 } }]);
  });

  it("zooms at a pixel, else at the point, else in the middle", async () => {
    const { session, gestures } = open(SCAN);
    zoomBy(session, 2, [10, 20]);
    zoomBy(session, 2);
    session.apply(putPoint([100, 256, 20]));
    zoomBy(session, 2);
    const point = session.pointIn(session.tiles.get()[0]);
    const places = (await gestures()).map((told) =>
      "gesture" in told && told.gesture.kind === "zoom" ? [told.gesture.x, told.gesture.y] : null,
    );
    expect(places).toEqual([[10, 20], MIDDLE, point]);
  });

  it("shows everything again", async () => {
    const { session, gestures, press } = open(SCAN, { view: "slices" });
    press({ kind: "fit" });
    fit(session, session.tiles.get()[3]);
    expect(await gestures()).toEqual([
      { viewport: 2, gesture: { kind: "fit" } },
      { viewport: VOLUME, gesture: { kind: "fit" } },
    ]);
  });
});

describe("a click", () => {
  it("puts the point there and says where that is", () => {
    const { session, state } = open(SCAN);
    expect(actAt(session, MIDDLE, 12)).toMatch(/mm$/);
    expect(state()).toMatchObject({ point: [256, 256, 20], isPointSet: true });
  });

  it("on the point takes it away, but only in 2D", () => {
    const flat = open(SCAN, { isPointSet: true });
    actAt(flat.session, [MIDDLE[0] + 11, MIDDLE[1]], 12);
    expect(flat.state().isPointSet).toBe(false);

    const three = open(SCAN, { view: "slices", isPointSet: true });
    actAt(three.session, middleOf(three.session.tiles.get()[0]), 12);
    expect(three.state().isPointSet).toBe(true);
  });

  it("beside the data does nothing", () => {
    const { session, state } = open(SCAN);
    const before = state();
    expect(actAt(session, [MIDDLE[0], 1], 12)).toBeNull();
    expect(state()).toBe(before);
  });

  it("with Enter is one in the middle of the tile, twice puts the point and takes it away", () => {
    const { press, state } = open(SCAN);
    expect(press({ kind: "act" })).toMatch(/mm$/);
    expect(state().isPointSet).toBe(true);
    press({ kind: "act" });
    expect(state().isPointSet).toBe(false);
  });
});

describe("measuring", () => {
  const at = ([x, y]: Vec2, dx: number): Vec2 => [x + dx, y];

  it("takes two clicks and says how long it is", () => {
    const { session, press, state } = open(SCAN);
    expect(press({ kind: "measure" })).toBe("Measuring");
    expect(actAt(session, MIDDLE, 12)).toBe("First end");
    expect(actAt(session, at(MIDDLE, 100), 12)).toBe("33.16 mm");
    expect(state().line?.isDone).toBe(true);
    expect(state().isPointSet).toBe(false);
    expect(press({ kind: "measure" })).toBe("Measuring is off");
    expect(state().line).toBeNull();
  });

  it("says so if nobody knows how long it is", () => {
    const { session, press } = open(GUESSED, { across: 1 });
    press({ kind: "measure" });
    actAt(session, MIDDLE, 12);
    expect(actAt(session, [MIDDLE[0], MIDDLE[1] + 50], 12)).toBe("Unknown length");
  });

  it("is there in Slices, whichever tile has the focus, and not in the volume view", () => {
    const { session, press } = open(SCAN, { view: "slices" });
    session.setFocus(VOLUME);
    expect(press({ kind: "measure" })).toBe("Measuring");
    session.apply(setMeasuring(false));
    session.apply(chooseView("volume"));
    expect(press({ kind: "measure" })).toBeNull();
  });
});

it("ends one thing at a time with Esc: the measuring, then the point in 2D", () => {
  const { press, state } = open(SCAN, { isMeasuring: true, isPointSet: true });
  expect(press({ kind: "back" })).toBe("Measuring is off");
  expect(state()).toMatchObject({ isMeasuring: false, isPointSet: true });
  expect(press({ kind: "back" })).toBe("");
  expect(state().isPointSet).toBe(false);
  expect(press({ kind: "back" })).toBeNull();
});

it("does not take the point away in Slices with Esc: all slices pass through it", () => {
  const { press, state } = open(SCAN, { view: "slices", isPointSet: true });
  expect(press({ kind: "back" })).toBeNull();
  expect(state().isPointSet).toBe(true);
});

describe("a number", () => {
  it("switches the channel in that line on and off, and says which one that is", () => {
    const { press, state } = open(CELLS);
    expect(press({ kind: "channel", line: 3 })).toBe("Cy5 on");
    expect(state().shown).toEqual([0, 1, 2, 3]);
    expect(press({ kind: "channel", line: 0 })).toBe("DAPI off");
    expect(state().shown).toEqual([1, 2, 3]);
    expect(press({ kind: "channel", line: 4 })).toBeNull();
  });

  it("says why nothing has changed: one channel stays, and there is room for eight", () => {
    const one = open(CELLS, { shown: [1] });
    expect(one.press({ kind: "channel", line: 1 })).toBe("GFP stays on");
    expect(one.state().shown).toEqual([1]);
    const nine = { size: [64, 64, 1], channels: Array(9).fill({}) } satisfies FileLike;
    const full = open(nine, { shown: [1, 2, 3, 4, 5, 6, 7, 8] });
    full.session.apply((state) => ({ ...state, tried: [0, 1] }));
    expect(full.press({ kind: "channel", line: 0 })).toBe("8 at most");
    expect(full.state().shown).toHaveLength(8);
  });

  it("means a line of the panel where not every channel has one", () => {
    const { session, press, state } = open({ size: [64, 64, 1], channels: Array(44).fill({}) });
    session.apply(toggleChannel(20));
    expect(channelLines(session)).toEqual([0, 1, 2, 20]);
    press({ kind: "channel", line: 3 });
    expect(state().shown).toEqual([0, 1, 2]);
    // It keeps its line.
    expect(channelLines(session)).toEqual([0, 1, 2, 20]);
  });

  it("does nothing where there is only one channel, or one colour", () => {
    expect(open(SCAN).press({ kind: "channel", line: 0 })).toBeNull();
    expect(open(PHOTO).press({ kind: "channel", line: 0 })).toBeNull();
    expect(open(ORGANS).press({ kind: "channel", line: 0 })).toBeNull();
  });
});

it("does and says nothing about a file that was left", () => {
  const { session, press, state } = open(SCAN);
  session.apply(setSlice(2, 3));
  session.close();
  const commands: Command[] = [
    { kind: "slice", steps: 1 },
    { kind: "slice-end", end: "last" },
    { kind: "fit" },
    { kind: "act" },
    { kind: "measure" },
  ];
  for (const command of commands) expect(press(command)).toBeNull();
  expect(stepSlices(session, session.tiles.get()[0], 1)).toBeNull();
  expect(state().point[2]).toBe(3);
});
