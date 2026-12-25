import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Vec2, Vec3, ViewportReport } from "../../engine/protocol";
import { middleOf, VOLUME, type Tile } from "../../model/layout";
import { putPoint, setWindow, type LensState } from "../../model/state";
import type { LensSession } from "../../session/session";
import {
  CELLS,
  DEEP_PHOTO,
  GUESSED,
  ORGANS,
  PHOTO,
  reportOn,
  SCAN,
  sessionFor,
  SURFACE,
  type FileLike,
} from "../../testing";
import { Hand, type PointerLike } from "./hand";

const MOUSE = { pointerId: 1, pointerType: "mouse", button: 0, shiftKey: false };
const RIGHT = { button: 2 };
const FINGER = { pointerType: "touch" };
const OTHER_FINGER = { pointerType: "touch", pointerId: 2 };

const MIDDLE = middleOf({ id: 2, look: "z", x: 0, y: 0, ...SURFACE });
/** Between two tiles. */
const GAP: Vec2 = [386, 100];

const nextFrame = () => vi.advanceTimersByTime(20);

/** Where the lines of the crosshair meet in a tile, which has to have it in sight. */
const crosshairIn = (session: LensSession, tile: Tile): Vec2 => {
  const pixel = session.pointIn(tile);
  if (!pixel) throw new Error("The point is out of sight");
  return pixel;
};

/** The engine draws all slices around the middle of the data, so many pixels to a millimetre, and
 * so many pixels to the right of that. */
const goCloser = (session: LensSession, zoom: number, right = 0) => {
  const { size, spacing } = session.file;
  const report = reportOn(session);
  const tiles = session.tiles.get();
  const viewports = report.viewports.map((viewport, place): ViewportReport => {
    const { plane } = viewport;
    if (!plane) return viewport;
    const [x, y] = middleOf(tiles[place]);
    const stepOf = (step: Vec3) =>
      step.map((part, axis) => Math.sign(part) / (zoom * spacing[axis])) as Vec3;
    const [du, dv] = [stepOf(plane.frame.du), stepOf(plane.frame.dv)];
    const origin = plane.frame.origin.map((start, axis) => {
      const way = (x + right) * du[axis] + y * dv[axis];
      return way === 0 ? start : (size[axis] - 1) / 2 - way;
    }) as Vec3;
    return { ...viewport, fitted: false, plane: { ...plane, frame: { origin, du, dv } } };
  });
  session.onReport({ ...report, viewports });
};

/** An open file, and a hand on its pictures. */
const open = (like: FileLike, change: Partial<LensState> = {}) => {
  const { session, engine } = sessionFor(like, change);
  /** The engine has drawn everything. */
  const draw = (seen: Partial<ViewportReport> = {}) => {
    const report = reportOn(session);
    const viewports = report.viewports.map((viewport) => ({ ...viewport, ...seen }));
    session.onReport({ ...report, viewports });
  };
  draw();
  const said: string[] = [];
  const hand = new Hand(session, (text) => said.push(text));
  /** How the pictures were moved since the last question. */
  const gestures = () => {
    nextFrame();
    return engine.told.splice(0).flatMap((told) => ("gesture" in told ? [told] : []));
  };
  gestures();
  const pointer = (kind: Partial<PointerLike> = {}) => {
    const event = () => ({ ...MOUSE, ...kind, timeStamp: Date.now() });
    const down = (at: Vec2) => hand.goDown(event(), at);
    const move = (...places: Vec2[]) => places.forEach((at) => hand.move(event(), at));
    const up = (at: Vec2) => hand.goUp(event(), at);
    const click = (at: Vec2) => {
      down(at);
      up(at);
    };
    const drag = (from: Vec2, ...places: Vec2[]) => {
      down(from);
      move(...places);
      up(places[places.length - 1]);
    };
    return { down, move, up, click, drag, lose: () => hand.lose(event()) };
  };
  const wheel = (deltaY: number, at: Vec2, more: { [key: string]: unknown } = {}) => {
    const event = { deltaX: 0, deltaY, deltaMode: 0, ctrlKey: false, metaKey: false, buttons: 0 };
    hand.turnWheel({ ...event, timeStamp: Date.now(), ...more }, at);
  };
  const state = () => session.state.get();
  const tiles = session.tiles.get();
  return { session, engine, hand, said, draw, gestures, pointer, wheel, state, tiles };
};

type Mouse = ReturnType<ReturnType<typeof open>["pointer"]>;

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("a click", () => {
  it("puts the point there and says where that is", () => {
    const { pointer, state, said } = open(SCAN);
    pointer().click([MIDDLE[0] + 100, MIDDLE[1]]);
    expect(state()).toMatchObject({ isPointSet: true, point: [322, 256, 20] });
    expect(said).toEqual([expect.stringMatching(/ mm$/)]);
  });

  it.each([
    ["a mouse", {}, 3, 5],
    ["a finger", FINGER, 7, 9],
  ])("is one as long as %s has not moved more than a little", (_, kind, still, moved) => {
    const { pointer, state, gestures } = open(PHOTO);
    pointer(kind).drag([300, 300], [300 + moved, 300]);
    expect(state().isPointSet).toBe(false);
    expect(gestures()).toHaveLength(1);

    pointer(kind).drag([300, 300], [300 + still, 300]);
    expect(state().isPointSet).toBe(true);
    expect(gestures()).toEqual([]);
  });

  it.each([
    ["a mouse", {}, 11, 13],
    ["a finger", FINGER, 21, 23],
  ])("with %s takes the point away if it is close to it", (_, kind, near, far) => {
    const { pointer, state } = open(SCAN, { isPointSet: true });
    pointer(kind).click([MIDDLE[0] + far, MIDDLE[1]]);
    expect(state().isPointSet).toBe(true);

    vi.advanceTimersByTime(1000);
    pointer(kind).click([MIDDLE[0] + far + near, MIDDLE[1]]);
    expect(state().isPointSet).toBe(false);
  });

  it("with another button only chooses the tile that the keys act on", () => {
    const { pointer, session, state, tiles } = open(SCAN, { view: "slices" });
    const before = state();
    pointer(RIGHT).click(middleOf(tiles[1]));
    expect(session.activeTile()).toBe(tiles[1]);
    expect(state()).toBe(before);
  });

  it("between the tiles does nothing", () => {
    const { pointer, state, said } = open(SCAN, { view: "slices" });
    const before = state();
    pointer().click(GAP);
    expect(state()).toBe(before);
    expect(said).toEqual([]);
  });
});

describe("a double click", () => {
  const twice = ({ click }: { click: (at: Vec2) => void }, at: Vec2) => {
    click(at);
    vi.advanceTimersByTime(200);
    click(at);
  };

  it("takes back what its first click did", () => {
    const { pointer, state } = open(SCAN);
    pointer().click([300, 300]);
    const { point } = state();
    vi.advanceTimersByTime(1000);
    twice(pointer(), [500, 500]);
    expect(state()).toMatchObject({ point, isPointSet: true });

    vi.advanceTimersByTime(1000);
    twice(pointer(), [300, 300]);
    expect(state()).toMatchObject({ point, isPointSet: true });
  });

  it.each([
    ["to 100 %", 0.25, 4],
    ["to twice the size if that is more", 0.8, 2],
  ])("goes closer there while everything is in sight, %s", (_, zoom, factor) => {
    const { pointer, gestures, draw } = open(PHOTO);
    draw({ zoom });
    twice(pointer(), [300, 310]);
    expect(gestures()).toEqual([
      { viewport: 2, gesture: { kind: "zoom", factor, x: 300, y: 310 } },
    ]);
  });

  it("shows everything again once one is closer", () => {
    const { pointer, gestures, draw } = open(PHOTO);
    draw({ fitted: false });
    twice(pointer(), [300, 310]);
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "fit" } }]);
  });

  it("shows all of a volume", () => {
    const { pointer, gestures } = open(SCAN, { view: "volume" });
    twice(pointer(), MIDDLE);
    expect(gestures()).toEqual([{ viewport: VOLUME, gesture: { kind: "fit" } }]);
  });

  it("in Slices opens the slice in 2D, or the volume", () => {
    const slices = open(SCAN, { view: "slices" });
    const { point } = slices.state();
    twice(slices.pointer(), [500, 100]);
    expect(slices.state()).toMatchObject({ view: "2d", across: 1, point, isPointSet: false });

    const volume = open(SCAN, { view: "slices" });
    twice(volume.pointer(), middleOf(volume.tiles[3]));
    expect(volume.state().view).toBe("volume");
  });

  it("is two clicks if it is slow, or if the hand has moved between them", () => {
    const { pointer, state, gestures } = open(SCAN);
    pointer().click([300, 300]);
    vi.advanceTimersByTime(600);
    pointer().click([300, 300]);
    expect(state().isPointSet).toBe(false);

    vi.advanceTimersByTime(1000);
    pointer().click([300, 300]);
    pointer().click([340, 300]);
    expect(state().isPointSet).toBe(true);
    expect(gestures()).toEqual([]);
  });
});

describe("a drag", () => {
  it("takes the picture along, all of the way", () => {
    const { pointer, gestures } = open(SCAN);
    pointer().drag([100, 100], [103, 100], [110, 105], [200, 140]);
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 100, dy: 40 } }]);
  });

  it("turns a volume, and moves it with Shift", () => {
    const { pointer, gestures, tiles } = open(SCAN, { view: "slices" });
    const [x, y] = middleOf(tiles[3]);
    pointer().drag([x, y], [x + 30, y + 10]);
    expect(gestures()).toEqual([{ viewport: VOLUME, gesture: { kind: "orbit", dx: 30, dy: 10 } }]);
    pointer({ shiftKey: true }).drag([x, y], [x + 30, y + 10]);
    expect(gestures()).toEqual([{ viewport: VOLUME, gesture: { kind: "pan", dx: 30, dy: 10 } }]);
  });

  it("goes on in its tile when the hand leaves it", () => {
    const { pointer, gestures } = open(SCAN, { view: "slices" });
    pointer().drag([100, 100], [900, 900]);
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 800, dy: 800 } }]);
  });

  it("on the middle of the crosshair takes the point along", () => {
    const { pointer, session, gestures, tiles } = open(SCAN, { view: "slices" });
    const [x, y] = crosshairIn(session, tiles[0]);
    pointer().drag([x + 8, y - 5], [x + 108, y + 45]);
    const [nextX, nextY] = crosshairIn(session, tiles[0]);
    expect(Math.abs(nextX - (x + 100))).toBeLessThan(1);
    expect(Math.abs(nextY - (y + 50))).toBeLessThan(1);
    expect(gestures()).toEqual([]);
  });

  it("does not take the point out of the data", () => {
    const { pointer, session, state, tiles } = open(SCAN, { view: "slices" });
    const [x, y] = crosshairIn(session, tiles[1]);
    pointer().drag([x, y], [x, -2000]);
    expect(state().point).toEqual([256, 256, 0]);
  });

  it.each<Vec2>([
    [2000, 2000],
    [-2000, -2000],
  ])("keeps the point in sight in all slices, or they would jump after it", (x, y) => {
    const { pointer, session, state, tiles } = open(SCAN, { view: "slices" });
    const slices = tiles.filter(({ id }) => id !== VOLUME);
    goCloser(session, 6);
    for (const slice of slices) {
      const middle: Vec3 = [256, 256, 20];
      session.apply(putPoint(middle));
      pointer().drag(crosshairIn(session, slice), [x, y]);
      expect(state().point).not.toEqual(middle);
      expect(slices.map((each) => session.pointIn(each))).not.toContain(null);
    }
  });

  it("keeps the point in its slice, although the others do not have it in sight", () => {
    const { pointer, session, state, tiles } = open(SCAN, { view: "slices" });
    session.apply(putPoint([256, 256, 5]));
    goCloser(session, 6);
    pointer().drag(crosshairIn(session, tiles[0]), [380, 392]);
    const [x, y, z] = state().point;
    expect(x).toBeGreaterThan(256);
    expect(y).toBeGreaterThan(256);
    expect(z).toBe(5);
  });

  it("does not move the point along an axis on which a slice has no sample in sight", () => {
    const file = { ...SCAN, spacing: [0.1, 0.5, 5] as Vec3 };
    const { pointer, session, state, tiles } = open(file, { view: "slices" });
    // The tiles are a little higher than wide, so one shows the sample and one does not.
    goCloser(session, 772);
    const [x, y] = crosshairIn(session, tiles[0]);
    pointer().drag([x, y], [x + 80, y - 150]);
    expect(state().point).toEqual([257, 256, 20]);
  });

  it.each([
    ["with Shift", { view: "slices" }, { shiftKey: true }],
    ["without a crosshair", { view: "slices", hasCrosshair: false }, {}],
    ["in 2D", { view: "2d", isPointSet: true }, {}],
  ] as const)("on the point moves the picture %s", (_, change, kind) => {
    const { pointer, gestures, session, tiles } = open(SCAN, change);
    const [x, y] = crosshairIn(session, tiles[0]);
    pointer(kind).drag([x, y], [x + 50, y]);
    expect(gestures()).toHaveLength(1);
  });

  it("does nothing between the tiles, or with another button", () => {
    const { pointer, gestures, state } = open(SCAN, { view: "slices" });
    const before = state();
    pointer().drag(GAP, [200, 200]);
    pointer(RIGHT).drag([100, 100], [200, 200]);
    expect(gestures()).toEqual([]);
    expect(state()).toBe(before);
  });

  it("is over when the browser takes the pointer away", () => {
    const { pointer, gestures } = open(SCAN);
    const mouse = pointer();
    mouse.down([100, 100]);
    mouse.move([150, 100]);
    pointer(OTHER_FINGER).lose();
    mouse.move([170, 100]);
    mouse.lose();
    mouse.move([300, 100]);
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 70, dy: 0 } }]);
  });
});

describe("one finger", () => {
  it("goes through the slices at Fit, one for every 8 px, and up is the higher number", () => {
    const { pointer, state, gestures } = open(SCAN);
    const steps = Array.from({ length: 8 }, (_, step): Vec2 => [200, 395 - 5 * step]);
    pointer(FINGER).drag([200, 400], ...steps);
    expect(state().point[2]).toBe(25);
    pointer(FINGER).drag([200, 400], [200, 480]);
    expect(state().point[2]).toBe(15);
    expect(gestures()).toEqual([]);
  });

  it("goes through those of its tile", () => {
    const { pointer, state } = open(SCAN, { view: "slices" });
    pointer(FINGER).drag([450, 300], [450, 260]);
    expect(state().point).toEqual([256, 261, 20]);
  });

  it("moves the picture once one is closer, and where there is no depth", () => {
    const closer = open(SCAN);
    closer.draw({ fitted: false });
    closer.pointer(FINGER).drag([200, 400], [200, 300]);
    expect(closer.gestures()).toHaveLength(1);

    const flat = open(PHOTO);
    flat.pointer(FINGER).drag([200, 400], [200, 300]);
    expect(flat.gestures()).toHaveLength(1);
  });

  it("takes hold of the crosshair from further away than a mouse", () => {
    const { pointer, session, state, tiles } = open(SCAN, { view: "slices" });
    const [x, y] = crosshairIn(session, tiles[0]);
    pointer(FINGER).drag([x + 20, y], [x + 60, y]);
    expect(state().point[0]).toBeGreaterThan(300);
  });
});

describe("two fingers", () => {
  it("zoom and move the picture, so that each stays on what it is on", () => {
    const { pointer, gestures } = open(SCAN);
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down([300, 400]);
    other.down([400, 400]);
    other.move([500, 440]);
    expect(gestures()).toEqual([
      { viewport: 2, gesture: { kind: "pan", dx: 50, dy: 20 } },
      { viewport: 2, gesture: { kind: "zoom", factor: Math.hypot(200, 40) / 100, x: 400, y: 420 } },
    ]);
  });

  it("begin without a jump, although the first has already moved", () => {
    const { pointer, gestures } = open(PHOTO);
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down([300, 400]);
    one.move([340, 400]);
    gestures();
    other.down([500, 400]);
    expect(gestures()).toEqual([]);
    other.move([501, 400]);
    expect(gestures()).toEqual([
      { viewport: 2, gesture: { kind: "pan", dx: 0.5, dy: 0 } },
      { viewport: 2, gesture: { kind: "zoom", factor: 161 / 160, x: 420.5, y: 400 } },
    ]);
  });

  it("go on without a jump when one is lifted", () => {
    const { pointer, gestures, state } = open(PHOTO);
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down([300, 400]);
    other.down([500, 400]);
    other.move([520, 400]);
    gestures();
    one.up([300, 400]);
    expect(gestures()).toEqual([]);
    other.move([526, 403]);
    expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 6, dy: 3 } }]);
    other.up([526, 403]);
    expect(state().isPointSet).toBe(false);
  });

  it("are no click, however still they are", () => {
    const { pointer, state } = open(PHOTO);
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down([300, 400]);
    other.down([500, 400]);
    one.up([300, 400]);
    other.up([500, 400]);
    expect(state().isPointSet).toBe(false);
  });

  it("zoom the tile that one of them is on, if the other came down beside it", () => {
    const { pointer, gestures } = open(SCAN, { view: "slices" });
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down(GAP);
    other.down([500, 100]);
    other.move([600, 100]);
    expect(gestures().map(({ viewport }) => viewport)).toEqual([1, 1]);
  });

  it("are not disturbed by a third", () => {
    const { pointer, gestures } = open(PHOTO);
    pointer(FINGER).down([300, 400]);
    pointer(OTHER_FINGER).down([500, 400]);
    const third = pointer({ ...FINGER, pointerId: 3 });
    third.drag([100, 100], [200, 200]);
    expect(gestures()).toEqual([]);
  });

  it("turn a volume no more, but the one that stays does", () => {
    const { pointer, gestures } = open(SCAN, { view: "volume" });
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down([300, 400]);
    other.down([500, 400]);
    one.up([300, 400]);
    other.move([510, 400]);
    expect(gestures()).toEqual([{ viewport: VOLUME, gesture: { kind: "orbit", dx: 10, dy: 0 } }]);
  });
});

describe("while C is held a drag", () => {
  const windowOf = ({ channels, active }: LensState) => channels[active].window;

  it("sets the contrast of the active channel: right is wider, up is brighter", () => {
    const { pointer, hand, state, gestures } = open(CELLS, { active: 1 });
    hand.holdContrast(true);
    pointer().drag([300, 300], [400, 300]);
    const wider = windowOf(state());
    // Not −225.71 and 1175.71: the file has whole numbers only.
    expect(wider).toEqual({ low: -226, high: 1176 });

    pointer().drag([300, 300], [300, 200]);
    const brighter = windowOf(state());
    expect(brighter?.low).toBeLessThan(wider?.low ?? 0);
    expect(brighter?.high).toBeLessThan(wider?.high ?? 0);
    expect(gestures()).toEqual([]);
  });

  it("counts from the window at its start, so that the way back leads back to it", () => {
    const { pointer, hand, state } = open(CELLS);
    hand.holdContrast(true);
    pointer().drag([300, 300], [500, 150], [310, 450], [300, 300]);
    expect(windowOf(state())?.low).toBeCloseTo(100, 6);
    expect(windowOf(state())?.high).toBeCloseTo(2000, 6);
  });

  it("does so over a volume and while measuring, too", () => {
    const { pointer, hand, state, tiles } = open(CELLS, { view: "slices", isMeasuring: true });
    hand.holdContrast(true);
    const [x, y] = middleOf(tiles[3]);
    pointer().drag([x, y], [x + 50, y]);
    const first = windowOf(state());
    expect(first?.high).toBeGreaterThan(2000);
    pointer().drag([100, 100], [150, 100]);
    expect(windowOf(state())?.high).toBeGreaterThan(first?.high ?? 0);
    expect(state().line).toBeNull();
  });

  it("leaves the line of the histogram as it is until the hand lets go", () => {
    const { pointer, hand, session } = open(CELLS);
    session.windows.wantLine(true);
    const { line } = session.windows;
    const before = line.get();
    expect(before).not.toBeNull();
    hand.holdContrast(true);
    const mouse = pointer();
    mouse.down([300, 300]);
    mouse.move([400, 300]);
    expect(line.get()).toBe(before);
    mouse.up([400, 300]);
    expect(line.get()?.range).not.toEqual(before?.range);
  });

  it("sets that of all three colours of a picture with more than 8 bits", () => {
    const { pointer, hand, state, session } = open(DEEP_PHOTO);
    session.apply(setWindow(0, { low: 0, high: 1000 }));
    hand.holdContrast(true);
    pointer().drag([300, 300], [400, 300]);
    const [red, green, blue] = state().channels.map(({ window }) => window);
    expect(red?.high).toBeGreaterThan(1000);
    expect([green, blue]).toEqual([red, red]);
  });

  it.each([
    ["a photo", PHOTO],
    ["labels", ORGANS],
  ])("moves the picture of %s, which has no contrast", (_, like) => {
    const { pointer, hand, state, gestures } = open(like);
    const before = state();
    hand.holdContrast(true);
    pointer().drag([300, 300], [400, 300]);
    expect(state()).toBe(before);
    expect(gestures()).toHaveLength(1);
  });

  it("moves the picture again once it is let go", () => {
    const { pointer, hand, gestures } = open(CELLS);
    hand.holdContrast(true);
    hand.holdContrast(false);
    pointer().drag([300, 300], [400, 300]);
    expect(gestures()).toHaveLength(1);
  });
});

describe("while measuring", () => {
  it("a drag sets both ends at once and says the length", () => {
    const { pointer, state, said, gestures } = open(SCAN, { isMeasuring: true });
    pointer().drag([300, 300], [350, 300], [400, 300]);
    expect(state().line).toMatchObject({ isDone: true, across: 2, slice: 20 });
    expect(said).toEqual(["33.16 mm"]);
    expect(gestures()).toEqual([]);
  });

  it("a drag says so if nobody knows the length", () => {
    const { pointer, said } = open(GUESSED, { isMeasuring: true, across: 1 });
    pointer().drag([400, 380], [400, 420]);
    expect(said).toEqual(["Unknown length"]);
  });

  it("two clicks do the same, and between them the open end follows the pointer", () => {
    const { pointer, state, said } = open(SCAN, { isMeasuring: true });
    const mouse = pointer();
    mouse.click([300, 300]);
    mouse.move([350, 300]);
    const { line } = state();
    expect(line?.isDone).toBe(false);
    expect(line?.to[0]).toBeGreaterThan((line?.from[0] ?? 0) + 30);
    vi.advanceTimersByTime(1000);
    mouse.click([400, 300]);
    expect(said).toEqual(["First end", "33.16 mm"]);
  });

  it("a drag after a click sets the other end", () => {
    const { pointer, said } = open(SCAN, { isMeasuring: true });
    pointer().click([300, 300]);
    pointer().drag([360, 300], [400, 300]);
    expect(said).toEqual(["First end", "33.16 mm"]);
  });

  it("a double click sets one end and does nothing else", () => {
    const { pointer, state, gestures } = open(SCAN, { isMeasuring: true });
    pointer().click([300, 300]);
    pointer().click([300, 300]);
    expect(state().line?.isDone).toBe(false);
    expect(gestures()).toEqual([]);
  });

  it("a line ends in the data and in sight, wherever the hand goes", () => {
    const { pointer, state, session, tiles } = open(SCAN, { isMeasuring: true });
    // The tile is higher than the picture.
    pointer().drag([300, 300], [300, 2000]);
    expect(state().line?.to[1]).toBe(511.5);
    goCloser(session, 6);
    pointer().drag([300, 300], [2000, 2000]);
    const { width, height } = tiles[0];
    const { place } = session.spotIn(tiles[0], [width - 1, height - 1]) ?? {};
    expect(state().line?.to).toEqual(place);
  });

  it("two fingers zoom, and take back what the first one began", () => {
    const { pointer, state, gestures } = open(SCAN, { isMeasuring: true });
    const [one, other] = [pointer(FINGER), pointer(OTHER_FINGER)];
    one.down([300, 400]);
    one.move([330, 400]);
    expect(state().line).not.toBeNull();
    other.down([500, 400]);
    other.move([520, 400]);
    expect(state().line).toBeNull();
    expect(gestures()).toHaveLength(2);
  });

  it("Shift moves the picture, and a volume turns", () => {
    const { pointer, state, gestures, tiles } = open(SCAN, { view: "slices", isMeasuring: true });
    pointer({ shiftKey: true }).drag([100, 100], [150, 100]);
    const [x, y] = middleOf(tiles[3]);
    pointer().drag([x, y], [x + 50, y]);
    expect(gestures().map(({ gesture }) => gesture.kind)).toEqual(["pan", "orbit"]);
    expect(state().line).toBeNull();
  });

  it("a finger that rests on a slice does not ask for the menu", () => {
    const { pointer, hand, tiles, session } = open(SCAN, { view: "slices", isMeasuring: true });
    const isAsking = (kind: Partial<PointerLike>, at: Vec2) => {
      const one = pointer(kind);
      one.down(at);
      const isMeasuring = hand.isMeasuringByFinger;
      one.up(at);
      return !isMeasuring;
    };
    expect(isAsking(FINGER, [100, 100])).toBe(false);
    expect(hand.isMeasuringByFinger).toBe(false);
    expect(isAsking(FINGER, middleOf(tiles[3]))).toBe(true);
    expect(isAsking({}, [100, 100])).toBe(true);
    session.apply((state) => ({ ...state, isMeasuring: false }));
    expect(isAsking(FINGER, [100, 100])).toBe(true);
  });

  it("a line that is being drawn is taken back when a menu opens", () => {
    const { pointer, hand, state } = open(SCAN, { isMeasuring: true });
    pointer().drag([300, 300], [400, 300]);
    const { line } = state();
    const mouse = pointer();
    mouse.down([300, 500]);
    mouse.move([400, 500]);
    expect(state().line).not.toEqual(line);
    hand.letGo();
    expect(state().line).toBe(line);
  });
});

it("a menu that opens ends what the hand was doing", () => {
  const { pointer, hand, state, gestures } = open(SCAN);
  const finger = pointer(FINGER);
  finger.down([300, 300]);
  hand.letGo();
  finger.move([300, 200]);
  finger.up([300, 200]);
  expect(gestures()).toEqual([]);
  expect(state()).toMatchObject({ isPointSet: false, point: [256, 256, 20] });
});

it("what the hand does after a menu has opened begins afresh", () => {
  const { pointer, hand, gestures } = open(SCAN);
  const mouse = pointer();
  mouse.down([300, 300]);
  mouse.move([340, 300]);
  hand.letGo();
  gestures();
  mouse.drag([100, 100], [120, 100]);
  expect(gestures()).toEqual([{ viewport: 2, gesture: { kind: "pan", dx: 20, dy: 0 } }]);
});

describe("the wheel", () => {
  it("goes through the slices of the tile under it", () => {
    const { wheel, state } = open(SCAN, { view: "slices" });
    wheel(120, [100, 100]);
    wheel(-120, [500, 100]);
    wheel(-120, [500, 100]);
    expect(state().point).toEqual([256, 254, 21]);
  });

  it("zooms a flat picture, a volume, and with Ctrl or ⌘ any other, where the pointer is", () => {
    const flat = open(PHOTO);
    flat.wheel(-120, [300, 310]);
    const zoom = { kind: "zoom", factor: 1.25, x: 300, y: 310 };
    expect(flat.gestures()).toEqual([{ viewport: 2, gesture: zoom }]);

    const volume = open(SCAN, { view: "volume" });
    volume.wheel(-120, [300, 310]);
    expect(volume.gestures()).toEqual([{ viewport: VOLUME, gesture: zoom }]);

    const { wheel, gestures, state } = open(SCAN);
    wheel(-120, [300, 310], { ctrlKey: true });
    wheel(-120, [300, 310], { metaKey: true });
    expect(gestures()).toEqual([
      { viewport: 2, gesture: zoom },
      { viewport: 2, gesture: zoom },
    ]);
    expect(state().point[2]).toBe(20);
  });

  it("does nothing sideways, while a button is held, or between the tiles", () => {
    const { wheel, pointer, state, gestures } = open(SCAN, { view: "slices" });
    const before = state();
    wheel(2, [100, 100], { deltaX: 120 });
    wheel(2, [100, 100], { deltaX: 120, ctrlKey: true });
    wheel(120, [100, 100], { buttons: 2 });
    wheel(120, GAP);
    // Safari does not tell of the button.
    pointer().down([100, 100]);
    wheel(120, [100, 100]);
    expect(state()).toBe(before);
    expect(gestures()).toEqual([]);
  });
});

it("a pinch in Safari zooms, but not on a touch screen, where it is told twice", () => {
  const { hand, pointer, gestures } = open(SCAN);
  hand.squeeze(1.5, [300, 310]);
  expect(gestures()).toEqual([
    { viewport: 2, gesture: { kind: "zoom", factor: 1.5, x: 300, y: 310 } },
  ]);
  pointer(FINGER).down([300, 400]);
  hand.squeeze(1.5, [300, 310]);
  expect(gestures()).toEqual([]);
});

describe("the hand knows", () => {
  it("what it is on, and that it holds a picture", () => {
    const { pointer, hand, session, tiles } = open(SCAN, { view: "slices" });
    const mouse = pointer();
    const on = (at: Vec2) => {
      mouse.move(at);
      return hand.under.get();
    };
    const [x, y] = crosshairIn(session, tiles[0]);
    expect(on([100, 100])).toBe("slice");
    expect(on([x + 5, y])).toBe("middle");
    expect(on(GAP)).toBeNull();
    expect(on(middleOf(tiles[3]))).toBe("volume");
    mouse.down([100, 100]);
    expect(on([150, 100])).toBe("held");
    mouse.up([150, 100]);
    expect(hand.under.get()).toBe("slice");
  });

  it("that the reading follows a mouse, and not a finger, which hides what it is on", () => {
    const { pointer, session } = open(SCAN);
    const sample = () => session.readings.reading.get()?.sample;
    pointer(FINGER).drag([300, 300], [310, 300]);
    expect(sample()).toBeUndefined();
    pointer().move(MIDDLE);
    expect(sample()).toEqual([256, 256, 20]);
  });

  it("that a picture takes its reading along, although it moves a little after the mouse", () => {
    const { pointer, session } = open(SCAN);
    const sample = () => session.readings.reading.get()?.sample;
    const mouse = pointer();
    goCloser(session, 4);
    mouse.move(MIDDLE);
    const held = sample();
    mouse.down(MIDDLE);
    for (const right of [40, 80, 120]) {
      mouse.move([MIDDLE[0] + right, MIDDLE[1]]);
      expect(sample()).toEqual(held);
      goCloser(session, 4, right);
      expect(sample()).toEqual(held);
    }
  });

  const further: Vec2 = [MIDDLE[0] + 80, MIDDLE[1]];
  it.each([
    ["it is let go", (mouse: Mouse) => mouse.up(further)],
    [
      "the browser takes it away",
      (mouse: Mouse) => {
        mouse.lose();
        mouse.move(further);
      },
    ],
  ])("that the reading of a picture is under the mouse again when %s", (_, letGo) => {
    const { pointer, session } = open(SCAN);
    const sample = () => session.readings.reading.get()?.sample;
    const mouse = pointer();
    goCloser(session, 4);
    mouse.down(MIDDLE);
    mouse.move([MIDDLE[0] + 40, MIDDLE[1]]);
    goCloser(session, 4, 40);
    const held = sample();
    letGo(mouse);
    goCloser(session, 4, 40);
    expect(sample()).not.toEqual(held);
  });

  it("that what was moved out of its slice is not read in the one beside it", () => {
    const { pointer, session, state } = open(SCAN, { view: "slices" });
    const sample = () => session.readings.reading.get()?.sample;
    const mouse = pointer();
    goCloser(session, 4);
    mouse.down([300, 100]);
    mouse.move([340, 100]);
    goCloser(session, 4, 40);
    expect(sample()).not.toEqual(state().point);
    mouse.move([500, 100]);
    goCloser(session, 4, 200);
    expect(sample()).toEqual(state().point);
  });
});
