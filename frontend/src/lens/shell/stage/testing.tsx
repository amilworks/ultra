/** For tests: the stage with an open file, and a pointer on it. */
import { act, cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";
import type { Report, SampleValue, Vec2, ViewportReport } from "../../engine/protocol";
import type { Edit, LensState } from "../../model/state";
import type { Status } from "../../session/controller";
import { renderInLens, reportOn, sessionFor, SURFACE, type FileLike } from "../../testing";
import { Stage, type StageProps } from "./Stage";

/** Time that stands still, and what jsdom lacks. */
export const standInForBrowser = (): void => {
  beforeEach(() => {
    vi.useFakeTimers();
    HTMLElement.prototype.setPointerCapture = vi.fn();
  });
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    Reflect.deleteProperty(HTMLElement.prototype, "setPointerCapture");
    delete document.documentElement.dataset.focusSource;
  });
};

export const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

interface Around extends Partial<StageProps> {
  /** Of the stage. */
  width?: number;
  height?: number;
  isPhone?: boolean;
  /** The path of the picture in its store. */
  picture?: string;
}

/** Shows a file, of which the engine has drawn everything. */
export const showStage = (
  like: FileLike,
  change: Partial<LensState> = {},
  {
    width = SURFACE.width,
    height = SURFACE.height,
    isPhone = false,
    picture = "",
    ...props
  }: Around = {},
) => {
  const nothing = () => {};
  vi.stubGlobal("matchMedia", () => ({
    matches: isPhone,
    addEventListener: nothing,
    removeEventListener: nothing,
  }));
  const { session, engine } = sessionFor(like, change);
  session.setSurface({ ...SURFACE, width, height });
  /** The engine draws what has been set. */
  const draw = (seen: Partial<ViewportReport> = {}, more: Partial<Report> = {}) => {
    const report = reportOn(session);
    const viewports = report.viewports.map((viewport) => ({ ...viewport, ...seen }));
    act(() => session.onReport({ ...report, viewports, ...more }));
  };
  draw();
  const status: Status = { kind: "open", key: "file", session, picture };
  const stage = (more: Partial<StageProps> = {}) => (
    <Stage host={null} status={status} session={session} showsPanel {...props} {...more} />
  );
  const result = renderInLens(stage(), session, { picture });
  const again = (more: Partial<StageProps>) => result.rerender(stage(more));
  const apply = (edit: Edit) => {
    act(() => session.apply(edit));
    draw();
  };
  /** How the pictures were moved since the last question. */
  const gestures = () => {
    vi.advanceTimersByTime(20);
    return engine.told.splice(0).flatMap((told) => ("gesture" in told ? [told] : []));
  };
  gestures();
  /** Answers every question about a sample, with one number for each channel. */
  const answer = async (...codes: string[]) => {
    const values = codes.map((code): SampleValue => ({ code, physical: Number(code) }));
    for (const { channels, answer } of engine.probes) answer([values[channels[0]]]);
    await wait(0);
  };
  return { ...result, session, engine, draw, again, apply, gestures, answer };
};

/** The first tile with such a name. */
export const tileOf = (name: string | RegExp = /./): HTMLElement =>
  screen.getAllByRole("application", { name })[0];

/** A pointer at a pixel of the stage: the left button of a mouse, unless `more` says otherwise. */
export const at = ([clientX, clientY]: Vec2, more: Partial<PointerEventInit> = {}) => ({
  clientX,
  clientY,
  pointerId: 1,
  pointerType: "mouse",
  button: 0,
  ...more,
});

export const click = (place: Vec2): void => {
  fireEvent.pointerDown(tileOf(), at(place));
  fireEvent.pointerUp(tileOf(), at(place));
};
