import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Report, ViewportState } from "../engine/protocol";
import { VOLUME } from "../model/layout";
import {
  chooseDirection,
  chooseView,
  setSlice,
  setSpeed,
  setTime,
  toggleChannel,
} from "../model/state";
import { CELLS, reportOn, SCAN, sessionFor, UNEVEN_FILM, type FileLike } from "../testing";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

/** An engine that has drawn each step a little after it was asked for, and a watch. */
const open = (like: FileLike, speed: number | null = 10) => {
  const { session, engine } = sessionFor(like, speed === null ? {} : { speed });
  const { player } = session;
  const seen: { step: number; at: number }[] = [];
  const states: ViewportState[] = [0, 1, 2, VOLUME].map(() => "complete");
  const draw = (change: Partial<Report> = {}) => {
    const report = reportOn(session, change);
    const viewports = report.viewports.map((viewport) => ({
      ...viewport,
      state: states[viewport.id],
    }));
    session.onReport({ ...report, viewports });
    const { time, slices } = report.shown;
    const step = player.playing.get() === "time" ? time : slices[2];
    if (seen[seen.length - 1]?.step !== step) seen.push({ step, at: performance.now() });
  };
  /** Lets time pass. The engine is so many ms behind, or draws nothing. */
  const wait = (ms: number, isDrawing = true) => {
    for (let passed = 0; passed < ms; passed += 4) {
      vi.advanceTimersByTime(4);
      if (isDrawing) draw();
    }
  };
  draw();
  seen.length = 0;
  return {
    session,
    engine,
    player,
    seen,
    draw,
    wait,
    steps: () => seen.map(({ step }) => step),
    /** What the engine says from now on about these pictures. */
    become: (state: ViewportState, ids = [0, 1, 2, VOLUME]) => {
      for (const id of ids) states[id] = state;
    },
  };
};

describe("what is played", () => {
  it("goes on by one step at a time, and begins again after the last one", () => {
    const { player, wait, steps } = open(CELLS);
    player.play("time");
    wait(1500);
    expect(steps().slice(0, 14)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1]);
  });

  it("goes as fast as somebody wants, also when that changes", () => {
    const { session, player, wait, seen } = open(SCAN);
    player.play(2);
    wait(1000);
    expect(seen.length).toBeGreaterThanOrEqual(10);
    expect(seen.length).toBeLessThanOrEqual(12);
    session.apply(setSpeed(20));
    seen.length = 0;
    wait(1000);
    expect(seen.length).toBeGreaterThanOrEqual(19);
    expect(player.playing.get()).toBe(2);
  });

  it("shows each picture of a video for as long as it was there", () => {
    const { player, wait, seen } = open(UNEVEN_FILM, null);
    player.play("time");
    wait(1100);
    const gaps = seen.slice(1).map(({ at }, place) => at - seen[place].at);
    // The first step comes at once. The time runs in steps of 4 ms here, and the screen is refreshed
    // every 16 ms.
    [40, 280, 40, 100, 40, 40, 280].forEach((ms, step) =>
      expect(Math.abs(gaps[step + 1] - ms), `after step ${step + 1}`).toBeLessThanOrEqual(20),
    );
  });

  it("has a new picture at every refresh of the screen, if somebody wants as many", () => {
    // Here the screen is refreshed every 16 ms.
    const { session, player, engine, draw } = open(CELLS, 1000 / 16);
    const toldTime = () => {
      const times = engine.told.flatMap((told) => ("view" in told ? [told.view.time] : []));
      return times[times.length - 1] ?? 0;
    };
    player.play("time");
    const seen: number[] = [];
    let time = 0;
    for (let ms = 4; ms <= 1600; ms += 4) {
      // What is told during a refresh is drawn in the next one.
      const told = toldTime();
      vi.advanceTimersByTime(4);
      if (ms % 16 === 0) time = told;
      if (ms % 16 !== 4) continue;
      // It takes a moment until the picture is reported.
      const { shown } = reportOn(session);
      draw({ shown: { ...shown, time } });
      if (time !== seen[seen.length - 1]) seen.push(time);
    }
    expect(seen).toEqual(seen.map((_, place) => place % 12));
    expect(seen.length).toBeGreaterThan(95);
  });

  it("waits for a step that has not been drawn, and then leaves none out and rushes none", () => {
    const { player, wait, seen, steps } = open(CELLS);
    player.play("time");
    wait(300);
    wait(1000, false);
    wait(400);
    expect(steps()).toEqual(steps().map((_, place) => place));
    const gaps = seen.slice(1).map(({ at }, place) => at - seen[place].at);
    expect(gaps.filter((ms) => ms > 900)).toHaveLength(1);
    // The first step comes at once. The others are up to one refresh of the screen off.
    expect(Math.min(...gaps.slice(1))).toBeGreaterThanOrEqual(80);
  });

  it("waits as long as a part of the picture has nothing to show, but not for its details", () => {
    const { player, wait, steps, become } = open(CELLS);
    player.play("time");
    // The second step is there, and the third one will not be.
    wait(60);
    become("loading");
    wait(1000);
    const before = steps().length;
    expect(before).toBeLessThanOrEqual(3);
    become("preview");
    wait(500);
    expect(steps().length).toBeGreaterThan(before + 3);
  });

  it("does not wait for the volume beside slices that play, which stays the same", () => {
    const { session, player, wait, seen, steps, become } = open(CELLS);
    session.apply(chooseView("slices"));
    become("loading", [VOLUME]);
    player.play(2);
    wait(1000);
    expect(steps().length).toBeGreaterThan(8);
    // A step in time changes all pictures.
    seen.length = 0;
    player.play("time");
    wait(1000);
    expect(steps()).toHaveLength(1);
  });

  it("goes on after a step of which something is lost", () => {
    const { player, wait, steps, become } = open(CELLS);
    become("incomplete");
    player.play("time");
    wait(500);
    expect(steps().length).toBeGreaterThan(4);
  });
});

describe("it stops", () => {
  it("at the step that is on screen", () => {
    const { session, player, wait } = open(CELLS);
    player.play("time");
    wait(200);
    wait(200, false);
    const { time } = session.report.get()!.shown;
    expect(session.state.get().time).toBe(time + 1);
    player.pause();
    expect(session.state.get().time).toBe(time);
    expect(player.playing.get()).toBeNull();
  });

  it("when somebody goes along the same line, and stays there", () => {
    const { session, player, wait } = open(CELLS);
    player.play("time");
    wait(300);
    session.apply(setTime(8));
    wait(1000);
    expect(player.playing.get()).toBeNull();
    expect(session.state.get().time).toBe(8);
  });

  it.each([
    ["Metadata covers the picture", chooseView("metadata")],
    ["the view has no slider for it", chooseView("volume")],
    ["the slices have another direction", chooseDirection(0)],
  ])("when %s", (_what, edit) => {
    const { session, player, wait } = open(CELLS);
    player.play(2);
    wait(200);
    session.apply(edit);
    expect(player.playing.get()).toBeNull();
  });

  it("not when anything else is set", () => {
    const { session, player, wait, engine } = open(CELLS);
    player.play("time");
    wait(200);
    session.apply(setSlice(2, 3));
    session.apply(toggleChannel(1));
    session.apply(chooseView("slices"));
    session.gesture(2, { kind: "zoom", factor: 2, x: 0, y: 0 });
    wait(300);
    expect(player.playing.get()).toBe("time");
    expect(engine.told.some((told) => "gesture" in told)).toBe(true);
  });

  it("when nothing more can be loaded", () => {
    const { session, player, wait, draw } = open(CELLS);
    player.play("time");
    wait(200);
    draw({ problem: "offline" });
    wait(20, false);
    expect(player.playing.get()).toBe("time");
    draw({ problem: "changed" });
    wait(20, false);
    expect(player.playing.get()).toBeNull();
    expect(session.state.get().time).toBe(session.report.get()!.shown.time);
  });

  it("before a picture is taken, and with the file", async () => {
    const { session, player } = open(CELLS);
    player.play("time");
    await session.capture();
    expect(player.playing.get()).toBeNull();
    player.play("time");
    session.close();
    expect(player.playing.get()).toBeNull();
  });
});
