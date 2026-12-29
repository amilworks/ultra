import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { EngineEvents } from "../engine/client";
import { reportOn, SCAN, sessionFor } from "../testing";
import { Seat } from "./park";
import { StandInEngine } from "./standIns";

vi.mock("../engine/client", async (original) => ({
  ...(await original<object>()),
  LensEngine: (await import("./standIns")).StandInEngine,
}));

const MINUTE = 60_000;
const somebody = () => ({ onReport: vi.fn(), onStopped: vi.fn() }) satisfies EngineEvents;

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.runAllTimers();
  StandInEngine.all.length = 0;
  vi.useRealTimers();
});

describe("an engine that nobody has", () => {
  it("is kept for a minute, without its file and off the page", () => {
    const seat = Seat.take(somebody());
    document.body.append(seat.box);
    const [engine] = StandInEngine.all;
    const close = vi.spyOn(engine, "close");
    seat.leave();
    expect(close).toHaveBeenCalled();
    expect(seat.box.isConnected).toBe(false);
    vi.advanceTimersByTime(MINUTE - 1);
    expect(Seat.take(somebody())).toBe(seat);
    // The minute is over, but now somebody has it.
    vi.advanceTimersByTime(MINUTE);
    expect(engine.isOver).toBe(false);
    seat.leave();
  });

  it("ends after a minute", () => {
    const seat = Seat.take(somebody());
    seat.leave();
    vi.advanceTimersByTime(MINUTE);
    expect(StandInEngine.all[0].isOver).toBe(true);
    const next = Seat.take(somebody());
    expect(next).not.toBe(seat);
    next.leave();
  });

  it("is the only one: of two the one that was left last", () => {
    const [first, second] = [Seat.take(somebody()), Seat.take(somebody())];
    first.leave();
    vi.advanceTimersByTime(MINUTE / 2);
    second.leave();
    expect(StandInEngine.all.map(({ isOver }) => isOver)).toEqual([true, false]);
    vi.advanceTimersByTime(MINUTE - 1);
    expect(Seat.take(somebody())).toBe(second);
    second.leave();
  });

  it("is not kept if it has given up", () => {
    const seat = Seat.take(somebody());
    StandInEngine.all[0].giveUp("unstable");
    expect(seat.isOver).toBe(true);
    seat.leave();
    expect(vi.getTimerCount()).toBe(0);
    const next = Seat.take(somebody());
    expect(next).not.toBe(seat);
    next.leave();
  });

  it("is forgotten if it gives up while it waits", () => {
    const seat = Seat.take(somebody());
    seat.leave();
    StandInEngine.all[0].giveUp("download");
    expect(vi.getTimerCount()).toBe(0);
    const next = Seat.take(somebody());
    expect(next).not.toBe(seat);
    next.leave();
  });
});

it("speaks only to whoever has it now", () => {
  const [first, second] = [somebody(), somebody()];
  const report = reportOn(sessionFor(SCAN).session);
  const seat = Seat.take(first);
  const [{ events }] = StandInEngine.all;
  seat.leave();
  events.onReport(report);
  expect(first.onReport).not.toHaveBeenCalled();
  Seat.take(second);
  events.onReport(report);
  expect(first.onReport).not.toHaveBeenCalled();
  expect(second.onReport).toHaveBeenCalledWith(report);
  StandInEngine.all[0].giveUp("unstable");
  expect(second.onStopped).toHaveBeenCalledWith("unstable", "");
});
