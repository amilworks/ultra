/**
 * The engine between two uses.
 *
 * It takes seconds to start, and the next file often follows at once. So its box on the page
 * is made here and not by React. It moves from one stage to the next, and is kept for a while
 * when no stage has it.
 */
import { LensEngine, type EngineEvents } from "../engine/client";

const KEEP_MS = 60_000;
const NOBODY: EngineEvents = { onReport: () => {}, onStopped: () => {} };

let parked: { seat: Seat; timer: number } | null = null;

/** Hands out the engine that nobody has, if there is one. */
const unpark = (): Seat | undefined => {
  const seat = parked?.seat;
  window.clearTimeout(parked?.timer);
  parked = null;
  return seat;
};

/** An engine and its place on the page. */
export class Seat {
  /** The element with the canvas. It fills the stage. */
  readonly box = document.createElement("div");
  readonly engine: LensEngine;
  /** Whether the engine has given up. It does not come back. */
  isOver = false;
  /** Whether there was a GPU at any time. */
  hadGpu = false;
  private events: EngineEvents = NOBODY;

  private constructor() {
    this.box.className = "lens-box";
    this.engine = new LensEngine(this.box, {
      onReport: (report) => this.events.onReport(report),
      onReady: (gpu) => {
        this.hadGpu = true;
        this.events.onReady?.(gpu);
      },
      onProblem: (problem) => this.events.onProblem?.(problem),
      onFault: (message) => this.events.onFault?.(message),
      onStopped: (reason, message) => {
        this.isOver = true;
        if (parked?.seat === this) unpark();
        this.events.onStopped(reason, message);
      },
    });
  }

  /** The engine that was left last, or a new one. From now on it speaks to `events`. */
  static take(events: EngineEvents): Seat {
    const seat = unpark() ?? new Seat();
    seat.events = events;
    return seat;
  }

  /** Closes the file, and keeps the engine for whoever comes next. */
  leave(): void {
    this.events = NOBODY;
    this.engine.close();
    this.box.remove();
    if (this.isOver) return;
    // One is enough.
    unpark()?.engine.dispose();
    parked = { seat: this, timer: window.setTimeout(() => unpark()?.engine.dispose(), KEEP_MS) };
  }
}
