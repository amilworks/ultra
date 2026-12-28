/** Goes through the time points or through slices by itself, and begins again after the last one.
 *
 * It leaves out nothing: the next step is only asked for once the one before has been on screen. If
 * the data comes slower than somebody wants to go, it goes slower. */
import type { Report } from "../engine/protocol";
import {
  coursesIn,
  goTo,
  pauseAfter,
  stepIn,
  stepOn,
  stepsAlong,
  type Course,
} from "../model/course";
import { viewportOf } from "../model/overlay";
import type { LensFile } from "../model/source";
import type { Edit, LensState } from "../model/state";
import { isEmpty, isEnd } from "../model/words";
import { createStore, type Store } from "../store";

/** A step whose time is over that soon does not wait for another refresh of the screen. */
const SOON_MS = 4;
/** If the picture has stood for so much too long, the step that comes then has its whole time.
 * Otherwise it would be gone at once, because its time is over. */
const STOOD_MS = 250;

export class Player {
  /** What it goes through. `null` while the picture stands. */
  readonly playing: Store<Course | null> = createStore<Course | null>(null);
  /** The step that was asked for last, */
  private asked = 0;
  /** and whether it has been on screen. */
  private isSeen = false;
  /** When the next one may come. */
  private due = 0;
  private frame = 0;

  /** `edit` tells the engine at once. */
  constructor(
    private readonly file: LensFile,
    private readonly state: Store<LensState>,
    private readonly report: Store<Report | null>,
    private readonly edit: (edit: Edit) => void,
  ) {}

  play(course: Course): void {
    this.stop();
    this.ask(stepIn(this.state.get(), course));
    this.due = performance.now();
    this.playing.set(course);
    // A page in the background has no refreshes, and nobody watches.
    this.frame = requestAnimationFrame(this.look);
  }

  /** Stops at the step that is on screen. */
  pause(): void {
    const course = this.playing.get();
    const shown = this.report.get()?.shown;
    this.stop();
    if (course !== null && shown) this.edit(goTo(course, stepOn(shown, course)));
  }

  /** Something was set. Whoever goes to another step wants to look at it, and what is out of sight
   * does not go on. */
  onEdit(): void {
    const course = this.playing.get();
    if (course === null) return;
    const state = this.state.get();
    const isInSight = !state.showsMetadata && coursesIn(this.file, state).includes(course);
    if (!isInSight || stepIn(state, course) !== this.asked) this.stop();
  }

  /** Somebody goes along this course by hand, or takes hold of its slider. The step may stay the
   * same: there is none further on, or the hand has not moved yet. */
  onHand(course: Course): void {
    if (this.playing.get() === course) this.stop();
  }

  /** The engine has said what is on screen. If it is time for the next step, it is asked for now. After
   * another refresh it would come one refresh later, and on most screens a video with 60 pictures a second
   * would take twice as long as it should. */
  onReport(): void {
    this.goOn(performance.now());
  }

  close(): void {
    this.stop();
  }

  private ask(step: number): void {
    this.asked = step;
    this.isSeen = false;
  }

  private stop(): void {
    cancelAnimationFrame(this.frame);
    this.playing.set(null);
  }

  private readonly look = (now: number): void => {
    if (this.playing.get() === null) return;
    this.frame = requestAnimationFrame(this.look);
    this.goOn(now);
  };

  /** Asks for the next step, if the one before has been seen for long enough. */
  private goOn(now: number): void {
    const course = this.playing.get();
    const report = this.report.get();
    if (course === null || !report) return;
    if (report.problem && isEnd(report.problem)) {
      this.pause();
      return;
    }
    const { file, state } = this;
    const pauseOf = (step: number) => pauseAfter(file, state.get(), course, step);
    if (!this.isSeen) {
      // Time changes every picture, a slice only the one across its axis. The volume beside that
      // may have nothing to show for long.
      const hasHoles =
        course === "time" ? isEmpty(report) : viewportOf(report, course)?.state === "loading";
      if (stepOn(report.shown, course) !== this.asked || hasHoles) return;
      this.isSeen = true;
      if (now - this.due > STOOD_MS) this.due = now + pauseOf(this.asked);
    }
    if (now < this.due - SOON_MS) return;
    // It keeps its pace, but does not catch up.
    this.ask((this.asked + 1) % stepsAlong(file, course));
    const pause = pauseOf(this.asked);
    this.due = now - this.due < pause ? this.due + pause : now + pause;
    this.edit(goTo(course, this.asked));
  }
}
