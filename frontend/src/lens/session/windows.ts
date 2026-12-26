/** Finds a window for every channel that has none, and counts the samples for the line on which
 * a window is set. */
import type {
  ChannelReport,
  Contrast,
  DisplayWindow,
  Histogram,
  Report,
} from "../engine/protocol";
import {
  BRAIN,
  hullOf,
  isSameWindow,
  isSurelyCt,
  lineAround,
  NOTHING_FOUND,
  wholeRange,
  widened,
  type ChannelFindings,
} from "../model/contrast";
import type { LensFile } from "../model/source";
import { awaitsWindow, findWindow, setWindow, type Edit, type LensState } from "../model/state";
import { createStore, isAlike, type Store } from "../store";
import { patiently } from "./patience";

/** The values that the line reaches over, and how many samples have them. */
export interface ContrastLine {
  channel: number;
  range: DisplayWindow;
  /** In equal parts of the range. `null` until they are counted, or if there are none. */
  counts: number[] | null;
}

export interface WindowSource {
  contrast(
    channel: number,
    question: { isGlance: boolean },
    signal: AbortSignal,
  ): Promise<Contrast | null>;
  measure(
    channel: number,
    question: { bins: number; range: DisplayWindow },
    signal: AbortSignal,
  ): Promise<Histogram | null>;
}

/** Leaves out the colours about which there is nothing to say, such as one that is nowhere. */
const combined = <Answer>(
  answers: (Answer | null)[],
  combine: (one: Answer, other: Answer) => Answer,
): Answer | null =>
  answers.reduce((all, answer) => (all && answer ? combine(all, answer) : (all ?? answer)));

const oneOfBoth = (one: Contrast, other: Contrast): Contrast => ({
  window: hullOf(one.window, other.window),
  range: hullOf(one.range, other.range),
  isFinal: one.isFinal && other.isFinal,
  middle: one.middle ?? other.middle,
  // White is what is bright in all colours.
  outside:
    one.outside === null || other.outside === null ? null : Math.min(one.outside, other.outside),
});

/** What is asked about one colour of a picture is answered for all of them together, because
 * they share a window. */
const forAllColors = (source: WindowSource, colors: number[]): WindowSource => ({
  contrast: async (_, question, signal) =>
    combined(
      await Promise.all(colors.map((color) => source.contrast(color, question, signal))),
      oneOfBoth,
    ),
  measure: async (_, question, signal) =>
    combined(
      await Promise.all(colors.map((color) => source.measure(color, question, signal))),
      (one, other) => ({
        ...one,
        counts: one.counts.map((count, bin) => count + other.counts[bin]),
      }),
    ),
});

/** So long a channel stays dark, once there is something of it to show, while its window is
 * being looked for. And so long the full look gives way to the slices in sight. */
const PATIENCE_MS = 1000;
/** If a glance is over so soon, the full look is, too. Then it is waited for, so that the
 * contrast does not change right after the picture has appeared. */
const QUICK_MS = 50;
const SOON_MS = 100;
const BINS = 128;

/** Whether the slices are loaded as far as they can be, and something of them is there. What
 * the file has no data for is there, too. */
const hasArrived = (parts: ChannelReport[]): boolean =>
  parts.every(({ pending }) => pending === 0) &&
  parts.some(({ range, failed }) => range !== null || failed === 0);

export class Windows {
  readonly findings: Store<ChannelFindings[]>;
  readonly line: Store<ContrastLine | null> = createStore<ContrastLine | null>(null);
  /** The channels whose window is being looked for because somebody has asked for it. */
  readonly searches: Store<number[]> = createStore<number[]>([]);
  /** What they had when that was. */
  private readonly before = new Map<number, DisplayWindow | null>();

  private readonly source: WindowSource;
  /** What a glance at a channel has shown. There is one for each, before its first picture. */
  private readonly glances = new Map<number, Promise<Contrast | null>>();
  /** The full looks that are on their way. */
  private readonly looks = new Map<number, Promise<DisplayWindow | null>>();
  /** The channels of which something can be seen, while their window is looked for. */
  private readonly waiting = new Set<number>();
  private readonly timers = new Set<number>();
  private isLineWanted = false;
  private isHeld = false;
  /** The window that the line was made for. */
  private lineWindow: DisplayWindow | null = null;
  /** Ends the counting for the line. */
  private counting = new AbortController();
  /** The channels that have arrived in the slices on screen. */
  private readonly arrived = new Set<number>();
  /** Whether the first picture is there. Before that, nothing is loaded for the line. */
  private hasPicture = false;
  private readonly end = new AbortController();

  constructor(
    private readonly file: LensFile,
    source: WindowSource,
    private readonly state: Store<LensState>,
    private readonly apply: (edit: Edit) => void,
    findings: ChannelFindings[] = file.opened.info.channels.map(() => NOTHING_FOUND),
  ) {
    const { isRgb } = file;
    this.source = isRgb ? forAllColors(source, state.get().shown) : source;
    this.findings = createStore(findings);
  }

  /** Learns from what is on screen. */
  onReport(report: Report): void {
    const { hasContrast, isRgb } = this.file;
    if (!hasContrast) return;
    const seen = report.viewports.flatMap(({ channels }) => channels);
    // The colours of a picture share a window. What is seen of any of them counts for the first.
    const parts = isRgb ? seen.map((part) => ({ ...part, channel: 0 })) : seen;
    for (const { channel, range } of parts) {
      if (range) this.note(channel, { low: range[0], high: range[1] });
    }
    for (const channel of this.state.get().shown) {
      const own = parts.filter((part) => part.channel === channel);
      if (hasArrived(own)) {
        this.arrived.add(channel);
        this.followSight(channel);
      } else {
        this.arrived.delete(channel);
      }
      if (own.length === 0 || !this.isAwaited(channel)) continue;
      if (this.isForBrain(channel)) {
        this.apply(findWindow(channel, BRAIN));
        continue;
      }
      this.glance(channel);
      if (own.some(({ range }) => range)) this.beginWaiting(channel);
      if (hasArrived(own)) void this.search(channel);
    }
    if (!this.hasPicture && hasArrived(parts)) {
      this.hasPicture = true;
      this.refreshLine();
    }
  }

  /** Sets the window that a look at the samples gives. */
  async setAuto(channel: number): Promise<void> {
    const known = this.findings.get()[channel]?.auto;
    if (known) {
      this.apply(setWindow(channel, known));
      return;
    }
    if (this.searches.get().includes(channel)) return;
    this.before.set(channel, this.windowOf(channel));
    this.searches.set([...this.searches.get(), channel]);
    const found = await this.look(channel).then(
      (auto) => auto ?? this.settleForSight(channel),
      () => null,
    );
    if (!this.searches.get().includes(channel)) return;
    this.giveUpAuto(channel);
    if (found) this.apply(setWindow(channel, found));
  }

  /** Who has chosen another window does not want the one any more that is being looked for. */
  giveUpAuto(channel: number): void {
    const searches = this.searches.get();
    if (searches.includes(channel)) this.searches.set(searches.filter((one) => one !== channel));
  }

  /** Learns what somebody has changed. */
  onEdit(): void {
    for (const channel of this.searches.get()) {
      const isSame = this.windowOf(channel) === this.before.get(channel);
      if (!isSame && !this.isAwaited(channel)) this.giveUpAuto(channel);
    }
    this.refreshLine();
  }

  /** Whether anybody looks at the line. */
  wantLine(isWanted: boolean): void {
    this.isLineWanted = isWanted;
    this.refreshLine();
  }

  /** The hand is on a handle: the line stays as it is until `letGo`. */
  hold(): void {
    this.isHeld = true;
  }

  letGo(): void {
    this.isHeld = false;
    this.refreshLine();
  }

  /** Fits the line to the window of the active channel. Nothing but another window changes it. */
  refreshLine(): void {
    if (this.end.signal.aborted || this.isHeld || !this.isLineWanted || !this.hasPicture) return;
    const { active } = this.state.get();
    const present = this.windowOf(active);
    if (!present || this.isAwaited(active)) {
      this.line.set(null);
      return;
    }
    const isSame = this.line.get()?.channel === active;
    if (isSame && isSameWindow(this.lineWindow, present)) return;
    this.lineWindow = present;
    const range = lineAround(present, this.findings.get()[active]?.seen ?? null);
    const line: ContrastLine = { channel: active, range, counts: null };
    this.line.set(line);
    void this.count(line);
  }

  /** Counts again for a line that has no bars, because they could not be counted. */
  retry(): void {
    const line = this.line.get();
    if (this.isLineWanted && line && !line.counts) void this.count(line);
  }

  close(): void {
    this.end.abort();
    this.counting.abort();
    for (const timer of this.timers) window.clearTimeout(timer);
  }

  private later(ms: number, act: () => void): void {
    const timer = window.setTimeout(() => {
      this.timers.delete(timer);
      act();
    }, ms);
    this.timers.add(timer);
  }

  private windowOf(channel: number): DisplayWindow | null {
    return this.state.get().channels[channel]?.window ?? null;
  }

  private isAwaited(channel: number): boolean {
    return awaitsWindow(this.state.get(), channel);
  }

  private note(
    channel: number,
    range: DisplayWindow | null,
    auto: DisplayWindow | null = null,
    isFlat = false,
  ): void {
    const present = this.findings.get()[channel];
    if (!present) return;
    // In a colour picture nothing but black is black, however bright its darkest place is.
    const black = range && this.file.isRgb ? { low: 0, high: 0 } : null;
    const next = {
      auto: auto ?? present.auto,
      seen: widened(present.seen, widened(black, range)),
      isFlat: auto ? isFlat : present.isFlat,
    };
    if (isAlike(next, present)) return;
    this.findings.set(this.findings.get().map((other, n) => (n === channel ? next : other)));
  }

  /** From the smallest to the largest value seen, if there is a difference. It is not `seen`
   * itself: that is the window of "Full", and `followSight` would take it for Auto. */
  private inSight(channel: number): DisplayWindow | null {
    const seen = this.findings.get()[channel]?.seen;
    return seen && seen.high > seen.low ? { ...seen } : null;
  }

  /** Whether a channel opens with the window for the brain, if this one was found. Who has asked
   * for Auto gets that. */
  private isForBrain(channel: number, found: DisplayWindow | null = null): boolean {
    if (this.searches.get().includes(channel)) return false;
    const seen = this.findings.get()[channel]?.seen;
    return seen != null && isSurelyCt(this.file, channel, [seen.low, seen.high], found);
  }

  /** Shows a channel with a window that was found, unless somebody has set another one. */
  private show(channel: number, found: DisplayWindow, isProvisional: boolean): void {
    const edit = this.isForBrain(channel, found)
      ? findWindow(channel, BRAIN)
      : findWindow(channel, found, isProvisional);
    this.apply(edit);
  }

  /** Looks at a few places, so that there is a picture soon. If there are more to look at, the
   * window that they give holds until `search` has found the right one. */
  private glance(channel: number): void {
    if (this.glances.has(channel)) return;
    const began = performance.now();
    const glance = this.source.contrast(channel, { isGlance: true }, this.end.signal);
    this.glances.set(
      channel,
      glance.catch(() => null),
    );
    const take = (contrast: Contrast | null) => {
      if (!contrast) {
        // There may be a difference somewhere else.
        void this.search(channel);
        return;
      }
      this.note(channel, contrast.range, contrast.isFinal ? contrast.window : null);
      const show = () => this.show(channel, contrast.window, !contrast.isFinal);
      const isQuick = performance.now() - began < QUICK_MS;
      if (isQuick && !contrast.isFinal) this.later(SOON_MS, show);
      else show();
    };
    // If it fails, the full look will find out why, once something else has arrived.
    glance.then(take, () => {});
  }

  /** After a while the channel is shown with the values it has in sight, for now. */
  private beginWaiting(channel: number): void {
    if (this.waiting.has(channel)) return;
    this.waiting.add(channel);
    this.later(PATIENCE_MS, () => {
      if (!this.windowOf(channel)) {
        const range = this.inSight(channel) ?? wholeRange(this.file, channel);
        this.apply(findWindow(channel, range, true));
      }
      void this.search(channel);
    });
  }

  /** Finds the window of a channel that has none. If the look says nothing, the slice on screen
   * does. Before that is there, nothing is decided, and its report begins another search. */
  private async search(channel: number): Promise<void> {
    if (!this.isAwaited(channel)) return;
    const isThere = () => this.arrived.has(channel);
    const found = await this.look(channel).then(
      (auto) => auto ?? (isThere() ? this.settleForSight(channel) : null),
      async () => {
        const glance = await this.glances.get(channel);
        return isThere() ? (glance?.window ?? this.inSight(channel)) : null;
      },
    );
    if (found) this.show(channel, found, false);
  }

  /** The window of a channel in which the look has found no difference: what was seen of it so far
   * decides. If there is no difference either, it is the whole range of the type. */
  private settleForSight(channel: number): DisplayWindow | null {
    this.note(channel, null, this.inSight(channel) ?? wholeRange(this.file, channel), true);
    return this.findings.get()[channel].auto;
  }

  /** The look sees a part of the samples, and may miss every cell of a large mask. What comes into
   * sight later has to be seen as well, however bright it is. So this window grows with it, until
   * somebody sets one, even if that has the same values. */
  private followSight(channel: number): void {
    const { auto, isFlat } = this.findings.get()[channel];
    const inSight = this.inSight(channel);
    if (!isFlat || !inSight || isSameWindow(inSight, auto)) return;
    const isOurs = this.windowOf(channel) === auto;
    this.note(channel, null, inSight, true);
    if (isOurs) this.apply(setWindow(channel, inSight));
  }

  /** Looks at samples from the whole file. `null` if they have no difference. */
  private look(channel: number): Promise<DisplayWindow | null> {
    const present = this.looks.get(channel);
    if (present) return present;
    const { signal } = this.end;
    const all = () =>
      patiently(() => this.source.contrast(channel, { isGlance: false }, signal), signal);
    // A glance may be all it takes.
    const glance = this.glances.get(channel)?.then((some) => (some?.isFinal ? some : all()));
    const look = (glance ?? all())
      .then((contrast) => {
        const auto = contrast?.window ?? null;
        this.note(channel, contrast?.range ?? null, auto);
        return auto;
      })
      .finally(() => this.looks.delete(channel));
    this.looks.set(channel, look);
    return look;
  }

  private async count(line: ContrastLine): Promise<void> {
    const before = this.counting;
    this.counting = new AbortController();
    const { signal } = this.counting;
    const { channel, range } = line;
    const answer = patiently(
      () => this.source.measure(channel, { bins: BINS, range }, signal),
      signal,
    );
    // Only now, so that what both of them need goes on loading.
    before.abort();
    // A line without bars says enough.
    const histogram = await answer.catch(() => null);
    if (histogram && this.line.get() === line) this.line.set({ ...line, counts: histogram.counts });
  }
}
