/**
 * Puts right how a file is first seen, where that shows nothing although there is something in it:
 * another slice, another channel, another style of the volume.
 *
 * Each of them only as long as nobody has chosen it. So nothing changes that somebody has touched,
 * and nothing in a file that has been open before.
 */
import type { ChannelReport } from "../engine/protocol";
import { brightness, type ChannelFindings } from "../model/contrast";
import { VOLUME } from "../model/layout";
import {
  awaitsWindow,
  MOST_CHANNELS,
  setSlice,
  setVolume,
  toggleChannel,
  type LensState,
  type VolumeLook,
} from "../model/state";
import { isAlike } from "../store";
import type { LensSession } from "./session";

/** From here on something is nearly as bright as it gets. */
const BRIGHT = 0.75;

/** Whether all of it is there, and it has a single value or none. */
const isBlank = ({ pending, failed, range }: ChannelReport): boolean =>
  pending === 0 && failed === 0 && range?.[0] === range?.[1];

/** Whether the look at a channel has found nothing, and nothing has come into sight since. */
const isEmpty = ({ auto, isFlat, seen }: ChannelFindings): boolean =>
  (auto === null || isFlat) && !(seen && seen.low < seen.high);

export class Beginning {
  // What the file has chosen itself. `null` once somebody has chosen something else.
  private sight: Pick<LensState, "shown" | "point" | "time" | "across"> | null;
  private volume: VolumeLook | null;
  /** Beside another file of the same size, somebody may have chosen the slice there. */
  private readonly isSliceOwn: boolean;
  /** The channels that were looked at only for this. */
  private readonly asked = new Set<number>();

  constructor(private readonly session: LensSession) {
    const { file, state } = session;
    this.sight = state.get();
    this.volume = state.get().volume;
    this.isSliceOwn = isAlike(state.get().point, file.opened.info.initialIndex);
  }

  /** Something was changed, or something new is known. */
  update(): void {
    const { hasContrast, isLabels } = this.session.file;
    if (!hasContrast && !isLabels) return;
    const { shown, point, time, across, volume } = this.session.state.get();
    const { sight } = this;
    const isSame =
      shown === sight?.shown &&
      point === sight.point &&
      time === sight.time &&
      across === sight.across;
    if (!isSame) this.sight = null;
    if (volume !== this.volume) this.volume = null;
    this.leaveNothing();
    // Labels are solid, whatever the style.
    if (hasContrast) this.lookInside();
  }

  /** The middle slice of a stack may be empty, and so may be all channels that a file shows, if a
   * stain has failed. */
  private leaveNothing(): void {
    if (!this.sight) return;
    const { view, across } = this.session.state.get();
    const isNothing = this.isNothingInSight();
    // It is over with the first slice in which there is something.
    if (isNothing === false && view === "2d") this.sight = null;
    if (!isNothing || !this.areKnown()) return;
    const findings = this.findings();
    if (findings.every(isEmpty)) {
      this.showNext();
      return;
    }
    this.sight = null;
    const middle = findings.map(({ places }) => places?.middle).find((one) => one);
    if (!this.isSliceOwn || view !== "2d" || !middle) return;
    this.session.apply(setSlice(across, middle[across]));
  }

  /** The empty ones stay in the picture. So the list says what was there first. */
  private showNext(): void {
    const { state, file } = this.session;
    const { shown, channels } = state.get();
    const next = channels.findIndex((_, channel) => !shown.includes(channel));
    if (next < 0 || shown.length >= MOST_CHANNELS) return;
    const changed = toggleChannel(next)(state.get(), file);
    // Nobody has chosen that. It may go on.
    this.sight = changed;
    this.session.apply(() => changed);
  }

  /** Where a volume is nearly as bright as it gets at its outer faces, it hides what is within. An
   * average does not. */
  private lookInside(): void {
    const { state, tiles } = this.session;
    const hasVolume = tiles.get().some(({ id }) => id === VOLUME);
    if (!this.volume || !hasVolume || !this.areKnown()) return;
    const { channels } = state.get();
    const findings = this.findings();
    const hides = this.channels().every((channel, n) => {
      const outside = findings[n].places?.outside ?? null;
      return outside !== null && brightness(channels[channel], outside) >= BRIGHT;
    });
    // First, because the change comes back to `update`.
    this.volume = null;
    if (hides) this.session.apply(setVolume({ mode: "mean" }));
  }

  /** The channels in the picture. All colours of one are looked at together. */
  private channels(): number[] {
    const { file, state } = this.session;
    return file.isRgb ? [0] : state.get().shown;
  }

  private findings(): ChannelFindings[] {
    const findings = this.session.windows.findings.get();
    return this.channels().map((channel) => findings[channel]);
  }

  /** Whether there is nothing to be seen in what is on screen. `null` until all of it is there. */
  private isNothingInSight(): boolean | null {
    const { state, report, tiles } = this.session;
    const seen = report.get();
    const { point, time, shown } = state.get();
    if (!seen || seen.viewports.length < tiles.get().length) return null;
    const { shown: at, viewports } = seen;
    // It may still be about what was there before, or about a part of the slice.
    const isIt = at.time === time && at.slices.every((slice, axis) => slice === point[axis]);
    if (!isIt || !viewports.every(({ fitted }) => fitted)) return null;
    const parts = viewports.flatMap(({ channels }) => channels);
    if (!shown.every((one) => parts.some(({ channel }) => channel === one))) return null;
    if (parts.every(isBlank)) return true;
    return parts.some(({ range }) => range !== null && range[0] < range[1]) ? false : null;
  }

  /** Whether somebody has looked at all channels in the picture. Nobody has where the file has a
   * window. Then that begins now. At labels one can only look before it is known what they are. */
  private areKnown(): boolean {
    const { file, state, windows } = this.session;
    const channels = this.channels();
    const unknown = channels.filter((channel) => !windows.findings.get()[channel].places);
    if (file.isLabels) return unknown.length === 0;
    if (channels.some((channel) => awaitsWindow(state.get(), channel))) return false;
    for (const channel of unknown.filter((one) => !this.asked.has(one))) {
      this.asked.add(channel);
      windows.look(channel).catch(() => {});
    }
    return unknown.length === 0;
  }
}
