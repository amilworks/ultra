/** Finds the threshold of a mask, and saves it with the file. */
import type { Otsu } from "../engine/protocol";
import { levelOf } from "../model/contrast";
import {
  codeOf,
  followSaved,
  setThreshold,
  takeSaved,
  thresholdOf,
  valueOf,
} from "../model/mask";
import {
  areSaved,
  entriesToRemove,
  entriesToSave,
  entryAt,
  messageWith,
  nameInPlate,
  provenanceOf,
  savedFor,
  withEntries,
  type MaskMessage,
  type MaskSource,
  type SavedMask,
} from "../model/savedMasks";
import type { LensFile } from "../model/source";
import { setLook, type ChannelLook, type Edit, type LensState } from "../model/state";
import { PATIENCE_MS } from "../model/words";
import { createStore, type Store } from "../store";
import { patiently } from "./patience";

/** Where the masks of a picture are saved. */
export interface MaskStore {
  source: MaskSource;
  /** Whether whoever is signed in may change the file. */
  maySave: boolean;
  /** Fails with a `status` of 409 if somebody else was faster. */
  save(message: MaskMessage): Promise<void>;
  /** What is saved by now. */
  load(signal?: AbortSignal): Promise<SavedMask[]>;
}

/** What is being done about saving, or what went wrong. */
export interface Saving {
  channel: number;
  /** "overtaken" if somebody else has saved something else meanwhile. */
  kind: "saving" | "overtaken" | "failed";
}

/** A channel whose threshold is being looked for because somebody has asked for it. */
export interface Search {
  channel: number;
  /** Whether it takes so long that something has to be said. */
  isLong: boolean;
  /** How the channel looked before. */
  before: ChannelLook;
}

export interface OtsuSource {
  otsu(time: number, channel: number, signal: AbortSignal): Promise<Otsu | null>;
}

const keyOf = (channel: number, time: number): string => `${channel}:${time}`;

/** Whether somebody has changed how a channel is seen. A window that was found meanwhile does not
 * count, since nobody has asked for it. */
const isOther = (before: ChannelLook, now: ChannelLook): boolean =>
  (before.window !== now.window && now.isChosen) ||
  before.isMask !== now.isMask ||
  before.threshold !== now.threshold;

export class Masks {
  readonly search: Store<Search | null> = createStore<Search | null>(null);
  readonly saving: Store<Saving | null> = createStore<Saving | null>(null);
  /** Otsu's thresholds that are known, by channel and time point. `null` where there is none. */
  readonly found: Store<Record<string, Otsu | null>> = createStore({});
  /** How the channel looked when saving it went wrong. */
  private failed: ChannelLook | null = null;
  private timer = 0;
  private readonly end = new AbortController();

  constructor(
    private readonly file: LensFile,
    private readonly source: OtsuSource,
    private readonly state: Store<LensState>,
    private readonly apply: (edit: Edit) => void,
    /** `null` if the server says nothing about masks. */
    readonly store: MaskStore | null,
  ) {}

  /** Otsu's threshold of a channel at a time point, as a value. `null` if there is none, and
   * `undefined` as long as nobody has asked. */
  otsuOf(channel: number, time: number): number | null | undefined {
    const saved = this.savedOtsu(channel, time);
    const known = this.found.get()[keyOf(channel, time)];
    const code = saved ? saved.value : known && known.code;
    return typeof code === "number" ? valueOf(this.file, channel, code) : code;
  }

  /** Shows a channel as a mask: with the threshold that it had, or else with the one that is saved,
   * or else with Otsu's. */
  async show(channel: number): Promise<void> {
    const { time, saved } = this.state.get();
    if (this.lookOf(channel).threshold !== null) this.apply(setLook(channel, { isMask: true }));
    else if (savedFor(saved, channel, time)) this.apply(followSaved(channel));
    else await this.takeOtsu(channel);
  }

  /** Sets Otsu's threshold for the present time point. */
  async takeOtsu(channel: number): Promise<void> {
    const { time } = this.state.get();
    const search = { channel, isLong: false, before: this.lookOf(channel) };
    this.search.set(search);
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => {
      const present = this.search.get();
      if (present) this.search.set({ ...present, isLong: true });
    }, PATIENCE_MS);
    const value = this.otsuOf(channel, time) ?? (await this.find(channel, time).catch(() => null));
    if (this.end.signal.aborted || this.search.get()?.before !== search.before) return;
    this.giveUp();
    // Without one, the middle of the window is where a hand can begin.
    const isNew = this.lookOf(channel).threshold === null;
    if (value !== null || isNew) this.apply(setThreshold(channel, value ?? this.middleOf(channel)));
  }

  /** Who has chosen something else does not want the threshold any more. */
  giveUp(): void {
    window.clearTimeout(this.timer);
    this.search.set(null);
  }

  /** Learns what somebody has changed. */
  onEdit(): void {
    const search = this.search.get();
    if (search && isOther(search.before, this.lookOf(search.channel))) this.giveUp();
    const saving = this.saving.get();
    if (!saving || !this.failed || !isOther(this.failed, this.lookOf(saving.channel))) return;
    this.failed = null;
    this.saving.set(null);
  }

  /** Saves the threshold of a channel with the file. Returns whether it was saved. */
  save(channel: number): Promise<boolean> {
    return this.send(channel, async ({ image, ...source }) => {
      const { state, file } = this;
      const { time, saved } = state.get();
      const threshold = thresholdOf(file, state.get(), channel);
      const key = keyOf(channel, time);
      const known = this.savedOtsu(channel, time);
      if (!known && !this.found.get()[key]) await this.find(channel, time);
      const otsu = this.found.get()[key];
      const provenance = known ?? (otsu && provenanceOf(otsu, { channel, t: time, ...source }));
      if (!provenance || threshold === null) throw new Error("There is no threshold to save");
      const code = codeOf(file, channel, threshold);
      return entriesToSave(saved, code, provenance, image, nameInPlate(file, channel));
    });
  }

  /** Takes what is saved for a channel away from the file. The mask stays, so that it can be saved
   * again. */
  remove(channel: number): Promise<boolean> {
    return this.send(channel, () => entriesToRemove(this.state.get().saved, channel));
  }

  close(): void {
    this.end.abort();
    window.clearTimeout(this.timer);
  }

  /** Otsu's threshold that is saved with this picture. In a plate it may be from another field. */
  private savedOtsu(
    channel: number,
    time: number,
  ): SavedMask["threshold_provenance"] | undefined {
    const found = entryAt(this.state.get().saved, channel, time)?.threshold_provenance;
    return found?.image === this.store?.source.field ? found : undefined;
  }

  private lookOf(channel: number): ChannelLook {
    return this.state.get().channels[channel];
  }

  private middleOf(channel: number): number {
    const { window } = this.lookOf(channel);
    return window ? levelOf(window) : 0;
  }

  private async find(channel: number, time: number): Promise<number | null> {
    const { signal } = this.end;
    const otsu = await patiently(() => this.source.otsu(time, channel, signal), signal);
    this.found.set({ ...this.found.get(), [keyOf(channel, time)]: otsu });
    return otsu && valueOf(this.file, channel, otsu.code);
  }

  private async send(
    channel: number,
    entriesFor: (source: MaskSource) => SavedMask[] | Promise<SavedMask[]>,
  ): Promise<boolean> {
    const { store } = this;
    if (!store?.maySave || this.saving.get()?.kind === "saving") return false;
    this.failed = null;
    this.saving.set({ channel, kind: "saving" });
    let entries: SavedMask[] = [];
    try {
      entries = await entriesFor(store.source);
      await store.save(messageWith(entries, store.source));
      if (this.end.signal.aborted) return true;
      this.apply(takeSaved(channel, withEntries(this.state.get().saved, entries)));
      this.saving.set(null);
      return true;
    } catch (error) {
      if (this.end.signal.aborted) return false;
      const saved = await store.load(this.end.signal).catch(() => null);
      if (this.end.signal.aborted) return false;
      if (saved) this.apply(takeSaved(channel, saved));
      // It may have been saved, and only the answer got lost.
      if (saved && areSaved(entries, saved)) {
        this.saving.set(null);
        return true;
      }
      const wasOvertaken = (error as { status?: number }).status === 409;
      this.failed = this.lookOf(channel);
      this.saving.set({ channel, kind: wasOvertaken ? "overtaken" : "failed" });
      return false;
    }
  }
}
