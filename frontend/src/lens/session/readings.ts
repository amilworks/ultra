/** Reads the values of one sample after the other, wherever the pointer goes. */
import type { LensEngine } from "../engine/client";
import type { Projection, SampleValue, Vec3 } from "../engine/protocol";
import { short } from "../model/numbers";
import type { Axis } from "../model/source";
import { createStore, isAlike, type Store } from "../store";
import { patiently } from "./patience";

/** Slices of the file that are shown as one. */
export interface Thick {
  first: number;
  count: number;
  projection: Projection;
}

/** What is on screen at one place. */
export interface Place {
  sample: Vec3;
  time: number;
  /** The axis across the slice that it is seen in. */
  across: Axis;
  channels: number[];
  /** Where the picture is made of several slices. */
  thick?: Thick;
}

export interface ChannelValue {
  channel: number;
  /** `null` if it cannot be read, and nothing as long as it is asked for. */
  value?: SampleValue | null;
  /** In a thick slice, where the largest or the smallest value is: the number of that slice,
   * counted from 0. */
  slice?: number;
}

export interface Reading extends Place {
  /** One for each channel. */
  values: ChannelValue[];
}

/** Reads one place, for as long as somebody waits for it. */
export type Reader = (signal: AbortSignal) => Promise<Reading>;

type Probe = Pick<LensEngine, "probe">;

/** So long the last reading stays while the next one is on its way. Without this, the values
 * would flicker with every movement. */
const LAG_MS = 80;
/** Of more slices nothing is read: each of them would be loaded wherever the pointer passes. */
const MOST_SLICES = 256;

const isAskedFor = ({ value }: ChannelValue): boolean => value === undefined;

/** Whether everything has been read, as far as it can be. */
export const isFull = ({ values }: Reading): boolean => !values.some(isAskedFor);

const isEmpty = ({ values }: Reading): boolean => values.every(isAskedFor);

const unread = (place: Place): Reading => ({
  ...place,
  values: place.channels.map((channel) => ({ channel })),
});

/** What a thick slice shows of the samples behind each other in one place. Those without a
 * value are left out. */
const projected = (
  samples: SampleValue[],
  { first, projection }: Thick,
): Omit<ChannelValue, "channel"> => {
  const values = samples.flatMap(({ physical }) => (physical === null ? [] : [physical]));
  if (values.length === 0) return { value: { code: null, physical: null } };
  if (projection === "mean") {
    const physical = values.reduce((sum, value) => sum + value, 0) / values.length;
    return { value: { code: short(physical), physical } };
  }
  const extreme = projection === "maximum" ? Math.max(...values) : Math.min(...values);
  const place = samples.findIndex(({ physical }) => physical === extreme);
  return { value: samples[place], slice: first + place };
};

const readOne = async (
  engine: Probe,
  { time, sample, across, thick }: Place,
  channel: number,
  signal: AbortSignal,
): Promise<ChannelValue> => {
  const probe = async (index: Vec3) =>
    (await engine.probe(time, index, across, [channel], signal))[0];
  if (!thick) return { channel, value: await probe(sample) };
  if (thick.count > MOST_SLICES) throw new Error(`a slice made of ${thick.count} slices`);
  const slices = await Promise.all(
    Array.from({ length: thick.count }, (_, slice) => {
      const index: Vec3 = [...sample];
      index[across] = thick.first + slice;
      return probe(index);
    }),
  );
  return { channel, ...projected(slices, thick) };
};

/** Each channel is a question of its own. One that is lost does not hold up the others, and only
 * that one is asked for again. `onNews` hears of each as soon as it has been read, and before that
 * whenever the server has trouble with it. */
const read = (
  engine: Probe,
  place: Place,
  signal: AbortSignal,
  onNews: (news: ChannelValue) => void = () => {},
): Promise<ChannelValue[]> =>
  Promise.all(
    place.channels.map(async (channel) => {
      const ask = () => readOne(engine, place, channel, signal);
      const isLost = () => ({ channel, value: null });
      const value = await patiently(ask, signal, () => onNews({ channel })).catch(isLost);
      onNews(value);
      return value;
    }),
  );

/** A place that is being read. */
interface Question {
  place: Place;
  /** What has been read there so far. */
  reading: Reading;
  end: AbortController;
  timer: number;
  /** Whether the next one may be asked: there is an answer, or it takes long. */
  makesWay: boolean;
}

export class Readings {
  readonly reading: Store<Reading | null> = createStore<Reading | null>(null);
  private wanted: Place | null = null;
  private question: Question | null = null;
  private readonly end = new AbortController();

  constructor(private readonly engine: Probe) {}

  /** Reads the values at a place, or shows none. `isNew` says that there may be something else
   * now in the place that was read last. */
  show(place: Place | null, isNew = false): void {
    if (isAlike(place, this.wanted) && !isNew) return;
    this.wanted = place;
    if (!place) {
      this.stopAsking();
      this.reading.set(null);
      return;
    }
    if (!this.couldFlicker()) this.reading.set(unread(place));
    if (!this.question || this.question.makesWay) this.ask(place);
  }

  /** Reads one place, whatever is shown meanwhile. Fails if nobody waits for it any more, and does
   * not take what was on its way for lost. */
  async take(place: Place, signal: AbortSignal): Promise<Reading> {
    const both = AbortSignal.any([signal, this.end.signal]);
    const values = await read(this.engine, place, both);
    both.throwIfAborted();
    return { ...place, values };
  }

  close(): void {
    this.end.abort();
    this.show(null);
  }

  /** Words without a value have nothing that could. */
  private couldFlicker(): boolean {
    const present = this.reading.get();
    return present !== null && !isEmpty(present);
  }

  /** One question at a time, always about the newest place. */
  private ask(place: Place): void {
    const question: Question = {
      place,
      reading: unread(place),
      end: new AbortController(),
      timer: window.setTimeout(() => this.onLate(question), LAG_MS),
      makesWay: false,
    };
    const silent = new Set(place.channels);
    void read(this.engine, place, question.end.signal, (news) => {
      silent.delete(news.channel);
      const line = (one: ChannelValue) => (one.channel === news.channel ? news : one);
      question.reading = { ...place, values: question.reading.values.map(line) };
      if (this.question === question) this.onNews(question, silent.size === 0);
    });
    // Only now is the one before given up: what both of them need goes on loading.
    this.stopAsking();
    this.question = question;
  }

  /** There is an answer once every channel has said something, be it that there is trouble. If that
   * is all they say, it takes long. */
  private onNews(question: Question, isAnswer: boolean): void {
    if (isEmpty(question.reading)) return;
    if (isAnswer || question.makesWay || !this.couldFlicker()) this.reading.set(question.reading);
    if (isAnswer) this.makeWay(question);
  }

  /** The words go on, with what has been read so far. */
  private onLate(question: Question): void {
    const isNews = !isEmpty(question.reading);
    this.reading.set(isNews ? question.reading : unread(this.wanted ?? question.place));
    this.makeWay(question);
  }

  private makeWay(question: Question): void {
    window.clearTimeout(question.timer);
    question.makesWay = true;
    if (this.wanted && this.wanted !== question.place) this.ask(this.wanted);
  }

  private stopAsking(): void {
    window.clearTimeout(this.question?.timer);
    this.question?.end.abort();
    this.question = null;
  }
}
