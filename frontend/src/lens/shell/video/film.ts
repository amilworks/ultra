/** Makes a video of the stage. It goes from step to step, waits for each until the picture is at
 * rest, and takes it as a picture is saved. */
import type { CapturedPixels } from "../../engine/protocol";
import { goTo, stepIn } from "../../model/course";
import { VOLUME } from "../../model/layout";
import { awaitsWindow, type LensState } from "../../model/state";
import { TURN, turned } from "../../model/turn";
import type { Plan } from "../../model/video";
import { isEnd } from "../../model/words";
import type { LensSession } from "../../session/session";
import { isAlike } from "../../store";
import { drawStage } from "../picture";
import { Encoder, LARGEST } from "./encoder";

/** So long the engine is left alone with one picture. After that it is asked again. */
const PATIENCE_MS = 10_000;

/** How to get to a step, and back to where everything was. */
const pathOf = (session: LensSession, { course }: Plan) => {
  const { cameras, state } = session.keep();
  const place = (isTurned: (one: (typeof cameras)[number]) => (typeof cameras)[number]) => {
    for (const one of cameras) {
      const { camera, fitted } = isTurned(one);
      session.gesture(0, { kind: "place", camera, fitted });
    }
  };
  const goBack = () => {
    if (course !== "turn") session.apply(goTo(course, stepIn(state, course)));
    // The slices may have been moved to keep the point in sight.
    place((one) => one);
  };
  const go = (step: number) => {
    if (course !== "turn") {
      session.apply(goTo(course, step));
      return;
    }
    place((one) =>
      one.camera.kind === "volume"
        ? { ...one, camera: turned(one.camera, step / TURN.pictures) }
        : one,
    );
  };
  return { go, goBack };
};

/** Fails with an `AbortError` as soon as nobody waits any more. */
const unlessAborted = <T>(work: Promise<T>, signal: AbortSignal): Promise<T> =>
  new Promise((resolve, reject) => {
    const stop = () => reject(signal.reason);
    if (signal.aborted) stop();
    signal.addEventListener("abort", stop, { once: true });
    void work.then(resolve, reject).finally(() => signal.removeEventListener("abort", stop));
  });

const nextReport = (session: LensSession): Promise<void> =>
  new Promise((resolve) => {
    const stop = session.report.subscribe(() => {
      stop();
      resolve();
    });
  });

/** The picture at rest, however long that takes. The engine may start again meanwhile. */
const take = async (session: LensSession, signal: AbortSignal): Promise<CapturedPixels> => {
  for (;;) {
    signal.throwIfAborted();
    if (session.problem && isEnd(session.problem)) throw new Error("nothing more can be loaded");
    try {
      const picture = await unlessAborted(session.capture({ withinMs: PATIENCE_MS }), signal);
      if (!picture.isUnfinished) return picture;
    } catch (error) {
      if (signal.aborted || session.isClosed) throw error;
      if (!(error instanceof DOMException && error.name === "AbortError")) throw error;
      await unlessAborted(nextReport(session), signal);
    }
  }
};

const makeSmaller = (
  whole: HTMLCanvasElement,
  width: number,
  height: number,
  scale: number,
): CanvasRenderingContext2D => {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  if (!pen) throw new Error("there is no canvas for the picture");
  pen.imageSmoothingQuality = "high";
  pen.drawImage(whole, 0, 0, whole.width * scale, whole.height * scale);
  return pen;
};

/** The picture with what lies on it, as it goes into a video: with an even number of pixels, and
 * not larger than encoders take. */
const imageOf = (stage: Element, picture: CapturedPixels): ImageData => {
  const { width, height } = picture;
  const [short, long] = [Math.min(width, height), Math.max(width, height)];
  const scale = Math.min(1, LARGEST.long / long, LARGEST.short / short);
  const even = (length: number) => 2 * Math.floor(Math.round(length * scale) / 2);
  const [wide, high] = [even(width), even(height)];
  // Each picture has a canvas of its own. When the GPU process of Chromium ends, the canvases that
  // are there are emptied some time later, and what is drawn on them then is lost.
  const canvas = document.createElement("canvas");
  const whole = drawStage(canvas, stage, picture);
  const pen = scale < 1 ? makeSmaller(canvas, wide, high, scale) : whole;
  const image = pen.getImageData(0, 0, wide, high);
  // Not every browser takes the memory back before there is too much of it.
  canvas.width = pen.canvas.width = 0;
  // The stage is opaque. A video that is black in secret would be worse than none.
  if (image.data[3] === 0) throw new Error("the canvas is empty");
  return image;
};

/** What all pictures of a video have in common: everything but the step. */
const lookOf = ({ file, state }: LensSession, { course }: Plan): LensState =>
  course === "turn" ? state.get() : goTo(course, 0)(state.get(), file);

/** Whether the contrast of anything in the picture is still being looked for. */
const isSearching = ({ state }: LensSession): boolean =>
  state.get().shown.some((channel) => awaitsWindow(state.get(), channel));

interface Film {
  session: LensSession;
  stage: Element;
  plan: Plan;
  /** Goes to a step. */
  go: (step: number) => void;
  signal: AbortSignal;
  /** Is told how many pictures there are. */
  onPicture: (count: number) => void;
}

/** `null` if the pictures do not all have one size and one look. */
const record = async (film: Film): Promise<Blob | null> => {
  const { session, stage, plan, go, signal, onPicture } = film;
  const { first, last, rate } = plan;
  const [look, isEarly] = [lookOf(session, plan), isSearching(session)];
  let isOne = true;
  let encoder: Encoder | null = null;
  let size = "";
  try {
    go(first);
    for (let step = first; step <= last; step += 1) {
      const picture = await take(session, signal);
      const { width, height } = picture;
      if (encoder && size !== `${width} ${height}`) return null;
      size = `${width} ${height}`;
      isOne &&= isAlike(look, lookOf(session, plan));
      if (!isOne && isEarly) return null;
      // Else the contrast grows with what comes into sight. It has to see everything first.
      const image = imageOf(stage, picture);
      // The engine can begin with the next while this one is packed.
      if (step < last) go(step + 1);
      encoder ??= await Encoder.open({ width: image.width, height: image.height, rate });
      // An encoder may stand still. Who cancels does not wait for it.
      await unlessAborted(encoder.add(image), signal);
      onPicture(step - first + 1);
    }
    return isOne && encoder ? await unlessAborted(encoder.finish(), signal) : null;
  } finally {
    encoder?.close();
  }
};

export const film = async (
  session: LensSession,
  stage: Element,
  plan: Plan,
  signal: AbortSignal,
  onPicture: (count: number) => void,
): Promise<Blob> => {
  const { go, goBack } = pathOf(session, plan);
  session.isFilmed.set(true);
  const { course } = plan;
  const hasVolume = session.tiles.get().some(({ id }) => id === VOLUME);
  // While time plays, a volume may be coarser than at rest. Here every picture is at rest.
  session.goThrough(course === "turn" || (course === "time" && hasVolume) ? null : course);
  try {
    for (;;) {
      const video = await record({ session, stage, plan, go, signal, onPicture });
      if (video) return video;
    }
  } finally {
    session.isFilmed.set(false);
    if (!session.isClosed) {
      session.goThrough(null);
      goBack();
    }
  }
};
