/** Says what has changed to somebody who does not see the screen. */
import { createStore, useWhole, type Store } from "../store";

/** Says something. Words that are `passing` may be followed by others at once, such as the slices
 * while a key is held: the first of them are said, and the last once they rest. */
export type Say = (text: string, isPassing?: boolean) => void;

export interface Speech {
  words: Store<{ text: string; turn: number }>;
  say: Say;
}

const REST_MS = 500;

export const createSpeech = (): Speech => {
  const words = createStore({ text: "", turn: 0 });
  const tell = (text: string) => words.set({ text, turn: words.get().turn + 1 });
  /** Runs while something passes. */
  let rest = 0;
  const say: Say = (text, isPassing = false) => {
    if (!text) return;
    const isTold = !isPassing || rest === 0;
    if (isTold) tell(text);
    if (!isPassing) return;
    window.clearTimeout(rest);
    rest = window.setTimeout(() => {
      rest = 0;
      if (!isTold) tell(text);
    }, REST_MS);
  };
  return { words, say };
};

export function Spoken({ words }: Pick<Speech, "words">) {
  const { text, turn } = useWhole(words);
  return (
    <p className="sr-only" aria-live="polite">
      {/* Each time a new element: words that have not changed would not be said again. */}
      <span key={turn}>{text}</span>
    </p>
  );
}
