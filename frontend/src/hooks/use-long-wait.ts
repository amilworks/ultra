import { useEffect, useState } from "react";

/** Nobody needs to be told about a wait they did not notice. */
const LONG_MS = 2_000;
/** What waits with the same words this soon after another goes on with it. */
const NEXT_MS = 100;

/** The wait that was on screen last. */
let last = { words: "", since: 0, until: 0 };

/** Whether a wait is so long by now that its words are needed. Several parts of the app may say them one after
 *  the other, such as for a file and then for its viewer. That is one wait: the words come once, and stay. */
export function useLongWait(words: string): boolean {
  const [since] = useState(() => {
    const now = performance.now();
    const goesOn = words === last.words && now >= last.since && now < last.until + NEXT_MS;
    return goesOn ? last.since : now;
  });
  const [isLong, setLong] = useState(() => performance.now() - since >= LONG_MS);
  useEffect(() => {
    last = { words, since, until: Infinity };
    const timer = window.setTimeout(() => setLong(true), since + LONG_MS - performance.now());
    return () => {
      window.clearTimeout(timer);
      last = { words, since, until: performance.now() };
    };
  }, [words, since]);
  return isLong;
}
