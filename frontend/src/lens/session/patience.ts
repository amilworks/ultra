/** Asks for what is wanted beside the picture: the full look at a channel, its histogram, the
 * values under the pointer. One lost request must not decide what a person sees from then on. */
import { LensDataError } from "../engine/client";
import { pause } from "../engine/http";

/** So often a question is asked while something is wrong with the server. */
const TRIES = 6;
const FIRST_MS = 250;
const LONGEST_MS = 5000;

/** Asks until there is an answer. As the engine does it for the picture: a few times if the server
 * has trouble, and for as long as it takes if nobody can be reached. `onTrouble` hears of every
 * try that is followed by another. */
export const patiently = async <Answer>(
  ask: () => Promise<Answer>,
  signal: AbortSignal,
  onTrouble?: () => void,
): Promise<Answer> => {
  for (let failures = 1; ; failures += 1) {
    try {
      return await ask();
    } catch (error) {
      const failure = error instanceof LensDataError ? error.failure : null;
      if (failure !== "offline" && (failure !== "server" || failures >= TRIES)) throw error;
    }
    onTrouble?.();
    await pause(Math.min(FIRST_MS * 2 ** (failures - 1), LONGEST_MS), signal);
  }
};
