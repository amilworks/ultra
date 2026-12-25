/** What this browser remembers for the person in front of it, whatever file is open. */
import { createStore, type Store } from "./store";
import type { Convention } from "./model/view";

export interface Preferences {
  /** Which side of a patient is on the left of the screen. */
  convention: Convention;
  /** Whether files open in the previous viewer. */
  usesPrevious: boolean;
}

const KEY = "ultra.lens.preferences";
const FIRST: Preferences = { convention: "neurological", usesPrevious: false };
const CONVENTIONS: Convention[] = ["neurological", "radiological", "as-stored"];

/** Whatever is in the browser's memory, somebody else may have written it. */
const read = (): Preferences => {
  try {
    const { convention, usesPrevious } = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    return {
      convention: CONVENTIONS.includes(convention) ? convention : FIRST.convention,
      usesPrevious: usesPrevious === true,
    };
  } catch {
    return FIRST;
  }
};

export const preferences: Store<Preferences> = createStore(read());

export const setPreferences = (change: Partial<Preferences>): void => {
  preferences.set({ ...preferences.get(), ...change });
  try {
    // What somebody has chosen in another tab meanwhile stays.
    localStorage.setItem(KEY, JSON.stringify({ ...read(), ...change }));
  } catch {
    // Without a memory it holds until the page is closed.
  }
};
