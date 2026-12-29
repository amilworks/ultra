/** What a workspace remembers about its files. The workspace makes it without loading the
 * viewer, so nothing here may need the engine. */
import type { DisplayWindow, SourceInfo } from "../engine/protocol";
import type { Tone } from "../model/tone";
import type { Kept } from "./session";

/** Whether the numbers of a picture are measurements, names of things, or the parts of one
 * colour. */
export type Meaning = SourceInfo["semantics"];

/** What is remembered of a picture. */
export interface Remembered extends Kept {
  /** Names the version of its data. */
  version: string;
  /** Names its file, and the picture, whatever its numbers mean. All those of a plate have one
   * name. */
  key: string;
  picture: string;
}

/** One contrast for several files. */
export interface CommonContrast {
  /** The tone of each kind of channel. */
  tones: Map<string, Tone>;
  hasMarks: boolean;
}

/** What the next picture of a plate goes on with. */
export type PlateLook = Pick<Kept, "file" | "state"> & {
  /** For each channel the smallest window that holds those of all pictures so far. */
  wells: (DisplayWindow | null)[];
};

export interface Memory {
  /** What was set for a picture. The one that was left last is the last. */
  kept: Map<string, Remembered>;
  /** What the numbers of a picture are, where somebody has said so. */
  meanings: Map<string, Meaning>;
  /** The picture that was chosen in a store that holds several. */
  pictures: Map<string, string>;
  /** For each file that has its contrast in common with others: that one. */
  commons: Map<string, CommonContrast>;
  /** How the pictures of a plate are seen, for each set of channels in it. */
  plates: Map<string, PlateLook>;
}

export const createMemory = (): Memory => ({
  kept: new Map(),
  meanings: new Map(),
  pictures: new Map(),
  commons: new Map(),
  plates: new Map(),
});

let present = createMemory();

/** What was set for each file by whoever is signed in. It is kept while the page is open, also when
 * somebody goes elsewhere in between. */
export const presentMemory = (): Memory => present;

/** Somebody else may sign in now. A viewer that is still open keeps the old memory, so that what it
 * writes there when it closes is forgotten, too. */
export const forgetFiles = (): void => {
  present = createMemory();
};
