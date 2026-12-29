/** What every part of the screen may need, while a file is open. */
import { createContext, useContext } from "react";
import type { LensController } from "../session/controller";
import type { LensSession } from "../session/session";
import type { Say } from "./Spoken";

export interface Lens {
  /** The open file. */
  session: LensSession;
  /** What the file is called. */
  name: string;
  /** The path of the picture that is open, in a store that holds several. */
  picture: string;
  /** Whether other files are open together with this one. */
  hasOthers: boolean;
  /** Opens files. */
  controller: LensController;
  /** Where menus, lists and dialogs open, so that full screen shows them, too. */
  portal: HTMLElement | null;
  /** Says something to somebody who does not see the screen. */
  say: Say;
}

const LensContext = createContext<Lens | null>(null);

export const LensProvider = LensContext.Provider;

export const useLens = (): Lens => {
  const lens = useContext(LensContext);
  if (!lens) throw new Error("a part of the viewer is outside of it");
  return lens;
};
