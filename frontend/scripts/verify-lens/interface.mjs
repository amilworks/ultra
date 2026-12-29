/** The interface with the engine behind it: what somebody does with a file, and what has to be seen
 * and read then. The rules are in `frontend/src/lens/README.md`. */
import { WHOLE_APP } from "./interface/app.mjs";
import { COPIES } from "./interface/copies.mjs";
import { FILM } from "./interface/film.mjs";
import { KEYS } from "./interface/keys.mjs";
import { LEAVING } from "./interface/leaving.mjs";
import { LOOKS } from "./interface/looks.mjs";
import { MASKS } from "./interface/masks.mjs";
import { MENUS } from "./interface/menus.mjs";
import { MOVES } from "./interface/moves.mjs";
import { NUMBERS } from "./interface/numbers.mjs";
import { OPENING } from "./interface/opening.mjs";
import { PLAYING } from "./interface/playing.mjs";
import { ROOM } from "./interface/room.mjs";
import { SAVING } from "./interface/saving.mjs";
import { TOUCH } from "./interface/touch.mjs";
import { TROUBLE } from "./interface/trouble.mjs";
import { VOLUME } from "./interface/volume.mjs";
import { WATCHING } from "./interface/watching.mjs";
import { WELLS } from "./interface/wells.mjs";

export const INTERFACE = [
  ...OPENING,
  ...FILM,
  ...NUMBERS,
  ...LOOKS,
  ...MASKS,
  ...MOVES,
  ...PLAYING,
  ...WATCHING,
  ...VOLUME,
  ...COPIES,
  ...ROOM,
  ...WELLS,
  ...KEYS,
  ...MENUS,
  ...TOUCH,
  ...SAVING,
  ...TROUBLE,
  ...LEAVING,
].map((one) => ({ on: WHOLE_APP, ...one }));
