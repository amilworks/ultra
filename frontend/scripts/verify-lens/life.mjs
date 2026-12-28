/** What happens to browsers, to files and to servers. Afterwards the right picture has to be there
 * again. */
import { ACCIDENTS } from "./life/accidents.mjs";
import { HANGING } from "./life/hanging.mjs";
import { REQUESTS } from "./life/requests.mjs";
import { REST } from "./life/rest.mjs";
import { VIDEOS } from "./life/videos.mjs";
import { WATCHING } from "./life/watching.mjs";

/**
 * `isLong`: it mostly waits, and is started first. `isOnce`: it is not about graphics, so one
 * browser is enough. `graphics`: it is about this kind only. `isForSafari`: it is about something
 * that only the engine of Safari does, and nothing else of this is done there. `isAlone`: it measures
 * time, and so comes last, when nothing else runs.
 */
export const LIFE = [...HANGING, ...ACCIDENTS, ...REQUESTS, ...REST, ...VIDEOS, ...WATCHING];
