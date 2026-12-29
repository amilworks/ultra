/** What a report means. */
import type { Report } from "./protocol";

/** Whether the canvas shows the exact picture of everything that will arrive. */
export const isAtRest = ({ viewports }: Report): boolean =>
  viewports.every(
    ({ state, exact }) => exact && (state === "complete" || state === "incomplete"),
  );
