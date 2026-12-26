/** Where the keys go. */
import { isInLayerOverViewer, isTypingTarget } from "@/components/viewer/fullscreenState";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import type { LensSession } from "../session/session";

/** Gives the focus to what the stage shows: to the tile that had it last, or to what the file
 * says about itself while that covers the pictures. */
export const focusStage = (viewer: HTMLElement, session: LensSession): void => {
  const tile = session.activeTile();
  const place =
    viewer.querySelector<HTMLElement>(".lens-metadata") ??
    viewer.querySelector<HTMLElement>(`[data-tile="${tile?.id}"]`) ??
    // The stage has no size yet.
    viewer.querySelector<HTMLElement>(".lens-panes");
  place?.focus({ preventScroll: true });
};

/** Whether nothing has the focus, or something that only holds the stage. */
export const isFocusNowhere = (viewer: HTMLElement): boolean => {
  const { activeElement: place } = document;
  return !place || place.contains(viewer.querySelector(".lens-stage"));
};

/** Marks controls that can be used while the next picture opens. After a press the keys go on from
 * there. */
export const KEEPS_FOCUS = { "data-keeps-focus": true };

/** Whether nobody misses the focus where it is: nowhere, or where a click has left it. */
export const isFocusFree = (viewer: HTMLElement): boolean => {
  const { activeElement: place } = document;
  const isInUse =
    focusCameFromKeyboard() ||
    isTypingTarget(place) ||
    isInLayerOverViewer(place, viewer) ||
    Boolean(place?.closest("[data-keeps-focus]"));
  return isFocusNowhere(viewer) || !isInUse;
};

/** The button of a list that is open. A choice closes the list, and the focus goes back there. */
export const openList = (viewer: HTMLElement): HTMLElement | null =>
  viewer.querySelector('[role="combobox"][aria-expanded="true"]');

/** A control as it is drawn now: "Colors" stands in another place while a file shows labels. Of the
 * views and of the wells it is the one that is open. */
export const presentOf = (viewer: HTMLElement, control: HTMLElement | null): HTMLElement | null => {
  if (control?.role === "tab" || control?.role === "gridcell") {
    return viewer.querySelector(`[role="${control.role}"][aria-selected="true"]`);
  }
  const name = control?.getAttribute("aria-label");
  if (!name || control?.isConnected) return control;
  return viewer.querySelector(`[aria-label=${JSON.stringify(name)}]`);
};
