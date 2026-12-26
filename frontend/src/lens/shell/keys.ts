/** Keys. One listener serves the whole viewer: they act wherever in it the focus is. */
import { useEffect, useEffectEvent, useRef, type KeyboardEvent } from "react";
import { isInLayerOverViewer, isTypingTarget } from "@/components/viewer/fullscreenState";
import { commandOf } from "../model/input";
import { VOLUME } from "../model/layout";
import type { Step } from "../model/pictures";
import { run } from "../session/commands";
import type { LensSession } from "../session/session";
import { focusStage } from "./focus";
import type { Fullscreen } from "./fullscreen";
import type { Say } from "./Spoken";

interface KeysFor {
  viewer: HTMLElement | null;
  /** The open file, if there is one. */
  session: LensSession | null;
  /** Whether a file is on its way, or another picture of the same one. */
  isWaiting: boolean;
  fullscreen: Fullscreen;
  /** Shows the list of keys. */
  onHelp: () => void;
  /** Opens another picture of the store, also while one is on its way. */
  onStep: (step: Step, isHeld: boolean) => string | null;
  say: Say;
}

/** Typing in a field and choosing from a list, a menu or a dialog need every key themselves. */
const keepsKeys = (target: Element, viewer: Element | null): boolean =>
  isTypingTarget(target) ||
  isInLayerOverViewer(target, viewer) ||
  target.matches('[role="combobox"]');

/** Returns what the viewer does when a key is pressed. */
export const useKeys = (keysFor: KeysFor) => {
  const { viewer, session, isWaiting, fullscreen, onHelp, onStep, say } = keysFor;
  /** The file whose pictures can be seen. While what it says about itself covers them, the keys
   * for them rest. */
  const inSight = () => (session?.state.get().showsMetadata ? null : session);
  /** The key that was pressed last, if that has done something here. */
  const used = useRef<string | null>(null);

  // Esc ends one thing at a time. It is heard here before a sheet around the viewer hears it,
  // which would close.
  const onEscape = useEffectEvent((event: globalThis.KeyboardEvent) => {
    const { target } = event;
    if (event.key !== "Escape" || !viewer || !(target instanceof Element)) return;
    // After a click beside the viewer the focus is on what holds it: the page, or a sheet.
    if (!viewer.contains(target) && !target.contains(viewer)) return;
    if (isInLayerOverViewer(target, viewer)) return;
    if (isTypingTarget(target)) {
      // The field still hears it. The sheet does nothing.
      event.preventDefault();
      return;
    }
    const seen = inSight();
    const said = seen && run(seen, { kind: "back" });
    if (said === null && !fullscreen.leave()) return;
    if (said) say(said);
    event.preventDefault();
    event.stopPropagation();
  });
  useEffect(() => {
    const listener = (event: globalThis.KeyboardEvent) => onEscape(event);
    window.addEventListener("keydown", listener, true);
    return () => window.removeEventListener("keydown", listener, true);
  }, []);

  const onKeyDown = (event: KeyboardEvent<HTMLElement> | globalThis.KeyboardEvent) => {
    const { target } = event;
    if (!event.repeat) used.current = null;
    if (!(target instanceof Element)) return;
    // A field that has nothing to take back passes Esc on, and it leads out of the field.
    const isField = isTypingTarget(target) && !isInLayerOverViewer(target, viewer);
    if (isField && event.key === "Escape" && viewer && session) focusStage(viewer, session);
    // A key that a control uses is its own.
    if (event.defaultPrevented || keepsKeys(target, viewer)) return;
    const seen = inSight();
    const command = commandOf(event, {
      isVolume: seen?.activeTile()?.id === VOLUME,
      hasTime: seen !== null && seen.file.opened.info.times > 1,
    });
    if (!command) {
      // Space plays once. The page would scroll for as long as it is held.
      if (event.repeat && event.key === used.current) event.preventDefault();
      return;
    }
    // Enter and Space press the button that has the focus.
    if (command.kind === "act" && !target.closest("[data-tile]")) return;
    if (command.kind === "play" && target.closest("button")) return;
    if (command.kind === "full-screen") {
      fullscreen.toggle();
      say(fullscreen.isOn ? "Full screen is off" : "Full screen");
    } else if (command.kind === "keys") onHelp();
    else if (command.kind === "picture") {
      const said = onStep(command, event.repeat);
      if (said === null) return;
      event.preventDefault();
      say(said, true);
    } else {
      const said = seen && run(seen, command);
      if (said === null) return;
      // A key can be held to go through the slices. Every channel counts, and every pause.
      say(said, command.kind !== "channel" && command.kind !== "play");
    }
    event.preventDefault();
    used.current = event.key;
  };

  // While a picture is on its way, the browser takes the focus from what is hidden or switched off.
  // Keys arrive at what holds the viewer then, until the viewer gives the focus back.
  const onKeyAround = useEffectEvent((event: globalThis.KeyboardEvent) => {
    const { target } = event;
    if (!isWaiting || !(target instanceof Element) || target === viewer) return;
    if (target.contains(viewer)) onKeyDown(event);
  });
  useEffect(() => {
    const listener = (event: globalThis.KeyboardEvent) => onKeyAround(event);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  return onKeyDown;
};
