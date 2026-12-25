/** Lets the viewer fill the screen. */
import { useCallback, useEffect, useRef, useState } from "react";
import {
  createChromeFadeController,
  prefersReducedMotionSafe,
} from "@/components/viewer/chromeVisibility";
import { PHONE_MAX, useMedia } from "@/hooks/use-breakpoint";

/** Older Safaris have names of their own. */
interface WebkitDocument {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => void;
}
interface WebkitElement {
  webkitRequestFullscreen?: () => void;
}

const CHANGES = ["fullscreenchange", "webkitfullscreenchange"];

const hasScreen = (): boolean => {
  const { fullscreenElement, webkitFullscreenElement } = document as Document & WebkitDocument;
  return Boolean(fullscreenElement ?? webkitFullscreenElement);
};

const leaveScreen = (): void => {
  if (!hasScreen()) return;
  const page = document as Document & WebkitDocument;
  if (page.exitFullscreen) void page.exitFullscreen().catch(() => {});
  else page.webkitExitFullscreen?.();
};

/** Asks the browser for the whole screen. It may refuse, and an iPhone gives it to nothing but
 * videos. Returns how to give it back, which also holds for a screen that is still on its way. */
const takeScreen = (): (() => void) => {
  const page = document.documentElement as HTMLElement & WebkitElement;
  let isWanted = true;
  const onScreen = () => {
    if (!isWanted) leaveScreen();
  };
  if (page.requestFullscreen) page.requestFullscreen().then(onScreen, () => {});
  else page.webkitRequestFullscreen?.();
  return () => {
    isWanted = false;
    leaveScreen();
  };
};

/** Whether messages appear in it, which are to be heard in full screen, too. */
const hasMessages = (part: Element): boolean =>
  part.matches("[aria-live]") || part.querySelector("[aria-live]") !== null;

/** What the viewer covers. Not what stands at the end of the page, such as a menu, which opens
 * over the viewer. */
const coveredBy = (viewer: HTMLElement): HTMLElement[] => {
  const covered: HTMLElement[] = [];
  let part = viewer;
  while (part.parentElement && part.parentElement !== document.body) {
    for (const beside of part.parentElement.children) {
      const isCovered = beside !== part && !hasMessages(beside);
      if (isCovered && beside instanceof HTMLElement && !beside.inert) covered.push(beside);
    }
    part = part.parentElement;
  }
  return covered;
};

export interface Fullscreen {
  isOn: boolean;
  toggle: () => void;
  /** Returns whether there was something to leave. */
  leave: () => boolean;
}

/** The viewer covers the page (`viewer-shell-css-fullscreen`), and the page takes the screen if
 * the browser lets it. It is the page and not the viewer, because tips, menus and messages open
 * at the end of the page: over a viewer that has the screen alone they would not be seen. */
export const useFullscreen = (viewer: HTMLElement | null): Fullscreen => {
  const [isOn, setOn] = useState(false);
  const giveBack = useRef(() => {});

  useEffect(() => {
    if (!isOn || !viewer) return;
    const { style } = document.documentElement;
    const before = style.overflow;
    style.overflow = "hidden";
    // The Tab key must not lead behind the viewer.
    const covered = coveredBy(viewer);
    for (const part of covered) part.inert = true;
    // The browser ends it by itself, for one when Esc is pressed.
    const onChange = () => {
      if (!hasScreen()) setOn(false);
    };
    for (const change of CHANGES) document.addEventListener(change, onChange);
    return () => {
      for (const change of CHANGES) document.removeEventListener(change, onChange);
      for (const part of covered) part.inert = false;
      style.overflow = before;
      giveBack.current();
    };
  }, [isOn, viewer]);

  const leave = useCallback(() => {
    setOn(false);
    return isOn;
  }, [isOn]);

  const toggle = useCallback(() => {
    if (leave()) return;
    // The browser wants to be asked within the click.
    giveBack.current = takeScreen();
    setOn(true);
  }, [leave]);

  return { isOn, toggle, leave };
};

/** Upright, or held sideways for a wide picture. */
const PHONE = `(max-width: ${PHONE_MAX - 1}px), (max-height: 479px)`;

/** Whether the screen is too small for anything beside the picture. */
export const useIsPhone = (): boolean => useMedia(PHONE);

/** In full screen the zoom control fades while a mouse rests (`styles.css`). Under a finger it
 * stays, because nothing there would bring it back. `parent` is an element around it. */
export const useFading = (
  viewer: HTMLElement | null,
  parent: HTMLElement | null,
  isOn: boolean,
) => {
  useEffect(() => {
    if (!viewer || !parent || !isOn) return;
    const fade = createChromeFadeController(parent, { reducedMotion: prefersReducedMotionSafe() });
    const onPointer = ({ pointerType }: PointerEvent) => {
      fade.reveal();
      if (pointerType !== "mouse") fade.dispose();
    };
    viewer.addEventListener("pointermove", onPointer);
    viewer.addEventListener("pointerdown", onPointer);
    if (window.matchMedia("(hover: hover)").matches) {
      fade.reveal();
      viewer.addEventListener("keydown", fade.reveal);
    }
    return () => {
      viewer.removeEventListener("pointermove", onPointer);
      viewer.removeEventListener("pointerdown", onPointer);
      viewer.removeEventListener("keydown", fade.reveal);
      fade.dispose();
      delete parent.dataset.chromeFaded;
    };
  }, [viewer, parent, isOn]);
};
