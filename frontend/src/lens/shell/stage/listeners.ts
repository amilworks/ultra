/** Events of the browser, for which React is not enough here. */
import { useEffect } from "react";
import { isTypingTarget } from "@/components/viewer/fullscreenState";
import type { Vec2 } from "../../engine/protocol";
import { isContrastKey, isPinch } from "../../model/input";
import { pixelAt } from "../../model/layout";
import { centerOfPixel } from "../../model/overlay";
import type { Hand } from "./hand";

interface Pointed {
  /** What listens to it. */
  currentTarget: Element;
  clientX: number;
  clientY: number;
}

/** The pixel under a pointer, counted from the corner of what listens to it. */
export const pixelOf = ({ currentTarget, clientX, clientY }: Pointed): Vec2 => {
  const { left, top } = currentTarget.getBoundingClientRect();
  const ratio = window.devicePixelRatio;
  const [x, y] = [left, top].map((edge) => pixelAt(edge, ratio) / ratio);
  return centerOfPixel([clientX - x, clientY - y], ratio);
};

/** In Safari a pinch on the trackpad is an event of its own. */
interface SqueezeEvent extends Pointed {
  /** Compared with the start of the pinch. */
  scale: number;
}

const SCROLLS = ["wheel", "gesturestart", "gesturechange", "gestureend"];

/** Whether something around an element has more in it than can be seen. */
const isScrolled = (element: Element): boolean => {
  const { parentElement: around } = element;
  if (!around) return false;
  const isLonger = around.scrollHeight > around.clientHeight + 1;
  return (isLonger && getComputedStyle(around).overflowY === "auto") || isScrolled(around);
};

/** Over the stage a wheel does not scroll the page, and a pinch never zooms it. React listens to
 * the wheel in a way that cannot prevent it. Only where everything stands in one column, as on a
 * page that is enlarged to 300 %, the wheel is for that: nobody would get past the picture. */
export const useNoScrolling = (element: HTMLElement | null): void => {
  useEffect(() => {
    if (!element) return;
    const prevent = (event: Event) => {
      const isPlain = event instanceof WheelEvent && !isPinch(event);
      if (isPlain && isScrolled(element)) event.stopPropagation();
      else event.preventDefault();
    };
    for (const kind of SCROLLS) element.addEventListener(kind, prevent, { passive: false });
    return () => {
      for (const kind of SCROLLS) element.removeEventListener(kind, prevent);
    };
  }, [element]);
};

/** Other browsers send a pinch on the trackpad as a wheel with Ctrl. */
export const useSqueeze = (element: HTMLElement | null, hand: Hand): void => {
  useEffect(() => {
    if (!element) return;
    let before = 1;
    const onStart = () => {
      before = 1;
    };
    const onChange = (event: Event) => {
      const squeeze = event as Event & SqueezeEvent;
      hand.squeeze(squeeze.scale / before, pixelOf(squeeze));
      before = squeeze.scale;
    };
    element.addEventListener("gesturestart", onStart);
    element.addEventListener("gesturechange", onChange);
    return () => {
      element.removeEventListener("gesturestart", onStart);
      element.removeEventListener("gesturechange", onChange);
    };
  }, [element, hand]);
};

/** While C is held, a drag sets the contrast, wherever the focus is. */
export const useContrastKey = (hand: Hand): void => {
  useEffect(() => {
    /** Where the key that is held is on the keyboard. */
    let held: string | null = null;
    const onDown = (event: KeyboardEvent) => {
      if (!isContrastKey(event) || isTypingTarget(event.target)) return;
      held = event.code;
      hand.holdContrast(true);
    };
    const letGo = () => {
      held = null;
      hand.holdContrast(false);
    };
    // A Mac does not tell that a key goes up as long as ⌘ is held.
    const onUp = ({ code, key }: KeyboardEvent) => {
      if (code === held || key === "Meta") letGo();
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    // Nor does any browser tell of a key that goes up in another window.
    window.addEventListener("blur", letGo);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", letGo);
    };
  }, [hand]);
};
