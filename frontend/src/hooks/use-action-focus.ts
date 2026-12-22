import { useCallback, useEffect, useRef } from "react";

/** Nothing has the focus, or the dialog around the button took it because what was focused in it went away. */
const focusIsLostFrom = (button: Element): boolean => {
  const focused = document.activeElement;
  return (
    !focused ||
    focused === document.body ||
    (focused.matches('[role="dialog"]') && focused.contains(button))
  );
};

/** The person has gone on to something outside `place`. Nothing focused at all isn't somewhere else. */
export const focusHasLeft = (place: Element | null): boolean => {
  const focused = document.activeElement;
  return !!focused && focused !== document.body && !place?.contains(focused);
};

/**
 * A button goes off, or leaves, while the action it started runs, and the browser takes the focus from it.
 * Call what this returns when the action starts. Once `busy` is over the focus goes back to the button, or to
 * `instead` where the button is gone or still off, unless it has moved somewhere else by then.
 */
export function useActionFocus(busy: boolean, instead?: () => HTMLElement | null) {
  const started = useRef<{ button: Element; ran: boolean } | null>(null);
  // After every render, because an action that only replaces its own button is never busy.
  useEffect(() => {
    const action = started.current;
    if (!action) {
      return;
    }
    if (busy) {
      action.ran = true;
      return;
    }
    const { button, ran } = action;
    if (focusIsLostFrom(button)) {
      started.current = null;
      const usable = button instanceof HTMLElement && button.isConnected && !button.matches(":disabled");
      // A button that was never off kept its focus until the person left it.
      if (ran || !usable) {
        (usable ? button : instead?.())?.focus({ preventScroll: true });
      }
    } else if (ran || document.activeElement !== button) {
      started.current = null;
    }
  });
  return useCallback((button: Element | null = document.activeElement) => {
    started.current = button && { button, ran: false };
  }, []);
}
