import * as React from "react";

const FOCUSABLE = 'button, a[href], input, select, textarea, [tabindex]:not([tabindex="-1"])';

let contextMenuOpener: HTMLElement | null = null;

/** A context menu names nothing it hangs from, so it says so here when it opens. */
export function rememberContextMenuOpener(opener: HTMLElement | null): void {
  contextMenuOpener = opener;
}

/** What a menu hangs from, for a dialog that one of its items opened: the item itself is about to go. */
const openerOf = (element: Element | null): HTMLElement | null => {
  const menu = element?.closest('[role="menu"]');
  if (!menu) {
    return element instanceof HTMLElement && element !== document.body ? element : null;
  }
  const opener =
    document.getElementById(menu.getAttribute("aria-labelledby") ?? "") ?? contextMenuOpener;
  return opener?.matches(FOCUSABLE) ? opener : (opener?.querySelector<HTMLElement>(FOCUSABLE) ?? null);
};

/** The part of the screen around `element` that can hold the focus when what is in it goes away. */
const screenAround = (element: Element | null | undefined): HTMLElement | null =>
  element?.parentElement?.closest<HTMLElement>('[tabindex="-1"]') ?? null;

/** For a button that leaves with its press, as Try again does: the keys go on from the same part of the screen. */
export function keepFocusNear(button: Element): void {
  screenAround(button)?.focus({ preventScroll: true });
}

/** The ref of something that leaves by itself, as a wait does that is over. If it had the focus, the keys go on
 * from the same part of the screen. */
export function passFocusOn(element: Element | null): () => void {
  return () => {
    if (element?.contains(document.activeElement)) {
      keepFocusNear(element);
    }
  };
}

type AutoFocusHandlers = {
  onOpenAutoFocus?: (event: Event) => void;
  onCloseAutoFocus?: (event: Event) => void;
};

/**
 * Radix gives focus back to a dialog's trigger. A dialog opened from state has none, so closing it would drop
 * the keyboard at the top of the page. Dialog, AlertDialog and Sheet use this, so focus goes back to where it
 * was, unless something else has taken it by then. When what opened it is gone, the screen it was on takes the
 * focus. A screen that knows a better place prevents the close event and focuses that.
 */
export function useReturnFocus({
  onOpenAutoFocus,
  onCloseAutoFocus,
}: AutoFocusHandlers = {}): Required<AutoFocusHandlers> {
  const places = React.useRef<Array<HTMLElement | null>>([]);
  return {
    onOpenAutoFocus: (event) => {
      const opener = openerOf(document.activeElement);
      places.current = [opener, screenAround(opener)];
      onOpenAutoFocus?.(event);
    },
    onCloseAutoFocus: (event) => {
      onCloseAutoFocus?.(event);
      const target = places.current.find((place) => place?.isConnected);
      places.current = [];
      if (event.defaultPrevented) {
        return;
      }
      // A sheet that holds this dialog takes focus on its own frame first: nobody chose that either.
      const active = document.activeElement;
      const focusIsFree =
        active === null || active === document.body || (active !== target && active.contains(target ?? null));
      if (!focusIsFree) {
        event.preventDefault();
      } else if (target) {
        event.preventDefault();
        target.focus({ preventScroll: true });
      }
    },
  };
}
