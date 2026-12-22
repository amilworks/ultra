import * as React from "react";

const FOCUSABLE = 'button, a[href], input, select, textarea, [tabindex]:not([tabindex="-1"])';

let contextMenuOpener: HTMLElement | null = null;

/** A context menu names nothing it hangs from, so it says so here when it opens. */
export function rememberContextMenuOpener(): void {
  contextMenuOpener = document.querySelector<HTMLElement>(
    '[data-slot="context-menu-trigger"][data-state="open"]'
  );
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

type AutoFocusHandlers = {
  onOpenAutoFocus?: (event: Event) => void;
  onCloseAutoFocus?: (event: Event) => void;
};

/**
 * Radix gives focus back to a dialog's trigger. A dialog opened from state has none, so closing it would drop
 * the keyboard at the top of the page. Dialog, AlertDialog and Sheet use this, so focus goes back to where it
 * was, unless something else has taken it by then. A screen that knows a better place, because what opened
 * the dialog is gone, prevents the close event and focuses that.
 */
export function useReturnFocus({
  onOpenAutoFocus,
  onCloseAutoFocus,
}: AutoFocusHandlers = {}): Required<AutoFocusHandlers> {
  const opener = React.useRef<HTMLElement | null>(null);
  return {
    onOpenAutoFocus: (event) => {
      opener.current = openerOf(document.activeElement);
      onOpenAutoFocus?.(event);
    },
    onCloseAutoFocus: (event) => {
      onCloseAutoFocus?.(event);
      const target = opener.current;
      opener.current = null;
      if (event.defaultPrevented) {
        return;
      }
      const focusIsFree =
        document.activeElement === null || document.activeElement === document.body;
      if (!focusIsFree) {
        event.preventDefault();
      } else if (target?.isConnected) {
        event.preventDefault();
        target.focus({ preventScroll: true });
      }
    },
  };
}
