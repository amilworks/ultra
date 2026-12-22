import * as React from "react";

/** The button a menu hangs from, for a dialog that one of its items opened: the item itself is about to go. */
const openerOf = (element: Element | null): HTMLElement | null => {
  const menu = element?.closest('[role="menu"][aria-labelledby]');
  const button = menu ? document.getElementById(menu.getAttribute("aria-labelledby") ?? "") : null;
  return button ?? (element instanceof HTMLElement ? element : null);
};

/**
 * Radix gives focus back to a dialog's trigger. A dialog opened from state has none, so closing it drops the
 * keyboard at the top of the page. Spread this on the content and focus goes back to where it was, unless
 * something else has taken it by then.
 */
export function useReturnFocus(): {
  onOpenAutoFocus: (event: Event) => void;
  onCloseAutoFocus: (event: Event) => void;
} {
  const opener = React.useRef<HTMLElement | null>(null);
  return React.useMemo(
    () => ({
      onOpenAutoFocus: () => {
        opener.current = openerOf(document.activeElement);
      },
      onCloseAutoFocus: (event) => {
        event.preventDefault();
        if (document.activeElement === null || document.activeElement === document.body) {
          opener.current?.focus({ preventScroll: true });
        }
        opener.current = null;
      },
    }),
    []
  );
}
