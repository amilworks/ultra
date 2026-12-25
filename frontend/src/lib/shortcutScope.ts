const OPEN_LAYER =
  '[role="dialog"][data-state="open"], [role="alertdialog"][data-state="open"], [role="menu"][data-state="open"], [data-slot="popover-content"][data-state="open"]';

/**
 * A dialog, sheet or popover is open, so the page is not what the user is typing into. Radix marks its
 * open overlays with `data-state="open"`, and locks the body while a modal is up; either signal is enough
 * to stand down.
 */
export const hasBlockingOverlay = (): boolean =>
  Boolean(document.querySelector(OPEN_LAYER)) || document.body.hasAttribute("data-scroll-locked");

/** The phone's drawer is the sidebar itself, so for a shortcut that closes it only what lies over it counts. */
export const hasOverlayOverSidebar = (): boolean =>
  Array.from(document.querySelectorAll(OPEN_LAYER)).some(
    (layer) => !layer.matches('[data-slot="sidebar"]')
  );

export const isEditableEventTarget = (target: EventTarget | null): boolean => {
  if (!(target instanceof Element)) {
    return false;
  }
  if (target instanceof HTMLElement && target.isContentEditable) {
    return true;
  }
  return Boolean(
    target.closest(
      "input, textarea, select, [role='textbox'], [contenteditable=''], [contenteditable='true']"
    )
  );
};

/**
 * Text that may have a use of its own for a shortcut of the sidebar. The composer has none, and Home puts
 * the caret in it, so there the shortcuts work and the draft stays where it is.
 */
export const isTextWithItsOwnShortcuts = (target: EventTarget | null): boolean =>
  isEditableEventTarget(target) &&
  !(target instanceof Element && target.closest(".composer-editor"));
