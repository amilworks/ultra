/**
 * Records how focus last arrived, as `data-focus-source="keyboard" | "pointer"`
 * on <html>, so the focus grammar in styles.css can keep pointer focus calm.
 *
 * Browsers already ring buttons only for keyboard focus, but they match
 * :focus-visible on EVERY focus of a text field, a click included. A click into
 * a field should not light it: the caret already says where typing goes. So
 * field and field-shell rings consult this attribute; before it is installed
 * (or where it never runs) fields ring as the browser decides.
 *
 * Only navigation counts as keyboard: Tab anywhere, and arrow, Home/End, Page,
 * Enter, Space or Escape outside a text field. Typing into a field, and
 * shortcuts held with a modifier, leave the source as it was, so a field a
 * person clicked stays calm while they type in it.
 */
export type FocusSource = "keyboard" | "pointer";

const NAVIGATION_KEYS = new Set([
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Home",
  "End",
  "PageUp",
  "PageDown",
  "Enter",
  " ",
  "Escape",
]);

const NON_TEXT_INPUT_TYPES = new Set([
  "button",
  "checkbox",
  "color",
  "file",
  "image",
  "radio",
  "range",
  "reset",
  "submit",
]);

export function isTextEntry(element: Element | null): boolean {
  if (!element) {
    return false;
  }
  if (element instanceof HTMLTextAreaElement) {
    return true;
  }
  if (element instanceof HTMLInputElement) {
    return !NON_TEXT_INPUT_TYPES.has(element.type);
  }
  return element.closest('[contenteditable]:not([contenteditable="false"])') !== null;
}

/** False after a tap or a click, when focusing a text field unasked would raise a phone's keyboard. */
export const focusCameFromKeyboard = (): boolean =>
  document.documentElement.dataset.focusSource !== "pointer";

export function installFocusSource(root: HTMLElement = document.documentElement): () => void {
  let source: FocusSource = "pointer";
  root.dataset.focusSource = source;
  const set = (next: FocusSource) => {
    // Written only on change: the attribute invalidates the focus rules, and
    // pointer events arrive far more often than the source changes.
    if (next !== source) {
      source = next;
      root.dataset.focusSource = next;
    }
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.metaKey || event.ctrlKey || event.altKey) {
      return;
    }
    if (event.key === "Tab") {
      set("keyboard");
      return;
    }
    if (NAVIGATION_KEYS.has(event.key) && !isTextEntry(document.activeElement)) {
      set("keyboard");
    }
  };
  const onPointerDown = () => set("pointer");
  const options = { capture: true, passive: true } as const;
  window.addEventListener("keydown", onKeyDown, options);
  window.addEventListener("pointerdown", onPointerDown, options);
  return () => {
    window.removeEventListener("keydown", onKeyDown, options);
    window.removeEventListener("pointerdown", onPointerDown, options);
    delete root.dataset.focusSource;
  };
}
