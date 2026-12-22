/* Where a note's menus open: rectangles in the viewport, taken when the menu opens. The page closes them
   on scroll and resize, so none of them has to follow the text. */

import type { NotesEditorAnchor } from "@/components/notes/MarkdownNoteEditor";

/** The caret or the selection the browser itself has, for a menu that opens without either being reported. */
export const domCaretAnchor = (within: HTMLElement | null): NotesEditorAnchor => {
  const selection = window.getSelection();
  const node = selection?.anchorNode ?? null;
  // A caret in an empty paragraph has no box of its own; the paragraph has.
  const block = node instanceof Element ? node : node?.parentElement;
  const range = selection?.rangeCount ? selection.getRangeAt(0).getBoundingClientRect?.() : undefined;
  const rect =
    within && node && within.contains(node)
      ? range?.height
        ? range
        : block?.getBoundingClientRect()
      : within?.getBoundingClientRect();
  return rect ? { left: rect.left, top: rect.top, bottom: rect.bottom } : { left: 0, top: 0, bottom: 0 };
};

/* A textarea says where its caret is only as a character count. The same text, set in the same type and
   the same width, ends where the caret is. */
export const textareaCaretAnchor = (textarea: HTMLTextAreaElement): NotesEditorAnchor => {
  const style = window.getComputedStyle(textarea);
  const mirror = document.createElement("div");
  mirror.setAttribute("aria-hidden", "true");
  mirror.style.position = "fixed";
  mirror.style.visibility = "hidden";
  mirror.style.boxSizing = "border-box";
  mirror.style.width = `${textarea.clientWidth}px`;
  mirror.style.padding = style.padding;
  mirror.style.font = style.font;
  mirror.style.tabSize = style.tabSize;
  mirror.style.whiteSpace = "pre-wrap";
  mirror.style.overflowWrap = "break-word";
  mirror.textContent = textarea.value.slice(0, textarea.selectionStart);
  const caret = document.createElement("span");
  caret.textContent = "\u200b";
  mirror.appendChild(caret);
  document.body.appendChild(mirror);
  const from = mirror.getBoundingClientRect();
  const at = caret.getBoundingClientRect();
  mirror.remove();
  const box = textarea.getBoundingClientRect();
  const top = box.top + (at.top - from.top) - textarea.scrollTop;
  return { left: box.left + (at.left - from.left), top, bottom: top + at.height };
};
