/**
 * Run `write` at most once: after `delayMs`, or as soon as the page hides
 * (`pagehide`, or `visibilitychange` to hidden), whichever comes first.
 *
 * The debounce keeps typing cheap; the hide flush keeps a reload, tab close or
 * mobile app switch inside the debounce window from losing the last change.
 * A write that already happened is never repeated on hide, so a tab that hides
 * while idle cannot overwrite newer state another tab has since stored.
 *
 * Returns a cleanup for an effect: it cancels a write that has not happened
 * (the next effect run schedules the newer state) and removes the listeners.
 */
export const scheduleStorageWrite = (write: () => void, delayMs: number): (() => void) => {
  let pending = true;
  const flush = (): void => {
    if (!pending) return;
    pending = false;
    write();
  };
  const flushWhenHidden = (): void => {
    if (document.visibilityState === "hidden") flush();
  };
  const timeoutId = window.setTimeout(flush, delayMs);
  window.addEventListener("pagehide", flush);
  document.addEventListener("visibilitychange", flushWhenHidden);
  return () => {
    pending = false;
    window.clearTimeout(timeoutId);
    window.removeEventListener("pagehide", flush);
    document.removeEventListener("visibilitychange", flushWhenHidden);
  };
};
