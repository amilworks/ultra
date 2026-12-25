import { afterAll, beforeAll } from "vitest";

/**
 * Milkdown looks three seconds after an editor opened whether it is ready, also when it has long been. By then
 * the page the tests ran on can be gone, and `removeEventListener` with it, which fails a run in which every
 * test passed. Call this in a file that opens the editor: what is still waiting when its tests end is stopped.
 */
export function stopTimersAfterTests(): void {
  const start = globalThis.setTimeout;
  const started = new Set<ReturnType<typeof setTimeout>>();
  beforeAll(() => {
    globalThis.setTimeout = Object.assign((...args: Parameters<typeof setTimeout>) => {
      const timer = start(...args);
      started.add(timer);
      return timer;
    }, start) as typeof setTimeout;
  });
  afterAll(() => {
    started.forEach((timer) => clearTimeout(timer));
    globalThis.setTimeout = start;
  });
}
