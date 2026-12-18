import { readFileSync } from "node:fs";
import path from "node:path";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { scheduleStorageWrite } from "./scheduleStorageWrite";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

const setVisibility = (state: DocumentVisibilityState): void => {
  Object.defineProperty(document, "visibilityState", { configurable: true, value: state });
};

const hidePage = (): void => {
  setVisibility("hidden");
  document.dispatchEvent(new Event("visibilitychange"));
};

describe("scheduleStorageWrite", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    setVisibility("visible");
  });

  afterEach(() => {
    vi.useRealTimers();
    Reflect.deleteProperty(document, "visibilityState");
  });

  it("writes once after the debounce", () => {
    const write = vi.fn();
    const cleanup = scheduleStorageWrite(write, 250);

    vi.advanceTimersByTime(249);
    expect(write).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(write).toHaveBeenCalledTimes(1);

    window.dispatchEvent(new Event("pagehide"));
    expect(write).toHaveBeenCalledTimes(1);
    cleanup();
  });

  it("flushes a pending write when the page hides inside the debounce window", () => {
    const write = vi.fn();
    const cleanup = scheduleStorageWrite(write, 250);

    vi.advanceTimersByTime(100);
    hidePage();
    expect(write).toHaveBeenCalledTimes(1);

    window.dispatchEvent(new Event("pagehide"));
    vi.advanceTimersByTime(250);
    expect(write).toHaveBeenCalledTimes(1);
    cleanup();
  });

  it("flushes a pending write on pagehide", () => {
    const write = vi.fn();
    const cleanup = scheduleStorageWrite(write, 150);

    window.dispatchEvent(new Event("pagehide"));
    expect(write).toHaveBeenCalledTimes(1);
    cleanup();
  });

  it("does not rewrite stored state when an idle tab hides", () => {
    // Another tab may have stored newer drafts since this tab's last write.
    const write = vi.fn();
    const cleanup = scheduleStorageWrite(write, 250);
    vi.advanceTimersByTime(250);
    expect(write).toHaveBeenCalledTimes(1);

    hidePage();
    window.dispatchEvent(new Event("pagehide"));
    expect(write).toHaveBeenCalledTimes(1);
    cleanup();
  });

  it("ignores a visibilitychange that leaves the page visible", () => {
    const write = vi.fn();
    const cleanup = scheduleStorageWrite(write, 250);

    document.dispatchEvent(new Event("visibilitychange"));
    expect(write).not.toHaveBeenCalled();
    cleanup();
  });

  it("cancels an unwritten change on cleanup so the next schedule owns the write", () => {
    const stale = vi.fn();
    const cleanupStale = scheduleStorageWrite(stale, 250);
    cleanupStale();
    const fresh = vi.fn();
    const cleanupFresh = scheduleStorageWrite(fresh, 250);

    hidePage();
    vi.advanceTimersByTime(250);
    expect(stale).not.toHaveBeenCalled();
    expect(fresh).toHaveBeenCalledTimes(1);
    cleanupFresh();
  });

  it("backs both composer persistence effects in App", () => {
    const writes = [...appSource.matchAll(/scheduleStorageWrite\(\(\) => \{([\s\S]*?)\}, (\d+)\)/g)];
    const keys = writes.map((match) => match[1].match(/[A-Z_]+_STORAGE_KEY/)?.[0]);

    expect(keys).toEqual(
      expect.arrayContaining(["BRIEF_TOKEN_STORAGE_KEY", "COMPOSER_DRAFTS_STORAGE_KEY"])
    );
  });
});
