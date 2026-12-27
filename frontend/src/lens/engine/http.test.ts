import { afterEach, describe, expect, it, vi } from "vitest";

import {
  inTime,
  isBusy,
  isPage,
  pause,
  readAtMost,
  retryAfter,
  SILENCE_MS,
  waitedFor,
} from "./http";
import { record } from "./standIns";

afterEach(() => vi.useRealTimers());

const bytes = (length: number) => Uint8Array.from({ length }, (_, i) => i % 251);

/** An answer that arrives in parts, whatever its headers say. */
const inParts = (parts: number[], headers: Record<string, string>) => {
  const all = bytes(parts.reduce((sum, part) => sum + part, 0));
  const cancel = vi.fn();
  let at = 0;
  const body = new ReadableStream<Uint8Array>({
    pull: (controller) => {
      const part = parts.shift();
      if (part === undefined) controller.close();
      else controller.enqueue(all.slice(at, (at += part)));
    },
    cancel,
  });
  return { response: new Response(body, { headers }), all, cancel };
};

describe("waitedFor", () => {
  const address = new URL("https://host/a?bytes=0-9");
  const ask = (...records: unknown[]) => {
    const recorded = vi.fn(() => records);
    vi.stubGlobal("performance", { getEntriesByName: recorded });
    const waited = waitedFor(address, 500);
    expect(recorded).toHaveBeenCalledWith("https://host/a?bytes=0-9", "resource");
    return waited;
  };
  afterEach(() => vi.unstubAllGlobals());

  it("leaves out the time in the browser's own queue", () => {
    expect(ask(record(1300, 1000, 450, 480))).toBe(30);
    expect(ask(record(300, 0, 450, 480)), "an empty answer").toBe(30);
  });

  it("knows what the browser had kept", () => {
    expect(ask(record(0, 1000, 5, 5))).toBeNull();
    expect(ask(record(300, 1000, 450, 480)), "the server has said that it is still good").toBeNull();
    // The same address once more, after the browser has thrown it away.
    expect(ask(record(0, 1000, 5, 5), record(1300, 1000, 450, 480))).toBe(30);
  });

  it("takes what it has seen itself if the browser says nothing", () => {
    expect(ask()).toBe(500);
    expect(ask(record(0, 0, 0, 0)), "another origin").toBe(500);
  });
});

describe("readAtMost", () => {
  it("reads what is as long as allowed", async () => {
    for (const headers of [{ "Content-Length": "9" }, {}] as Record<string, string>[]) {
      expect(await readAtMost(new Response(bytes(9), { headers }), 9)).toEqual(bytes(9));
    }
  });

  it("does not begin to read what is too long", async () => {
    const response = new Response(bytes(9), { headers: { "Content-Length": "9" } });
    expect(await readAtMost(response, 8)).toBeNull();
    expect(response.bodyUsed).toBe(false);
  });

  it("puts the parts of a packed answer together", async () => {
    // Noise becomes a little longer when it is packed.
    const headers = { "Content-Encoding": "gzip", "Content-Length": "12" };
    const { response, all } = inParts([4, 1, 5], headers);
    expect(await readAtMost(response, 10)).toEqual(all);
  });

  it("says after each part how much is there, and of how much", async () => {
    for (const [headers, length] of [
      [{ "Content-Length": "10" }, 10],
      [{}, undefined],
      // So long it was before the browser unpacked it.
      [{ "Content-Encoding": "gzip", "Content-Length": "3" }, undefined],
    ] as [Record<string, string>, number | undefined][]) {
      const onPart = vi.fn();
      await readAtMost(inParts([4, 1, 5], headers).response, 10, onPart);
      expect(onPart.mock.calls).toEqual([
        [4, length],
        [5, length],
        [10, length],
      ]);
    }
  });

  it("stops where a packed answer becomes too long", async () => {
    const headers = { "Content-Encoding": "gzip", "Content-Length": "3" };
    const { response, cancel } = inParts([4, 4, 4, 1000], headers);
    expect(await readAtMost(response, 10)).toBeNull();
    expect(cancel).toHaveBeenCalled();
  });

  it("counts an answer that does not say how long it is", async () => {
    expect(await readAtMost(inParts([6, 6], {}).response, 11)).toBeNull();
    expect(await readAtMost(inParts([6, 6], {}).response, 12)).toHaveLength(12);
  });

  it("waits as long as something comes, and not for a server that says nothing more", async () => {
    vi.useFakeTimers();
    let body!: ReadableStreamDefaultController<Uint8Array>;
    const cancel = vi.fn();
    const reading = readAtMost(
      new Response(new ReadableStream({ start: (controller) => void (body = controller), cancel })),
      100,
    );
    const failed = expect(reading).rejects.toThrow("no answer after 30 seconds");
    for (let i = 0; i < 9; i++) {
      await vi.advanceTimersByTimeAsync(SILENCE_MS - 1);
      body.enqueue(bytes(1));
    }
    await vi.advanceTimersByTimeAsync(SILENCE_MS - 1);
    expect(cancel).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    await failed;
    expect(cancel).toHaveBeenCalled();
  });

  it("fails if the answer breaks off", async () => {
    const start = (controller: ReadableStreamDefaultController<Uint8Array>) => {
      controller.enqueue(bytes(4));
      controller.error(new TypeError("network error"));
    };
    await expect(readAtMost(new Response(new ReadableStream({ start })), 100)).rejects.toThrow(
      "network error",
    );
  });
});

describe("inTime", () => {
  it("passes on what comes, and leaves no timer behind", async () => {
    vi.useFakeTimers();
    await expect(inTime(Promise.resolve(3), 1000)).resolves.toBe(3);
    await expect(inTime(Promise.reject(new Error("no")), 1000)).rejects.toThrow("no");
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("retryAfter", () => {
  const after = (text: string | null) =>
    retryAfter(new Response(null, { headers: text === null ? {} : { "Retry-After": text } }));

  it("understands seconds and dates, within reason", () => {
    expect(after("3")).toBe(3000);
    expect(after("0")).toBe(250);
    expect(after("86400")).toBe(10_000);
    const soon = after(new Date(Date.now() + 5000).toUTCString());
    expect(soon).toBeGreaterThan(3000);
    expect(soon).toBeLessThanOrEqual(5000);
    expect(after("tomorrow")).toBe(1000);
    expect(after(null)).toBe(1000);
  });

  it("tells a busy server from a broken one", () => {
    const busy = (status: number, headers = {}) => isBusy(new Response(null, { status, headers }));
    expect(busy(429)).toBe(true);
    expect(busy(503, { "Retry-After": "1" })).toBe(true);
    expect(busy(503)).toBe(false);
    expect(busy(500, { "Retry-After": "1" })).toBe(false);
  });
});

describe("isPage", () => {
  it("knows a page for people from data", () => {
    const page = (type?: string) =>
      isPage(new Response(null, { headers: type ? { "Content-Type": type } : {} }));
    expect(page("text/html; charset=utf-8")).toBe(true);
    expect([page("application/octet-stream"), page("application/json"), page()]).toEqual([
      false,
      false,
      false,
    ]);
  });
});

describe("pause", () => {
  it("ends when nobody waits any more", async () => {
    const controller = new AbortController();
    const waiting = pause(60_000, controller.signal);
    controller.abort();
    await expect(waiting).rejects.toHaveProperty("name", "AbortError");
    await expect(pause(60_000, controller.signal)).rejects.toHaveProperty("name", "AbortError");
    await expect(pause(1)).resolves.toBeUndefined();
  });

  it("does not listen any more once it is over", async () => {
    const { signal } = new AbortController();
    const remove = vi.spyOn(signal, "removeEventListener");
    await pause(1, signal);
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
  });
});
