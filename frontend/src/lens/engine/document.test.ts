import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LensDocumentError, loadDocument } from "./document";

const address = "https://host/v2/uploads/a/lens";
const fetching = vi.fn<typeof fetch>();

const answer = (status: number, content?: unknown, headers: Record<string, string> = {}) => {
  const body = content === undefined ? null : JSON.stringify(content);
  const response = new Response(body, { status, headers });
  Object.defineProperty(response, "url", { value: `${address}?from=there` });
  return response;
};

beforeEach(() => {
  vi.useFakeTimers();
  fetching.mockReset();
  vi.stubGlobal("fetch", fetching);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("loadDocument", () => {
  it("passes the answer on unread", async () => {
    fetching.mockResolvedValue(answer(200, { store: "s/" }));
    const headers = { "X-API-Key": "k" };
    await expect(loadDocument(address, { headers })).resolves.toEqual({
      text: '{"store":"s/"}',
      url: `${address}?from=there`,
      headers,
    });
    expect(fetching).toHaveBeenCalledWith(
      address,
      expect.objectContaining({ headers, credentials: "include", cache: "no-store" }),
    );
  });

  it("waits while the server prepares the file, however long that takes", async () => {
    const steps = Array.from({ length: 120 }, (_, i) => i / 120);
    for (const progress of steps) {
      const content = { status: "preparing", progress };
      fetching.mockResolvedValueOnce(answer(202, content, { "Retry-After": "1" }));
    }
    fetching.mockResolvedValueOnce(answer(202, { status: "preparing" }));
    fetching.mockResolvedValueOnce(answer(200, {}));
    const onPreparing = vi.fn();
    const loaded = loadDocument(address, { onPreparing });
    await vi.advanceTimersByTimeAsync(900);
    expect(fetching).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(121_000);
    await expect(loaded).resolves.toHaveProperty("text", "{}");
    expect(onPreparing.mock.calls.map(([progress]) => progress)).toEqual([...steps, null]);
  });

  it("goes on waiting after an answer that was lost or came from elsewhere", async () => {
    const preparing = () => answer(202, { status: "preparing" }, { "Retry-After": "1" });
    fetching.mockResolvedValueOnce(preparing());
    fetching.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    fetching.mockResolvedValueOnce(answer(502, "a gateway"));
    // The time without an answer begins anew after every answer.
    for (let i = 0; i < 40; i++) fetching.mockResolvedValueOnce(preparing());
    fetching.mockResolvedValueOnce(answer(500, "a restart"));
    fetching.mockResolvedValueOnce(answer(200, {}));
    const loaded = expect(loadDocument(address)).resolves.toHaveProperty("text", "{}");
    await vi.advanceTimersByTimeAsync(60_000);
    await loaded;
  });

  it("does not wait for ever for a server that prepared a file and is gone", async () => {
    fetching.mockRejectedValue(new TypeError("Failed to fetch"));
    fetching.mockResolvedValueOnce(answer(202, {}));
    const failed = expect(loadDocument(address)).rejects.toHaveProperty("problem", "unavailable");
    await vi.advanceTimersByTimeAsync(40_000);
    await failed;
    expect(fetching.mock.calls.length).toBeGreaterThan(20);
  });

  it("does not wait for ever for an answer, or for the rest of one", async () => {
    const start = (body: ReadableStreamDefaultController) => body.enqueue(Uint8Array.of(123));
    const endless = new Response(new ReadableStream({ start }));
    for (const silent of [new Promise<Response>(() => undefined), Promise.resolve(endless)]) {
      fetching.mockReturnValueOnce(silent);
      const failed = expect(loadDocument(address)).rejects.toHaveProperty("problem", "unavailable");
      await vi.advanceTimersByTimeAsync(30_000);
      await failed;
    }
  });

  it("does not take a page to sign in, or a document without end, for a file", async () => {
    const long = `{"name":"${"a".repeat(4 * 1024 * 1024)}"}`;
    for (const body of ["<!doctype html><title>Sign in</title>", "", '"text"', long]) {
      fetching.mockResolvedValueOnce(new Response(body, { status: 200 }));
      await expect(loadDocument(address)).rejects.toMatchObject({
        problem: "unavailable",
        reason: null,
      });
    }
  });

  it("asks again when the server has no time, but not for ever", async () => {
    fetching.mockImplementation(async () => answer(503, {}, { "Retry-After": "2" }));
    const loaded = loadDocument(address);
    const failed = expect(loaded).rejects.toEqual(new LensDocumentError("unavailable"));
    await vi.advanceTimersByTimeAsync(60_000);
    await failed;
    expect(fetching.mock.calls.length).toBeGreaterThan(10);
    expect(fetching.mock.calls.length).toBeLessThan(20);
  });

  it.each([
    [401, undefined, "signed-out", null],
    [403, undefined, "not-found", null],
    [404, { error: "not found" }, "not-found", null],
    [404, "from a server of an older version", "unsupported", null],
    [415, { error: "lens_unsupported", reason: "data_type" }, "unsupported", "data_type"],
    [422, { error: "lens_unreadable", reason: "preparing" }, "unreadable", "preparing"],
    [500, undefined, "unavailable", null],
    [503, "not an object", "unavailable", null],
  ] as const)("says what %i means", async (status, content, problem, reason) => {
    fetching.mockResolvedValue(answer(status, content));
    await expect(loadDocument(address)).rejects.toMatchObject({
      name: "LensDocumentError",
      problem,
      reason,
    });
    expect(fetching).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["header", true],
    ["truncated", true],
    ["damaged", true],
    // Something about it is wrong, or the server cannot prepare it.
    ["metadata", false],
    ["too_large", false],
    ["preparing", false],
    [undefined, false],
  ])("knows whether the content of the file is broken: %s", async (reason, isDamaged) => {
    fetching.mockResolvedValue(answer(422, { error: "lens_unreadable", reason }));
    await expect(loadDocument(address)).rejects.toMatchObject({ isDamaged });
  });

  it("tells a broken line from somebody who gave up", async () => {
    fetching.mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(loadDocument(address)).rejects.toHaveProperty("problem", "unavailable");

    const controller = new AbortController();
    fetching.mockResolvedValue(answer(202, {}));
    const loaded = loadDocument(address, { signal: controller.signal });
    const failed = expect(loaded).rejects.toHaveProperty("name", "AbortError");
    await vi.advanceTimersByTimeAsync(10);
    controller.abort();
    await failed;
    expect(fetching).toHaveBeenCalledTimes(2);
  });

  it.each([202, 422])("says nothing about a file that nobody waits for (%i)", async (status) => {
    const controller = new AbortController();
    const { signal } = controller;
    const body = new ReadableStream({
      start: (stream) =>
        signal.addEventListener("abort", () => stream.error(new DOMException("", "AbortError"))),
    });
    fetching.mockResolvedValue(new Response(body, { status }));
    const onPreparing = vi.fn();
    const loaded = loadDocument(address, { signal, onPreparing });
    const failed = expect(loaded).rejects.toHaveProperty("name", "AbortError");
    await vi.advanceTimersByTimeAsync(5);
    // The answer has begun when the person goes on.
    controller.abort();
    await failed;
    expect(onPreparing).not.toHaveBeenCalled();
    expect(fetching).toHaveBeenCalledTimes(1);
  });
});
