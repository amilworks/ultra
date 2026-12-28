/** How the engine talks to the server. `engine/docs/wire.md` says what the answers mean. */

/** A server that says nothing for so long has hung up without a word. */
export const SILENCE_MS = 30_000;
/** So long the browser may take to load one of the engine's own files. */
export const DOWNLOAD_MS = 120_000;

/** Limits for the time between two questions, and what it is if the server does not say. */
const SHORTEST_MS = 250;
const LONGEST_MS = 10_000;
const DEFAULT_MS = 1000;

/** How long the server wants to be left alone, from its `Retry-After` header. */
export const retryAfter = (response: Response | null): number => {
  const text = response?.headers.get("Retry-After");
  if (!text) return DEFAULT_MS;
  // Seconds, or a date.
  const ms = /^\s*\d+\s*$/.test(text) ? Number(text) * 1000 : Date.parse(text) - Date.now();
  return Number.isNaN(ms) ? DEFAULT_MS : Math.min(Math.max(ms, SHORTEST_MS), LONGEST_MS);
};

/** Whether the server is there but has no time at the moment. */
export const isBusy = (response: Response): boolean =>
  response.status === 429 || (response.status === 503 && response.headers.has("Retry-After"));

/** Whether it is a page for people, such as one to sign in. The server sends none, so something
 * on the way to it has answered. */
export const isPage = (response: Response): boolean =>
  response.headers.get("Content-Type")?.startsWith("text/html") ?? false;

/** Whether the server itself says why there is no data. It does so in JSON. A server that does not
 * know such addresses, because it is of an older version, answers in plain text. */
export const isExplained = (response: Response): boolean =>
  response.headers.get("Content-Type")?.startsWith("application/json") ?? false;

/**
 * How long the server took to begin with an answer that is there completely, in milliseconds.
 * `null` if nothing was sent, because the browser had kept the answer. `seen` is how long it
 * looked from here. That includes the time in the browser's own queue, and counts only if the
 * browser says nothing.
 */
export const waitedFor = (address: URL, seen: number): number | null => {
  const entries = performance.getEntriesByName(address.href, "resource");
  const last = entries[entries.length - 1] as PerformanceResourceTiming | undefined;
  if (!last) return seen;
  if (last.transferSize < last.encodedBodySize) return null;
  // Another origin may keep its times to itself. They are 0 then.
  return last.requestStart > 0 ? last.responseStart - last.requestStart : seen;
};

/** Waits for something that may never come, but not for ever. */
export const inTime = <T>(work: Promise<T>, ms: number): Promise<T> =>
  new Promise((resolve, reject) => {
    const late = () => reject(new Error(`no answer after ${ms / 1000} seconds`));
    const timer = setTimeout(late, ms);
    void work.then(resolve, reject).finally(() => clearTimeout(timer));
  });

/** Waits for something as long as somebody wants it, and fails with an `AbortError` otherwise. */
export const unless = <T>(signal: AbortSignal, work: Promise<T>): Promise<T> =>
  new Promise((resolve, reject) => {
    const stop = () => reject(signal.reason as Error);
    if (signal.aborted) stop();
    signal.addEventListener("abort", stop, { once: true });
    void work.then(resolve, reject).finally(() => signal.removeEventListener("abort", stop));
  });

/** Resolves after some time. Fails with an `AbortError` as soon as nobody waits any more. */
export const pause = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    const stop = () => {
      clearTimeout(timer);
      reject(new DOMException("Not needed any more", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", stop);
      resolve();
    }, ms);
    if (signal?.aborted) stop();
    else signal?.addEventListener("abort", stop, { once: true });
  });

/**
 * Reads an answer of at most `limit` bytes, and says after each part how much is there, and how
 * long the answer is if that is known. Resolves to `null` if it is longer, without reading the
 * rest. Fails if it breaks off, or if nothing more comes.
 */
export const readAtMost = async (
  response: Response,
  limit: number,
  onPart?: (size: number, length?: number) => void,
): Promise<Uint8Array<ArrayBuffer> | null> => {
  const { headers } = response;
  // A packed answer may become much longer than its header says, or a little shorter.
  const said = headers.has("Content-Encoding") ? null : headers.get("Content-Length");
  const length = said === null ? undefined : Number(said);
  if (length !== undefined && length > limit) return null;
  if (!response.body) return new Uint8Array(0);

  const reader = response.body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await inTime(reader.read(), SILENCE_MS);
      if (done) break;
      size += value.length;
      if (size > limit) return null;
      parts.push(value);
      onPart?.(size, length);
    }
  } finally {
    // Gives the connection back if something was left.
    reader.cancel().catch(() => undefined);
  }
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const part of parts) {
    bytes.set(part, at);
    at += part.length;
  }
  return bytes;
};
