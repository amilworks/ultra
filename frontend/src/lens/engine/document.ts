/** Loads the description of a file. `engine/docs/wire.md`, section 1. */
import { inTime, isBusy, pause, readAtMost, retryAfter, SILENCE_MS } from "./http";
import type { LensDocument } from "./protocol";

export type DocumentProblem =
  /** The session has ended. */
  | "signed-out"
  /** There is no such file, or it is not shared with this person. Nothing tells the two
   * apart. */
  | "not-found"
  /** This engine does not show such files. The previous viewer may. */
  | "unsupported"
  /** The file is broken. */
  | "unreadable"
  /** No answer, or none that makes sense. It may work later. */
  | "unavailable";

/** The reasons for `unreadable` that are about the content of the file. The others are about its
 * metadata, or about the server that prepares it. */
const DAMAGE: readonly (string | null)[] = ["header", "truncated", "damaged"];

export class LensDocumentError extends Error {
  override name = "LensDocumentError";

  constructor(
    readonly problem: DocumentProblem,
    /** A code from `engine/docs/wire.md`, if the server names one. */
    readonly reason: string | null = null,
  ) {
    super(reason ? `${problem}: ${reason}` : problem);
  }

  /** Whether the content of the file is broken, so that no viewer can show all of it. */
  get isDamaged(): boolean {
    return this.problem === "unreadable" && DAMAGE.includes(this.reason);
  }
}

export interface DocumentRequest {
  /** For every request, such as an API key. */
  headers?: Record<string, string>;
  signal?: AbortSignal;
  /** The server prepares the file: how far it is, from 0 to 1, or `null` if it does not say
   * so. */
  onPreparing?(progress: number | null): void;
}

/** So long a server may have no time. Preparing a file may take longer. */
const PATIENCE_MS = 30_000;
/** The longest document. `engine/docs/wire.md` */
const LONGEST_BYTES = 4 * 1024 * 1024;

const problems: Record<number, DocumentProblem> = {
  401: "signed-out",
  403: "not-found",
  404: "not-found",
  415: "unsupported",
  422: "unreadable",
};

/** An answer that arrives, and in one piece. */
const ask = async (url: string, options: RequestInit) => {
  const response = await inTime(fetch(url, options), SILENCE_MS);
  const bytes = await readAtMost(response, LONGEST_BYTES);
  return { response, text: new TextDecoder().decode(bytes ?? undefined) };
};

/** The fields of a JSON object, or none. */
const fieldsOf = (text: string): Record<string, unknown> => {
  try {
    return Object(JSON.parse(text)) as Record<string, unknown>;
  } catch {
    return {};
  }
};

/** Fails with a `LensDocumentError`, or with an `AbortError`. */
export const loadDocument = async (
  url: string,
  { headers = {}, signal, onPreparing }: DocumentRequest = {},
): Promise<LensDocument> => {
  /** Preparing a file takes minutes. One bad answer in so long a time does not end it. */
  let isPreparing = false;
  let busySince: number | null = null;
  for (;;) {
    const answer = await ask(url, {
      headers,
      signal,
      credentials: "include",
      cache: "no-store",
    }).catch(() => null);
    signal?.throwIfAborted();
    const { response = null, text = "" } = answer ?? {};
    const status = response?.status ?? 0;
    // A page to sign in may also come with this status, from something on the way.
    if (response && status === 200 && /^\s*\{/.test(text)) {
      return { text, url: response.url, headers };
    }
    const isBroken = !response || status >= 500;
    if (status === 202) {
      isPreparing = true;
      busySince = null;
      const { progress } = fieldsOf(text);
      onPreparing?.(typeof progress === "number" ? progress : null);
    } else if ((response && isBusy(response)) || (isPreparing && isBroken)) {
      busySince ??= performance.now();
      if (performance.now() - busySince > PATIENCE_MS) throw new LensDocumentError("unavailable");
    } else {
      const { error, reason } = fieldsOf(text);
      // A server that does not know such addresses gives no reason. It has the previous viewer.
      const isUnknown = status === 404 && typeof error !== "string";
      const problem = isUnknown ? "unsupported" : (problems[status] ?? "unavailable");
      throw new LensDocumentError(problem, typeof reason === "string" ? reason : null);
    }
    await pause(retryAfter(response), signal);
  }
};
