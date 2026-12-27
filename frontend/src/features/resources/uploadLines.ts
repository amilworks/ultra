import type { ResourceUploadProgress } from "@/components/ResourceBrowser";

/** Every account has its own lines, because the names of files are not for whoever signs in next. */
const storageKey = (account: string): string =>
  `bisque.frontend.resourceUploadProgress.v3:${encodeURIComponent(account)}`;

const IN_FLIGHT_STATUSES = new Set(["queued", "creating", "uploading", "verifying"]);

/** Whether this page is busy with the upload. */
export const isUploadInFlight = ({ status }: Pick<ResourceUploadProgress, "status">): boolean =>
  IN_FLIGHT_STATUSES.has(String(status || "").toLowerCase());

/** The line of an upload with which this page is not busy any more. If it was, it can go on. */
export const interruptedUploadLine = (line: ResourceUploadProgress): ResourceUploadProgress =>
  isUploadInFlight(line) ? { ...line, status: "needs_file" } : line;

const normalizeUploadLine = (value: unknown): ResourceUploadProgress | null => {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const record = value as Record<string, unknown>;
  const id = String(record.id ?? "").trim();
  const fileName = String(record.fileName ?? "").trim();
  if (!id || !fileName) {
    return null;
  }
  return {
    id,
    fingerprint:
      typeof record.fingerprint === "string" && record.fingerprint.trim()
        ? record.fingerprint.trim()
        : null,
    sessionId:
      typeof record.sessionId === "string" && record.sessionId.trim()
        ? record.sessionId.trim()
        : null,
    fileToken:
      typeof record.fileToken === "string" && record.fileToken.trim()
        ? record.fileToken.trim()
        : null,
    fileName,
    relativePath:
      typeof record.relativePath === "string" && record.relativePath.trim()
        ? record.relativePath.trim()
        : null,
    status: String(record.status ?? "uploading"),
    totalBytes: Math.max(0, Math.floor(Number(record.totalBytes) || 0)),
    bytesVerified: Math.max(0, Math.floor(Number(record.bytesVerified) || 0)),
    error: typeof record.error === "string" && record.error.trim() ? record.error.trim() : null,
  };
};

/** The lines that the browser has kept. Whatever was on its way when they were written has stopped. */
export const readUploadLines = (account: string | null): ResourceUploadProgress[] => {
  if (typeof window === "undefined" || !account) {
    return [];
  }
  try {
    const raw = window.localStorage.getItem(storageKey(account));
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed
      .map(normalizeUploadLine)
      .filter((line): line is ResourceUploadProgress => Boolean(line))
      .map(interruptedUploadLine)
      .slice(0, 12);
  } catch {
    return [];
  }
};

export const writeUploadLines = (account: string | null, lines: ResourceUploadProgress[]): void => {
  if (typeof window === "undefined" || !account) {
    return;
  }
  try {
    window.localStorage.setItem(storageKey(account), JSON.stringify(lines.slice(0, 12)));
  } catch {
    // Local persistence is best effort; backend upload sessions remain authoritative.
  }
};
