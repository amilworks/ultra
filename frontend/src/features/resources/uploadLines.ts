import type { ResourceUploadProgress } from "@/components/ResourceBrowser";

const IN_FLIGHT_STATUSES = new Set(["queued", "creating", "uploading", "verifying"]);

/** Whether this page is busy with the upload. */
export const isUploadInFlight = ({ status }: Pick<ResourceUploadProgress, "status">): boolean =>
  IN_FLIGHT_STATUSES.has(String(status || "").toLowerCase());

/** The line of an upload with which this page is not busy any more. If it was, it can go on. */
export const interruptedUploadLine = (line: ResourceUploadProgress): ResourceUploadProgress =>
  isUploadInFlight(line) ? { ...line, status: "needs_file" } : line;
