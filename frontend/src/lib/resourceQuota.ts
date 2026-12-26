import { formatBytes } from "./format";

/** What the server adds to a refusal: the limit that was reached, on a number of files or on their size. */
type ResourceQuota = {
  scope_type: string;
  limit_resources?: number;
  current_resources: number;
  limit_bytes?: number;
  current_bytes: number;
  requested_bytes: number;
};

const QUOTA_OWNERS: Record<string, string> = {
  org: "your organization",
  project: "this project",
};

/** Says why an upload, an import or a restore was refused for a limit, and what helps. Null for any other error. */
export const describeResourceQuota = (detail: unknown): string | null => {
  const refusal = detail as { error?: unknown; quota?: ResourceQuota } | null | undefined;
  const quota = refusal?.quota;
  if (refusal?.error !== "resource_quota_exceeded" || !quota) {
    return null;
  }
  const owner = QUOTA_OWNERS[quota.scope_type] ?? "your account";
  if (quota.limit_bytes && quota.requested_bytes > quota.limit_bytes) {
    return `This needs ${formatBytes(quota.requested_bytes)}, but ${owner} can keep only ${formatBytes(
      quota.limit_bytes
    )}. Ask an administrator for more room.`;
  }
  const room = quota.limit_bytes
    ? `${owner} can keep ${formatBytes(quota.limit_bytes)} and has ${formatBytes(
        quota.current_bytes
      )}, and this needs ${formatBytes(quota.requested_bytes)}`
    : `${owner} can keep ${(quota.limit_resources ?? 0).toLocaleString()} files and has ${quota.current_resources.toLocaleString()}`;
  return `There is not enough room: ${room}. Move some files to trash and try again, or ask an administrator for more room.`;
};
