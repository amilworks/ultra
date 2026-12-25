import type { ApiClient } from "@/lib/api";
import type {
  AdminCreateOrganizationRequest,
  AdminCreateUserRequest,
  AdminOrganization,
  AdminOrganizationListResponse,
  AdminRunActionResponse,
  AdminUserStatus,
  AdminUserAccount,
  AdminIssueListResponse,
  AdminMetricsResponse,
  AdminOverviewResponse,
  AdminRunListResponse,
  AdminUserListResponse,
} from "@/types";

export type AdminOverviewQuery = {
  topUsers?: number;
  issueLimit?: number;
};

export type AdminRunQuery = {
  limit?: number;
  offset?: number;
  query?: string;
  status?: string;
  userId?: string;
};

export type AdminUserQuery = {
  limit?: number;
  query?: string;
};

export type AdminOrganizationQuery = {
  limit?: number;
  query?: string;
};

export const loadAdminOverview = (
  apiClient: ApiClient,
  query: AdminOverviewQuery = {}
): Promise<AdminOverviewResponse> =>
  apiClient.getAdminOverview({
    topUsers: query.topUsers ?? 8,
    issueLimit: query.issueLimit ?? 12,
  });

export const loadAdminMetrics = (
  apiClient: ApiClient,
  rangeDays?: number
): Promise<AdminMetricsResponse> => apiClient.getAdminMetrics({ rangeDays });

export const loadAdminUsers = (
  apiClient: ApiClient,
  query: AdminUserQuery = {}
): Promise<AdminUserListResponse> =>
  apiClient.listAdminUsers({
    limit: query.limit ?? 250,
    query: query.query,
  });

/**
 * The rows a search found, and everyone, whom the figures are about. Without a search the two are one answer.
 * With one, `everyone` is asked for only when it is needed: typing changes the rows and not the figures.
 */
export const loadAdminUsersWithEveryone = async (
  apiClient: ApiClient,
  { query, needsEveryone }: { query: string; needsEveryone: boolean }
): Promise<{ found: AdminUserListResponse; everyone: AdminUserListResponse | null }> => {
  const found = loadAdminUsers(apiClient, { query: query || undefined });
  const everyone = !query ? found : needsEveryone ? loadAdminUsers(apiClient) : null;
  const [foundNow, everyoneNow] = await Promise.all([found, everyone]);
  return { found: foundNow, everyone: everyoneNow };
};

export const loadAdminOrganizations = (
  apiClient: ApiClient,
  query: AdminOrganizationQuery = {}
): Promise<AdminOrganizationListResponse> =>
  apiClient.listAdminOrganizations({
    limit: query.limit ?? 250,
    query: query.query,
  });

export const createAdminOrganization = (
  apiClient: ApiClient,
  payload: AdminCreateOrganizationRequest
): Promise<AdminOrganization> => apiClient.createAdminOrganization(payload);

export const createAdminUser = (
  apiClient: ApiClient,
  payload: AdminCreateUserRequest
): Promise<AdminUserAccount> => apiClient.createAdminUser(payload);

export const deleteAdminUser = (
  apiClient: ApiClient,
  userId: string
): Promise<AdminUserAccount> => apiClient.deleteAdminUser(userId);

export const updateAdminUserStatus = (
  apiClient: ApiClient,
  userId: string,
  status: AdminUserStatus
): Promise<AdminUserAccount> => apiClient.updateAdminUserStatus(userId, status);

export const loadAdminRuns = (
  apiClient: ApiClient,
  query: AdminRunQuery = {}
): Promise<AdminRunListResponse> =>
  apiClient.listAdminRuns({
    limit: query.limit ?? 100,
    offset: query.offset ?? 0,
    query: query.query,
    status: query.status,
    userId: query.userId,
  });

export const loadAdminIssues = (
  apiClient: ApiClient,
  limit = 25
): Promise<AdminIssueListResponse> => apiClient.listAdminIssues(limit);

export const requeueAdminRun = (
  apiClient: ApiClient,
  runId: string,
  reason = "admin requeue"
): Promise<AdminRunActionResponse> =>
  apiClient.requeueAdminRun(runId, reason);
