import { useEffect, useId, useState, type FormEvent, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Field, SearchField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { ListRow } from "@/components/ui/list-row";
import { LoadingWords } from "@/components/ui/loading";
import { MiddleTruncate } from "@/components/ui/middle-truncate";
import { Problem } from "@/components/ui/problem";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Status } from "@/components/ui/status";
import { usePhoneForm } from "@/components/layout/ScreenHeader";
import {
  formatResourceDay,
  readResourceError,
  resourceNameTail,
} from "@/features/resources/presentation";
import type {
  ResourceCollectionRecord,
  ResourceCollectionShareGrantRecord,
  ResourceShareGrantRecord,
  ShareTargetRecord,
} from "../types";

/** Who a share goes to. Ids are what the server needs; the label is what the person picked. */
export type ResourceGrantee = { userId: string; orgId: string; label: string };

export const NO_GRANTEE: ResourceGrantee = { userId: "", orgId: "", label: "" };

export const hasGrantee = (grantee: ResourceGrantee): boolean =>
  grantee.userId.trim().length > 0 || grantee.orgId.trim().length > 0;

/** Every sheet on this screen has the same frame: 20 at the sides, 20 between groups; 16 on a phone. */
export const RESOURCE_SHEET_FRAME = "gap-5 max-md:gap-2";
export const RESOURCE_SHEET_BODY =
  "flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 pb-5 max-md:gap-4 max-md:px-4 max-md:pb-[calc(var(--space-20)+env(safe-area-inset-bottom,0px))]";

/* Grantees are chosen from real people in the organization, or the organization itself, and never typed as
   raw ids: an id that matches nobody is a share that silently reaches no one. */
function ShareTargetPicker({
  idPrefix,
  onSearch,
  grantee,
  onGranteeChange,
  disabled,
}: {
  idPrefix: string;
  onSearch: (query: string) => Promise<ShareTargetRecord[]>;
  grantee: ResourceGrantee;
  onGranteeChange: (grantee: ResourceGrantee) => void;
  disabled?: boolean;
}) {
  const [query, setQuery] = useState("");
  const [targets, setTargets] = useState<ShareTargetRecord[]>([]);
  const [searching, setSearching] = useState(false);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const picked = hasGrantee(grantee);
  useEffect(() => {
    if (picked) {
      return;
    }
    let cancelled = false;
    setSearching(true);
    const handle = window.setTimeout(() => {
      onSearch(query)
        .then((results) => {
          if (!cancelled) {
            setTargets(results);
            setFailed(false);
            setSearching(false);
          }
        })
        .catch(() => {
          if (!cancelled) {
            setTargets([]);
            setFailed(true);
            setSearching(false);
          }
        });
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [attempt, query, onSearch, picked]);

  if (picked) {
    return (
      <div
        className="flex min-h-(--control-lg) items-center justify-between gap-3 rounded-(--corner) bg-sunk py-1 pr-1 pl-3"
        data-testid={`${idPrefix}-picked`}
      >
        <span className="min-w-0 truncate text-action">{grantee.label || "Selected"}</span>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onGranteeChange(NO_GRANTEE)}
          disabled={disabled}
        >
          Change
        </Button>
      </div>
    );
  }
  const trimmedQuery = query.trim();
  return (
    <div className="grid gap-2">
      <Field label="Share with" htmlFor={`${idPrefix}-target`}>
        <SearchField
          id={`${idPrefix}-target`}
          value={query}
          placeholder="Search people in your organization"
          onChange={(event) => setQuery(event.target.value)}
          onClear={() => setQuery("")}
          autoComplete="off"
          disabled={disabled}
        />
      </Field>
      {targets.length > 0 ? (
        // Twelve out on both sides, so the words in a row start under the words above it.
        <div
          role="listbox"
          aria-label="Share targets"
          className="-mx-3 flex max-h-(--frame-list) flex-col overflow-y-auto"
        >
          {targets.map((target) => (
            <ListRow
              key={`${target.kind}:${target.grantee_user_id ?? ""}:${target.grantee_org_id ?? ""}`}
              role="option"
              aria-selected="false"
              data-share-target-kind={target.kind}
              title={target.label}
              onClick={() =>
                onGranteeChange({
                  userId: target.grantee_user_id ?? "",
                  orgId: target.grantee_org_id ?? "",
                  label: target.label,
                })
              }
              disabled={disabled}
            >
              {target.detail}
            </ListRow>
          ))}
        </div>
      ) : searching ? (
        <LoadingWords>Searching</LoadingWords>
      ) : failed ? (
        <DidNotLoad onRetry={() => setAttempt((value) => value + 1)}>
          The list of people didn’t load.
        </DidNotLoad>
      ) : (
        <p className="text-small text-muted-foreground">
          {trimmedQuery
            ? `No one in your organization matches “${trimmedQuery}”.`
            : "No one else is in your organization yet."}
        </p>
      )}
    </div>
  );
}

function SheetProblem({ error }: { error: string | null }) {
  if (!error) {
    return null;
  }
  const { message, details } = readResourceError(error);
  return (
    <Problem title="That didn’t go through." details={details}>
      {message ?? "Check your connection, then try again."}
    </Problem>
  );
}

function AccessList({
  label = "People with access",
  children,
}: {
  label?: string;
  children: ReactNode;
}) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="grid gap-1">
      <h3 id={headingId} className="text-caption font-medium text-muted-foreground">
        {label}
      </h3>
      {children}
    </section>
  );
}

function AccessRow({
  name,
  details,
  status,
  action,
}: {
  name: string;
  details?: string;
  status?: string;
  action?: ReactNode;
}) {
  return (
    <li className="flex min-h-(--control-lg) items-center gap-3 border-b border-line py-2 last:border-0">
      <div className="min-w-0 flex-1">
        <p className="truncate text-action">{name}</p>
        {details ? <p className="truncate text-caption text-muted-foreground">{details}</p> : null}
      </div>
      {status ? <Status>{status}</Status> : null}
      {action}
    </li>
  );
}

function AccessLoading() {
  return (
    <div aria-busy="true" className="grid gap-4 py-3">
      <Skeleton className="h-3.5 w-3/5" />
      <Skeleton className="h-3.5 w-2/5" />
      <LoadingWords>Loading who has access</LoadingWords>
    </div>
  );
}

/* Not an empty list: “Only you” would be a claim nobody checked. */
function DidNotLoad({ children, onRetry }: { children: ReactNode; onRetry: () => void }) {
  return (
    <div role="alert" className="flex min-h-(--control-lg) items-center gap-3 py-1">
      <p className="min-w-0 flex-1 text-body text-ink-secondary">{children}</p>
      <Button type="button" variant="outline" size="sm" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}

/** Who can read it, in words. The server has ids for people and teams, and a made-up one for everyone. */
const describeGrantee = (
  grant: Pick<ResourceShareGrantRecord, "grantee_user_id" | "grantee_org_id">
): string => {
  const user = String(grant.grantee_user_id ?? "").trim();
  if (user === "__public__") {
    return "Anyone on the platform";
  }
  if (user) {
    return user;
  }
  const org = String(grant.grantee_org_id ?? "").trim();
  return org ? `Everyone in ${org}` : "Unknown";
};

/* Access to a folder. Revoking one entry also takes it off every file inside, on the server. */
export function CollectionAccessList({
  collection,
  load,
  revoke,
}: {
  collection: ResourceCollectionRecord;
  load: (collection: ResourceCollectionRecord) => Promise<ResourceCollectionShareGrantRecord[]>;
  revoke?: (
    collection: ResourceCollectionRecord,
    grant: ResourceCollectionShareGrantRecord
  ) => Promise<ResourceCollectionShareGrantRecord>;
}) {
  const [grants, setGrants] = useState<ResourceCollectionShareGrantRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState(false);
  const [revision, setRevision] = useState(0);
  const [revokingId, setRevokingId] = useState("");
  const [revokeError, setRevokeError] = useState<string | null>(null);
  const revokeGrant = async (grant: ResourceCollectionShareGrantRecord): Promise<void> => {
    if (!revoke) {
      return;
    }
    setRevokingId(grant.grant_id);
    setRevokeError(null);
    try {
      await revoke(collection, grant);
      setRevision((value) => value + 1);
    } catch (error) {
      setRevokeError(error instanceof Error ? error.message : "Access wasn’t revoked.");
    } finally {
      setRevokingId("");
    }
  };
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    load(collection)
      .then((records) => {
        if (!cancelled) {
          setLoadError(false);
          setGrants(records.filter((grant) => grant.status === "active"));
          setLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setLoadError(true);
          setGrants([]);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [collection, load, revision]);
  return (
    <AccessList>
      <SheetProblem error={revokeError} />
      {loading && grants.length === 0 ? (
        <AccessLoading />
      ) : loadError ? (
        <DidNotLoad onRetry={() => setRevision((value) => value + 1)}>
          The list of who has access didn’t load.
        </DidNotLoad>
      ) : grants.length === 0 ? (
        <p className="py-2 text-body text-ink-secondary">Only you</p>
      ) : (
        <ul>
          {grants.map((grant) => {
            const name = describeGrantee(grant);
            return (
              <AccessRow
                key={grant.grant_id}
                name={name}
                action={
                  revoke ? (
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      aria-label={`Revoke read access for ${name}`}
                      disabled={revokingId === grant.grant_id}
                      onClick={() => {
                        void revokeGrant(grant);
                      }}
                    >
                      {revokingId === grant.grant_id ? "Revoking…" : "Revoke"}
                    </Button>
                  ) : undefined
                }
              />
            );
          })}
        </ul>
      )}
    </AccessList>
  );
}

const sentence = (value: string): string =>
  value
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^\w/, (first) => first.toUpperCase());

/* Access to one file, with what was revoked, because this list is also the record of who could read it. */
export function ResourceAccessList({
  grants,
  loading,
  failed,
  onRetry,
  revokingById,
  onRevoke,
}: {
  grants: ResourceShareGrantRecord[];
  loading: boolean;
  failed: boolean;
  onRetry: () => void;
  revokingById: Record<string, true>;
  onRevoke?: (grant: ResourceShareGrantRecord) => void;
}) {
  return (
    <AccessList>
      {loading && grants.length === 0 ? (
        <AccessLoading />
      ) : failed ? (
        <DidNotLoad onRetry={onRetry}>The list of who has access didn’t load.</DidNotLoad>
      ) : grants.length === 0 ? (
        <p className="py-2 text-body text-ink-secondary">Only you</p>
      ) : (
        <ul>
          {grants.map((grant) => {
            const name = describeGrantee(grant);
            const status = String(grant.status || "").toLowerCase();
            const revoking = Boolean(revokingById[grant.grant_id]);
            const details = [
              grant.grantee_user_id ? grant.grantee_org_id : "",
              sentence(String(grant.role || "").trim() || "read"),
              formatResourceDay(grant.updated_at || grant.created_at),
            ]
              .filter(Boolean)
              .join(" · ");
            return (
              <AccessRow
                key={grant.grant_id}
                name={name}
                details={details}
                status={sentence(String(grant.status || "Unknown"))}
                action={
                  status === "active" && onRevoke ? (
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      aria-label={`Revoke read access for ${name}`}
                      disabled={revoking}
                      onClick={() => onRevoke(grant)}
                    >
                      {revoking ? "Revoking…" : "Revoke"}
                    </Button>
                  ) : undefined
                }
              />
            );
          })}
        </ul>
      )}
    </AccessList>
  );
}

/** One sheet for a file, several files or a folder: who to add, the button that adds them, who has access. */
export function ResourceShareSheet({
  open,
  onOpenChange,
  subject,
  description,
  idPrefix,
  grantee,
  onGranteeChange,
  onSearchShareTargets,
  submitLabel,
  saving,
  canSubmit,
  onSubmit,
  error,
  onCloseAutoFocus,
  children,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** What is shared: a file or folder name, or “3 items”. */
  subject: string;
  description: string;
  idPrefix: string;
  grantee: ResourceGrantee;
  onGranteeChange: (grantee: ResourceGrantee) => void;
  onSearchShareTargets?: (query: string) => Promise<ShareTargetRecord[]>;
  submitLabel: string;
  saving: boolean;
  canSubmit: boolean;
  onSubmit: () => void;
  error: string | null;
  onCloseAutoFocus?: (event: Event) => void;
  children?: ReactNode;
}) {
  const isPhone = usePhoneForm();
  const submit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    if (canSubmit) {
      onSubmit();
    }
  };
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side={isPhone ? "bottom" : "right"}
        className={RESOURCE_SHEET_FRAME}
        onCloseAutoFocus={onCloseAutoFocus}
      >
        {/* With words under it, the title still sits level with the close button. */}
        <SheetHeader className="py-5 max-md:py-4">
          {/* A name cut in two is one name to a screen reader. */}
          <SheetTitle aria-label={`Share ${subject}`} className="flex min-w-0 gap-1">
            Share
            <MiddleTruncate tail={resourceNameTail(subject)}>{subject}</MiddleTruncate>
          </SheetTitle>
          <SheetDescription className="text-balance">{description}</SheetDescription>
        </SheetHeader>
        <div className={RESOURCE_SHEET_BODY}>
          <form className="grid gap-4" onSubmit={submit}>
            {onSearchShareTargets ? (
              <ShareTargetPicker
                idPrefix={idPrefix}
                onSearch={onSearchShareTargets}
                grantee={grantee}
                onGranteeChange={onGranteeChange}
                disabled={saving}
              />
            ) : (
              <>
                <Field label="Person or user ID" htmlFor={`${idPrefix}-user-id`}>
                  <Input
                    id={`${idPrefix}-user-id`}
                    value={grantee.userId}
                    onChange={(event) => onGranteeChange({ ...grantee, userId: event.target.value })}
                    autoComplete="off"
                    disabled={saving}
                  />
                </Field>
                <Field label="Team or organization ID" htmlFor={`${idPrefix}-org-id`}>
                  <Input
                    id={`${idPrefix}-org-id`}
                    value={grantee.orgId}
                    onChange={(event) => onGranteeChange({ ...grantee, orgId: event.target.value })}
                    autoComplete="off"
                    disabled={saving}
                  />
                </Field>
              </>
            )}
            <Button type="submit" disabled={!canSubmit}>
              {saving ? "Sharing…" : submitLabel}
            </Button>
          </form>
          <SheetProblem error={error} />
          {children}
        </div>
      </SheetContent>
    </Sheet>
  );
}
