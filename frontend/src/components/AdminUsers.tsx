import { Fragment, useId, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Field, SearchField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Stat, Stats } from "@/components/ui/stats";
import { Status, type StatusTone } from "@/components/ui/status";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useActionFocus } from "@/hooks/use-action-focus";
import { formatBytes } from "@/lib/format";
import { errorText, sentenceCase } from "@/lib/words";
import type {
  AdminCreateOrganizationRequest,
  AdminCreateUserRequest,
  AdminOrganization,
  AdminUserListResponse,
  AdminUserStatus,
  AdminUserSummary,
} from "../types";
import {
  AdminCard,
  AdminFacts,
  AdminLoadProblem,
  ConfirmButton,
  NoData,
  OpenRow,
  OpenRowName,
  OpenTable,
  TableSkeleton,
  type AdminActionError,
  type AdminLoadErrors,
  useRowActionFocus,
} from "./AdminParts";
import { formatAdminDateTime, formatCount } from "./admin-format";

export type AdminUsersProps = {
  /** The accounts a search left, and how many there are when that is more than the server sends at once. */
  users: AdminUserSummary[];
  userCount: number;
  /** The same without a search. The figures are about these. */
  everyone: AdminUserListResponse | null;
  organizations: AdminOrganization[];
  loadingUsers: boolean;
  loadingOrganizations: boolean;
  loadErrors: AdminLoadErrors;
  actionError: AdminActionError | null;
  userDeletingById: Record<string, boolean>;
  userUpdatingById: Record<string, boolean>;
  userQuery: string;
  onUserQueryChange: (value: string) => void;
  onRefresh: () => void;
  onCreateOrganization: (payload: AdminCreateOrganizationRequest) => Promise<void> | void;
  onCreateUser: (payload: AdminCreateUserRequest) => Promise<void> | void;
  onDeleteUser: (userId: string) => Promise<void> | void;
  onUpdateUserStatus?: (userId: string, status: AdminUserStatus) => Promise<void> | void;
};

const LOCAL_ORGANIZATION = "local-org";
const ROLES = ["researcher", "admin", "observer", "observed"];

const statusOf = (user: AdminUserSummary): string => String(user.status || "observed").toLowerCase();

/* Only someone who is waiting needs an admin. The rest is how things are. */
const USER_STATUS: Record<string, { tone: StatusTone; words: string }> = {
  pending: { tone: "warn", words: "Waiting" },
  disabled: { tone: "quiet", words: "Deactivated" },
};
const userStatus = (user: AdminUserSummary) =>
  USER_STATUS[statusOf(user)] ?? { tone: "quiet" as const, words: sentenceCase(statusOf(user)) };

const countUsers = (users: AdminUserSummary[]) => ({
  active: users.filter((user) => ["active", "observed"].includes(statusOf(user))).length,
  admins: users.filter((user) => String(user.role).toLowerCase() === "admin").length,
  pending: users.filter((user) => statusOf(user) === "pending").length,
});

/** The organizations an account can belong to. This computer's own one is always there. */
const listOrganizations = (organizations: AdminOrganization[]): AdminOrganization[] => {
  const known = new Map(
    organizations.filter((org) => org.org_id.trim()).map((org) => [org.org_id.trim(), org])
  );
  return known.has(LOCAL_ORGANIZATION)
    ? [...known.values()]
    : [
        {
          org_id: LOCAL_ORGANIZATION,
          name: "Local Organization",
          status: "active",
          created_at: "",
          updated_at: "",
          metadata: {},
        },
        ...known.values(),
      ];
};

/** Two organizations can carry one name; then the id tells them apart. */
const optionName = (org: AdminOrganization, all: AdminOrganization[]): string => {
  const shared = all.some((other) => other !== org && other.name === org.name);
  return shared || !org.name ? [org.name, org.org_id].filter(Boolean).join(", ") : org.name;
};

/** A button that opens a short form. The form keeps what was typed until it has been saved. */
function FormDialog({
  opener,
  title,
  description,
  submitLabel,
  failure,
  onSubmit,
  children,
}: {
  opener: string;
  title: string;
  description: string;
  submitLabel: string;
  /** The heading over what the server said when it refused. */
  failure: string;
  /** Resolves to false when the form itself isn't ready. */
  onSubmit: () => Promise<boolean>;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const startedBy = useActionFocus(saving);

  const submit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (saving) {
      return;
    }
    startedBy();
    setRefusal(null);
    setSaving(true);
    try {
      if (await onSubmit()) {
        setOpen(false);
      }
    } catch (error) {
      setRefusal(errorText(error));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        // Closed while it saves, it would swallow the server's refusal.
        if (saving) {
          return;
        }
        setOpen(next);
        setRefusal(null);
      }}
    >
      <DialogTrigger asChild>
        <Button type="button" variant="outline">
          {opener}
        </Button>
      </DialogTrigger>
      <DialogContent showCloseButton={!saving}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        <form className="grid gap-4" noValidate onSubmit={(event) => void submit(event)}>
          {children}
          {refusal ? <Problem title={failure} details={refusal} /> : null}
          <DialogFooter>
            <DialogClose asChild>
              <Button type="button" variant="ghost" disabled={saving}>
                Cancel
              </Button>
            </DialogClose>
            <Button type="submit" disabled={saving}>
              {saving ? "Adding…" : submitLabel}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function AddUser({
  organizations,
  onCreateUser,
}: {
  organizations: AdminOrganization[];
  onCreateUser: AdminUsersProps["onCreateUser"];
}) {
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [role, setRole] = useState("researcher");
  const [organization, setOrganization] = useState(LOCAL_ORGANIZATION);
  const [emailError, setEmailError] = useState<string | null>(null);
  const emailRef = useRef<HTMLInputElement>(null);

  const submit = async (): Promise<boolean> => {
    if (!email.trim()) {
      setEmailError("Enter an email address");
      emailRef.current?.focus();
      return false;
    }
    if (!emailRef.current?.validity.valid) {
      setEmailError("Enter a full email address, such as name@institution.edu");
      emailRef.current?.focus();
      return false;
    }
    await onCreateUser({
      email: email.trim(),
      display_name: name.trim(),
      role,
      org_id: organization,
    });
    setEmail("");
    setName("");
    setRole("researcher");
    setOrganization(LOCAL_ORGANIZATION);
    return true;
  };

  return (
    <FormDialog
      opener="Add user"
      title="Add a user"
      description="The account is ready when they first sign in with this email."
      submitLabel="Add user"
      failure="Ultra couldn’t add this user"
      onSubmit={submit}
    >
      <Field label="Email" htmlFor="admin-new-user-email" error={emailError}>
        <Input
          ref={emailRef}
          id="admin-new-user-email"
          type="email"
          value={email}
          onChange={(event) => {
            setEmail(event.target.value);
            setEmailError(null);
          }}
          placeholder="name@institution.edu"
          aria-label="New user email"
          aria-invalid={emailError ? true : undefined}
          aria-describedby={emailError ? "admin-new-user-email-note" : undefined}
        />
      </Field>
      <Field label="Name" htmlFor="admin-new-user-name">
        <Input
          id="admin-new-user-name"
          value={name}
          onChange={(event) => setName(event.target.value)}
          aria-label="New user display name"
        />
      </Field>
      <div className="grid gap-4 md:grid-cols-2">
        <Field label="Role" htmlFor="admin-new-user-role">
          <Select value={role} onValueChange={setRole}>
            <SelectTrigger id="admin-new-user-role" aria-label="New user role" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {ROLES.map((value) => (
                <SelectItem key={value} value={value}>
                  {sentenceCase(value)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field label="Organization" htmlFor="admin-new-user-org" className="min-w-0">
          <Select value={organization} onValueChange={setOrganization}>
            <SelectTrigger id="admin-new-user-org" aria-label="New user org" className="w-full min-w-0">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {organizations.map((org) => (
                <SelectItem key={org.org_id} value={org.org_id}>
                  {optionName(org, organizations)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
      </div>
    </FormDialog>
  );
}

function AddOrganization({ onCreateOrganization }: Pick<AdminUsersProps, "onCreateOrganization">) {
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [nameError, setNameError] = useState<string | null>(null);
  const nameRef = useRef<HTMLInputElement>(null);

  const submit = async (): Promise<boolean> => {
    if (!name.trim() && !id.trim()) {
      setNameError("Enter a name or an id");
      nameRef.current?.focus();
      return false;
    }
    await onCreateOrganization({ org_id: id.trim(), name: name.trim(), status: "active" });
    setName("");
    setId("");
    return true;
  };

  return (
    <FormDialog
      opener="Add organization"
      title="Add an organization"
      description="Use the id it has in WorkOS, so the people in it get the right role."
      submitLabel="Add organization"
      failure="Ultra couldn’t add this organization"
      onSubmit={submit}
    >
      <Field label="Name" htmlFor="admin-new-org-name" error={nameError}>
        <Input
          ref={nameRef}
          id="admin-new-org-name"
          value={name}
          onChange={(event) => {
            setName(event.target.value);
            setNameError(null);
          }}
          aria-label="New org name"
          aria-invalid={nameError ? true : undefined}
          aria-describedby={nameError ? "admin-new-org-name-note" : undefined}
        />
      </Field>
      <Field label="Organization id" htmlFor="admin-new-org-id">
        <Input
          id="admin-new-org-id"
          value={id}
          onChange={(event) => {
            setId(event.target.value);
            setNameError(null);
          }}
          aria-label="New org id"
        />
      </Field>
    </FormDialog>
  );
}

type UserActions = Pick<AdminUsersProps, "onDeleteUser" | "onUpdateUserStatus"> & {
  deleting: boolean;
  updating: boolean;
};

/** Someone who is waiting gets their two answers in the row, without opening it. */
function ReviewActions({
  user,
  updating,
  onUpdateUserStatus,
}: {
  user: AdminUserSummary;
  updating: boolean;
  onUpdateUserStatus: NonNullable<AdminUsersProps["onUpdateUserStatus"]>;
}) {
  const answer = (status: AdminUserStatus) => void onUpdateUserStatus(user.user_id, status);
  return (
    <div className="flex gap-2 pb-3 pl-6" onClick={(event) => event.stopPropagation()}>
      <Button
        type="button"
        variant="outline"
        size="sm"
        aria-label={`Approve user ${user.user_id}`}
        disabled={updating}
        onClick={() => answer("active")}
      >
        {updating ? "Updating…" : "Approve"}
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        aria-label={`Reject user ${user.user_id}`}
        disabled={updating}
        onClick={() => answer("rejected")}
      >
        Reject
      </Button>
    </div>
  );
}

function UserDetail({
  user,
  organization,
  deleting,
  updating,
  onDeleteUser,
  onUpdateUserStatus,
}: { user: AdminUserSummary; organization: string } & UserActions) {
  const status = statusOf(user);
  const canReturn = status === "disabled" || status === "rejected";
  return (
    <div className="grid gap-4 pt-1 pb-4 @2xl:pl-6">
      <AdminFacts
        facts={[
          { label: "Account id", value: user.user_id, code: true, className: "col-span-2" },
          { label: "Role", value: sentenceCase(user.role || "observed"), className: "@2xl:hidden" },
          { label: "Organization", value: organization },
          { label: "Last active", value: formatAdminDateTime(user.last_activity_at), className: "@2xl:hidden" },
          { label: "Conversations", value: formatCount(user.conversations) },
          { label: "Messages", value: formatCount(user.messages) },
          {
            label: "Runs",
            value:
              user.runs_failed > 0
                ? `${formatCount(user.runs_total)} · ${formatCount(user.runs_failed)} failed`
                : formatCount(user.runs_total),
          },
          {
            label: "Uploads",
            value:
              user.uploads > 0
                ? `${formatCount(user.uploads)} · ${formatBytes(user.storage_bytes)}`
                : formatCount(user.uploads),
          },
        ]}
      />
      {canReturn && onUpdateUserStatus ? (
        <Button
          type="button"
          variant="outline"
          className="justify-self-start"
          aria-label={`Re-enable user ${user.user_id}`}
          disabled={updating}
          onClick={() => void onUpdateUserStatus(user.user_id, "active")}
        >
          {updating ? "Updating…" : "Re-enable"}
        </Button>
      ) : null}
      {status !== "pending" && !canReturn ? (
        <ConfirmButton
          variant="outline"
          className="justify-self-start"
          aria-label={`Deactivate user ${user.user_id}`}
          disabled={deleting || updating}
          question={`Deactivate ${user.display_name || user.user_id}?`}
          consequence="They can’t use Ultra until you re-enable the account. Their chats and files stay."
          confirmLabel="Deactivate"
          onConfirm={() => void onDeleteUser(user.user_id)}
        >
          {deleting ? "Deactivating…" : "Deactivate"}
        </ConfirmButton>
      ) : null}
    </div>
  );
}

function UsersTable({
  users,
  nameOfOrganization,
  actionError,
  userDeletingById,
  userUpdatingById,
  onDeleteUser,
  onUpdateUserStatus,
}: { users: AdminUserSummary[]; nameOfOrganization: (id: string | null | undefined) => string } & Pick<
  AdminUsersProps,
  "actionError" | "userDeletingById" | "userUpdatingById" | "onDeleteUser" | "onUpdateUserStatus"
>) {
  const detailId = useId();
  const [openUserId, setOpenUserId] = useState<string | null>(null);
  const startedOn = useRowActionFocus([userUpdatingById, userDeletingById]);
  const deleteUser: UserActions["onDeleteUser"] = (userId) => {
    startedOn(userId);
    return onDeleteUser(userId);
  };
  const updateUserStatus: UserActions["onUpdateUserStatus"] =
    onUpdateUserStatus &&
    ((userId, status) => {
      startedOn(userId);
      return onUpdateUserStatus(userId, status);
    });
  // Whoever is waiting for an answer comes first.
  const rows = useMemo(
    () => [...users].sort((a, b) => Number(statusOf(b) === "pending") - Number(statusOf(a) === "pending")),
    [users]
  );
  return (
    <OpenTable>
      <TableHeader>
        <TableRow>
          <TableHead>User</TableHead>
          <TableHead>Status</TableHead>
          <TableHead className="@max-2xl:hidden">Role</TableHead>
          <TableHead className="@max-2xl:hidden">Organization</TableHead>
          <TableHead className="@max-2xl:hidden">Last active</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((user) => {
          const open = openUserId === user.user_id;
          const status = userStatus(user);
          const updating = Boolean(userUpdatingById[user.user_id]);
          const organization = nameOfOrganization(user.org_id);
          const problem = actionError?.subject === user.user_id ? actionError : null;
          return (
            <Fragment key={user.user_id}>
              <OpenRow
                data-row={user.user_id}
                open={open}
                onToggle={() => setOpenUserId(open ? null : user.user_id)}
              >
                <TableCell className="w-full">
                  <OpenRowName open={open} controls={detailId} name={user.display_name || user.user_id}>
                    <span className="text-caption font-normal text-muted-foreground group-hover/open:text-ink-secondary [overflow-wrap:anywhere]">
                      {user.email || "No email"}
                    </span>
                  </OpenRowName>
                  {statusOf(user) === "pending" && updateUserStatus ? (
                    <ReviewActions user={user} updating={updating} onUpdateUserStatus={updateUserStatus} />
                  ) : null}
                  {problem ? <Problem className="mb-3 ml-6" title={problem.title} details={problem.detail} /> : null}
                </TableCell>
                <TableCell>
                  <Status tone={status.tone}>{status.words}</Status>
                </TableCell>
                <TableCell className="text-ink-secondary @max-2xl:hidden">
                  {sentenceCase(user.role || "observed")}
                </TableCell>
                <TableCell className="max-w-48 truncate text-ink-secondary @max-2xl:hidden">
                  {organization}
                </TableCell>
                <TableCell className="whitespace-nowrap text-ink-secondary @max-2xl:hidden">
                  {formatAdminDateTime(user.last_activity_at)}
                </TableCell>
              </OpenRow>
              {open ? (
                <TableRow id={detailId}>
                  <TableCell colSpan={5} className="align-top">
                    <UserDetail
                      user={user}
                      organization={organization}
                      deleting={Boolean(userDeletingById[user.user_id])}
                      updating={updating}
                      onDeleteUser={deleteUser}
                      onUpdateUserStatus={updateUserStatus}
                    />
                  </TableCell>
                </TableRow>
              ) : null}
            </Fragment>
          );
        })}
      </TableBody>
    </OpenTable>
  );
}

export function AdminUsers(props: AdminUsersProps) {
  const {
    users,
    userCount,
    everyone,
    loadingUsers,
    loadingOrganizations,
    loadErrors,
    userQuery,
    onUserQueryChange,
    onRefresh,
  } = props;
  const organizations = useMemo(() => listOrganizations(props.organizations), [props.organizations]);
  const nameOfOrganization = (id: string | null | undefined): string => {
    const key = id || LOCAL_ORGANIZATION;
    return organizations.find((org) => org.org_id === key)?.name || key;
  };

  const searching = userQuery.trim().length > 0;
  // The server counts every account but sends no more than so many of them, and only those can be told apart.
  const counts = useMemo(() => everyone && countUsers(everyone.users), [everyone]);
  const countedAmong =
    everyone && everyone.count > everyone.users.length
      ? `Among the first ${formatCount(everyone.users.length)}`
      : null;

  // When nothing arrived there is one problem, not one for each card.
  if (
    !everyone &&
    !searching &&
    !loadingUsers &&
    !loadingOrganizations &&
    loadErrors.users &&
    loadErrors.organizations
  ) {
    return (
      <Card>
        <CardContent>
          <AdminLoadProblem title="Ultra couldn’t load Users" details={loadErrors.users} onRetry={onRefresh} />
        </CardContent>
      </Card>
    );
  }

  return (
    <>
      {everyone && counts && everyone.count > 0 ? (
        <Stats className="grid-cols-2 @2xl:grid-cols-4">
          <Stat label="Users" value={formatCount(everyone.count)} />
          <Stat label="Active" value={formatCount(counts.active)}>
            {countedAmong}
          </Stat>
          <Stat label="Admins" value={formatCount(counts.admins)}>
            {countedAmong}
          </Stat>
          <Stat label="Waiting for review" value={formatCount(counts.pending)}>
            {countedAmong}
          </Stat>
        </Stats>
      ) : null}

      <AdminCard
        title="Users"
        note="WorkOS signs people in. Here you choose who can use Ultra, and as what."
        action={<AddUser organizations={organizations} onCreateUser={props.onCreateUser} />}
      >
        <SearchField
          value={userQuery}
          onChange={(event) => onUserQueryChange(event.target.value)}
          onClear={() => onUserQueryChange("")}
          placeholder="Search users"
          aria-label="Search users by name, email, role or organization"
          className="mb-2"
        />
        {users.length > 0 ? (
          <>
            {loadErrors.users ? (
              <AdminLoadProblem
                stale
                title="Ultra couldn’t load the users"
                details={loadErrors.users}
                onRetry={onRefresh}
              />
            ) : null}
            <UsersTable
              users={users}
              nameOfOrganization={nameOfOrganization}
              actionError={props.actionError}
              userDeletingById={props.userDeletingById}
              userUpdatingById={props.userUpdatingById}
              onDeleteUser={props.onDeleteUser}
              onUpdateUserStatus={props.onUpdateUserStatus}
            />
            {userCount > users.length ? (
              <p className="mt-3 pl-3 text-small text-muted-foreground">
                {`${formatCount(users.length)} of ${formatCount(userCount)} users, the ones with the most runs. Search to find the others.`}
              </p>
            ) : null}
          </>
        ) : loadingUsers ? (
          <Loading label="Loading users">
            <TableSkeleton />
          </Loading>
        ) : loadErrors.users ? (
          <AdminLoadProblem
            className="pt-2"
            title="Ultra couldn’t load the users"
            details={loadErrors.users}
            onRetry={onRefresh}
          />
        ) : (
          <NoData className="h-24">{searching ? "No users match this search" : "No users yet"}</NoData>
        )}
      </AdminCard>

      <AdminCard
        title="Organizations"
        note="Each user belongs to one."
        action={<AddOrganization onCreateOrganization={props.onCreateOrganization} />}
      >
        {loadErrors.organizations && !loadingOrganizations ? (
          <AdminLoadProblem
            title="Ultra couldn’t load the organizations"
            details={loadErrors.organizations}
            onRetry={onRefresh}
          />
        ) : loadingOrganizations && props.organizations.length === 0 ? (
          <TableSkeleton rows={2} />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Organization</TableHead>
                <TableHead numeric>Uploads</TableHead>
                <TableHead numeric>Stored</TableHead>
                <TableHead className="pl-6 @max-2xl:hidden">Status</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {organizations.map((org) => (
                <TableRow key={org.org_id}>
                  <TableCell className="w-full py-2">
                    <span className="block text-action [overflow-wrap:anywhere]">{org.name || org.org_id}</span>
                    <span className="block font-mono text-code text-muted-foreground [overflow-wrap:anywhere]">
                      {org.org_id}
                    </span>
                    {/* Without room for the column, only what isn't as usual is worth a line. */}
                    {(org.status || "active") === "active" ? null : (
                      <Status tone="quiet" className="@2xl:hidden">
                        {sentenceCase(org.status ?? "")}
                      </Status>
                    )}
                  </TableCell>
                  <TableCell numeric>{formatCount(org.uploads)}</TableCell>
                  <TableCell numeric className="whitespace-nowrap">
                    {formatBytes(org.storage_bytes ?? 0)}
                  </TableCell>
                  <TableCell className="pl-6 @max-2xl:hidden">
                    <Status tone="quiet">{sentenceCase(org.status || "active")}</Status>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </AdminCard>
    </>
  );
}
