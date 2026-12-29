import {
  useEffect,
  useRef,
  useState,
  type ComponentProps,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  Activity,
  Database,
  IdCard,
  Info,
  Settings,
  UserRound,
} from "lucide-react";

import { usePhoneForm } from "@/components/layout/ScreenHeader";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Loading } from "@/components/ui/loading";
import { Problem } from "@/components/ui/problem";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import {
  getAccountDisplayName,
  getAccountInitials,
  getAccountSubtitle,
  type AuthMode,
} from "@/features/auth/accountIdentity";
import type { BisqueNavLinks } from "@/features/auth/bisqueNavigation";
import { DEFAULT_BISQUE_BROWSER_URL } from "@/lib/config";
import { cn } from "@/lib/utils";
import type {
  CurrentUserProfile,
  CurrentUserResponse,
  TokenUsageResponse,
} from "@/types";
import { UserTokenUsagePanel } from "./UserTokenUsagePanel";

type ThemePreference = "system" | "light" | "dark";
export type SettingsTab =
  | "general"
  | "profile"
  | "usage"
  | "account"
  | "bisque"
  | "about";

type LinkBisqueAccountPayload = {
  username: string;
  password: string;
};

export type AppSettingsDialogProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialTab?: SettingsTab;
  authUser: string | null;
  authMode: AuthMode | null;
  authIsAdmin: boolean;
  bisqueCredentialsLinked: boolean;
  /** An unlink that outlived the dialog that asked for it. */
  bisqueUnlinkPending?: boolean;
  themePreference: ThemePreference;
  bisqueNavLinks: BisqueNavLinks | null;
  onThemePreferenceChange: (value: ThemePreference) => void;
  onOpenAdmin: () => void;
  onLogout: () => Promise<void>;
  onUnlinkBisqueAccount: () => Promise<void>;
  onLinkBisqueAccount: (payload: LinkBisqueAccountPayload) => Promise<{
    /** Null when the account was linked but its images could not be counted. */
    imageCount: number | null;
  }>;
  loadProfile?: () => Promise<CurrentUserResponse>;
  saveProfile?: (profile: CurrentUserProfile) => Promise<CurrentUserResponse>;
  loadTokenUsage?: (days: number) => Promise<TokenUsageResponse>;
  formatError: (error: unknown) => string;
};

type ProfileFormState = {
  displayName: string;
  title: string;
  institution: string;
  researchInterests: string;
  bio: string;
};

const EMPTY_PROFILE_FORM: ProfileFormState = {
  displayName: "",
  title: "",
  institution: "",
  researchInterests: "",
  bio: "",
};

const profileFormFromResponse = (response: CurrentUserResponse): ProfileFormState => ({
  displayName: response.profile.display_name ?? response.user.display_name ?? "",
  title: response.profile.title ?? "",
  institution: response.profile.institution ?? "",
  researchInterests: response.profile.research_interests ?? "",
  bio: response.profile.bio ?? "",
});

const THEME_OPTIONS: { value: ThemePreference; label: string }[] = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

/** One page of settings: its name on the line of the close button, then its rows. The name stays put while
    the rows scroll, so nothing runs under that button. On a phone the open tab is the name. */
function SettingsPage({
  value,
  heading,
  children,
}: {
  value: SettingsTab;
  heading: string;
  children: ReactNode;
}) {
  return (
    <TabsContent value={value} className="px-6 pb-5 max-md:px-4">
      <h2 className="sticky top-0 z-1 flex h-16 items-center border-b bg-raised text-heading max-md:sr-only">
        {heading}
      </h2>
      {children}
    </TabsContent>
  );
}

function SettingRow({
  name,
  note,
  lead,
  stack = false,
  children,
}: {
  name: ReactNode;
  note?: ReactNode;
  /** A picture before the name. */
  lead?: ReactNode;
  /** On a phone the control takes a line of its own, as wide as the row. */
  stack?: boolean;
  children?: ReactNode;
}) {
  return (
    <div
      data-slot="setting-row"
      className={cn(
        "flex items-center justify-between gap-x-6 gap-y-3 border-t py-4 first-of-type:border-t-0",
        stack && "max-md:flex-col max-md:items-stretch"
      )}
    >
      <div className="flex min-w-0 items-center gap-3">
        {lead}
        <div className="min-w-0 [overflow-wrap:anywhere]">
          <p className="text-action">{name}</p>
          {note ? <p className="mt-0.5 text-small text-muted-foreground">{note}</p> : null}
        </div>
      </div>
      {children ? <div className="flex shrink-0 items-center gap-2">{children}</div> : null}
    </div>
  );
}

const ProfileShape = () => (
  <Loading label="Loading your profile…" className="gap-4 pt-4">
    <div className="grid grid-cols-2 gap-4 max-md:grid-cols-1">
      <Skeleton className="h-(--control)" />
      <Skeleton className="h-(--control)" />
    </div>
    <Skeleton className="h-(--control)" />
    <Skeleton className="h-20" />
    <Skeleton className="h-24" />
  </Loading>
);

/** The page names. On a phone they are a strip that can run past the edge, so the open one is kept in view. */
function SettingsPageList(props: ComponentProps<typeof TabsList>) {
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const list = listRef.current;
    if (!list) {
      return;
    }
    const keepOpenPageVisible = (): void => {
      const tab = list
        .querySelector('[role="tab"][aria-selected="true"]')
        ?.getBoundingClientRect();
      if (!tab) {
        return;
      }
      const strip = list.getBoundingClientRect();
      // The strip hangs out to the left of its column, and the dialog cuts off what hangs out.
      const left = Math.max(strip.left, list.parentElement?.getBoundingClientRect().left ?? 0);
      if (tab.left < left) {
        list.scrollLeft += Math.floor(tab.left - left);
      } else if (tab.right > strip.right) {
        list.scrollLeft += Math.ceil(tab.right - strip.right);
      }
    };

    keepOpenPageVisible();
    // The browser leaves a tab that is partly in view where it is when it takes focus, so the strip
    // follows the choice as well as its own width.
    const selection = new MutationObserver(keepOpenPageVisible);
    selection.observe(list, { subtree: true, attributeFilter: ["aria-selected"] });
    const width = new ResizeObserver(keepOpenPageVisible);
    width.observe(list);
    return () => {
      selection.disconnect();
      width.disconnect();
    };
  }, []);

  return <TabsList ref={listRef} {...props} />;
}

export function AppSettingsDialog({
  open,
  onOpenChange,
  initialTab = "general",
  authUser,
  authMode,
  authIsAdmin,
  bisqueCredentialsLinked,
  bisqueUnlinkPending = false,
  themePreference,
  bisqueNavLinks,
  onThemePreferenceChange,
  onOpenAdmin,
  onLogout,
  onUnlinkBisqueAccount,
  onLinkBisqueAccount,
  loadProfile,
  saveProfile,
  loadTokenUsage,
  formatError,
}: AppSettingsDialogProps) {
  const isPhone = usePhoneForm();
  const accountName = getAccountDisplayName(authUser, authMode);
  const defaultBisqueUsername = authMode === "bisque" ? authUser ?? "" : "";
  const [bisqueUsernameState, setBisqueUsernameState] = useState(() => ({
    key: defaultBisqueUsername,
    value: defaultBisqueUsername,
  }));
  const bisqueUsername =
    bisqueUsernameState.key === defaultBisqueUsername
      ? bisqueUsernameState.value
      : defaultBisqueUsername;
  const setBisqueUsername = (value: string): void => {
    setBisqueUsernameState({ key: defaultBisqueUsername, value });
  };
  const [bisquePassword, setBisquePassword] = useState("");
  const [bisqueLinking, setBisqueLinking] = useState(false);
  const [bisqueUnlinking, setBisqueUnlinking] = useState(false);
  const bisqueUnlinkBusy = bisqueUnlinking || bisqueUnlinkPending;
  const [bisqueProblem, setBisqueProblem] = useState<{
    during: "link" | "unlink";
    message: string;
  } | null>(null);
  /** Undefined until an account is linked here, null when its images could not be counted. */
  const [bisqueImageCount, setBisqueImageCount] = useState<number | null | undefined>();
  const bisqueLinked = Boolean(bisqueCredentialsLinked && authUser);
  const bisqueUsernameRef = useRef<HTMLInputElement>(null);
  const wasBisqueLinkedRef = useRef(bisqueLinked);
  const bisqueRootHref = bisqueNavLinks?.home ?? DEFAULT_BISQUE_BROWSER_URL;

  // Unlinking takes away the button that was pressed. The form that replaces it is the next stop.
  useEffect(() => {
    const wasLinked = wasBisqueLinkedRef.current;
    wasBisqueLinkedRef.current = bisqueLinked;
    if (open && wasLinked && !bisqueLinked) {
      bisqueUsernameRef.current?.focus();
    }
  }, [bisqueLinked, open]);

  const profileEnabled = Boolean(loadProfile && saveProfile);
  const usageEnabled = Boolean(loadTokenUsage);

  const [profileForm, setProfileForm] = useState<ProfileFormState>(EMPTY_PROFILE_FORM);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileLoadError, setProfileLoadError] = useState<string | null>(null);
  const [profileLoadAttempt, setProfileLoadAttempt] = useState(0);
  const [profileSaving, setProfileSaving] = useState(false);
  const [profileSaveError, setProfileSaveError] = useState<string | null>(null);
  const [profileSaved, setProfileSaved] = useState(false);
  const profileActionsRef = useRef<HTMLDivElement>(null);

  // The message stands above the button and pushes it down, and it says to press that button again.
  useEffect(() => {
    if (profileSaveError) {
      profileActionsRef.current?.scrollIntoView({ block: "nearest" });
    }
  }, [profileSaveError]);

  const [tokenUsage, setTokenUsage] = useState<TokenUsageResponse | null>(null);
  const [usageLoading, setUsageLoading] = useState(false);
  const [usageError, setUsageError] = useState<string | null>(null);
  const [usageLoadAttempt, setUsageLoadAttempt] = useState(0);

  useEffect(() => {
    if (!open || !loadProfile) {
      return;
    }
    let cancelled = false;
    void (async () => {
      setProfileLoading(true);
      setProfileLoadError(null);
      try {
        const response = await loadProfile();
        if (!cancelled) {
          setProfileForm(profileFormFromResponse(response));
        }
      } catch (error) {
        if (!cancelled) {
          setProfileLoadError(formatError(error));
        }
      } finally {
        if (!cancelled) {
          setProfileLoading(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [open, loadProfile, formatError, profileLoadAttempt]);

  useEffect(() => {
    if (!open || !loadTokenUsage) {
      return;
    }
    let cancelled = false;
    void (async () => {
      setUsageLoading(true);
      setUsageError(null);
      try {
        const response = await loadTokenUsage(365);
        if (!cancelled) {
          setTokenUsage(response);
        }
      } catch (error) {
        if (!cancelled) {
          setUsageError(formatError(error));
        }
      } finally {
        if (!cancelled) {
          setUsageLoading(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [open, loadTokenUsage, formatError, usageLoadAttempt]);

  const updateProfileField = (field: keyof ProfileFormState, value: string): void => {
    setProfileSaved(false);
    setProfileForm((current) => ({ ...current, [field]: value }));
  };

  const submitProfile = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (!saveProfile || profileSaving) {
      return;
    }
    setProfileSaving(true);
    setProfileSaveError(null);
    try {
      const response = await saveProfile({
        display_name: profileForm.displayName.trim(),
        title: profileForm.title.trim(),
        institution: profileForm.institution.trim(),
        research_interests: profileForm.researchInterests.trim(),
        bio: profileForm.bio.trim(),
      });
      setProfileForm(profileFormFromResponse(response));
      setProfileSaved(true);
    } catch (error) {
      setProfileSaveError(formatError(error));
    } finally {
      setProfileSaving(false);
    }
  };

  const openAdminAndClose = (): void => {
    onOpenChange(false);
    onOpenAdmin();
  };

  const logoutAndClose = (): void => {
    onOpenChange(false);
    void onLogout();
  };

  const submitBisqueLink = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    const username = bisqueUsername.trim();
    if (bisqueLinking || !username || !bisquePassword) {
      return;
    }
    setBisqueLinking(true);
    setBisqueProblem(null);
    try {
      const result = await onLinkBisqueAccount({
        username,
        password: bisquePassword,
      });
      setBisquePassword("");
      setBisqueImageCount(result.imageCount);
    } catch (error) {
      setBisqueProblem({ during: "link", message: formatError(error) });
    } finally {
      setBisqueLinking(false);
    }
  };

  const unlinkBisqueAccount = async (): Promise<void> => {
    if (bisqueUnlinkBusy) {
      return;
    }
    setBisqueUnlinking(true);
    setBisqueProblem(null);
    setBisquePassword("");
    setBisqueImageCount(undefined);
    try {
      await onUnlinkBisqueAccount();
    } catch (error) {
      setBisqueProblem({ during: "unlink", message: formatError(error) });
    } finally {
      setBisqueUnlinking(false);
    }
  };

  const bisqueProblemNote = bisqueProblem ? (
    <Problem
      title={
        bisqueProblem.during === "unlink"
          ? "Couldn’t unlink your BisQue account"
          : "Couldn’t link your BisQue account"
      }
    >
      {bisqueProblem.message}
    </Problem>
  ) : null;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        className="app-settings-dialog block overflow-hidden p-0 max-md:overflow-hidden max-md:p-0"
        aria-describedby={undefined}
        onOpenAutoFocus={(event) => {
          // The dialog itself, so opening it lights nothing. The first Tab goes to the open page's name.
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
      >
        <Tabs
          defaultValue={initialTab}
          orientation={isPhone ? "horizontal" : "vertical"}
          className="flex h-full min-h-0 max-md:flex-col"
        >
          <div className="flex shrink-0 flex-col md:w-56 md:border-r md:bg-sidebar md:px-2">
            <DialogTitle className="flex h-16 shrink-0 items-center px-3 max-md:h-14 max-md:px-4">
              Settings
            </DialogTitle>
            <SettingsPageList
              variant={isPhone ? "line" : "rows"}
              className="max-md:px-4"
              aria-label="Settings pages"
            >
              <TabsTrigger value="general">
                {isPhone ? null : <Settings aria-hidden="true" />}
                General
              </TabsTrigger>
              {profileEnabled ? (
                <TabsTrigger value="profile">
                  {isPhone ? null : <IdCard aria-hidden="true" />}
                  Profile
                </TabsTrigger>
              ) : null}
              {usageEnabled ? (
                <TabsTrigger value="usage">
                  {isPhone ? null : <Activity aria-hidden="true" />}
                  Usage
                </TabsTrigger>
              ) : null}
              <TabsTrigger value="account">
                {isPhone ? null : <UserRound aria-hidden="true" />}
                Account
              </TabsTrigger>
              <TabsTrigger value="bisque">
                {isPhone ? null : <Database aria-hidden="true" />}
                BisQue
              </TabsTrigger>
              <TabsTrigger value="about">
                {isPhone ? null : <Info aria-hidden="true" />}
                About
              </TabsTrigger>
            </SettingsPageList>
          </div>

          <div className="isolate min-h-0 min-w-0 flex-1 overflow-y-auto overscroll-contain pb-[env(safe-area-inset-bottom,0px)]">
            <SettingsPage value="general" heading="General">
              <SettingRow name="Appearance" note="System follows this device." stack>
                <ToggleGroup
                  type="single"
                  value={themePreference}
                  onValueChange={(value) => {
                    if (value) {
                      onThemePreferenceChange(value as ThemePreference);
                    }
                  }}
                  aria-label="Appearance"
                  className="max-md:w-full"
                >
                  {THEME_OPTIONS.map((option) => (
                    <ToggleGroupItem
                      key={option.value}
                      value={option.value}
                      className="max-md:flex-1"
                    >
                      {option.label}
                    </ToggleGroupItem>
                  ))}
                </ToggleGroup>
              </SettingRow>
            </SettingsPage>

            {profileEnabled ? (
              <SettingsPage value="profile" heading="Profile">
                {profileLoading ? (
                  <ProfileShape />
                ) : profileLoadError ? (
                  <Problem
                    className="pt-4"
                    title="Couldn’t load your profile"
                    details={profileLoadError}
                    actions={
                      <Button
                        type="button"
                        variant="outline"
                        onClick={() => setProfileLoadAttempt((attempt) => attempt + 1)}
                      >
                        Try again
                      </Button>
                    }
                  />
                ) : (
                  <form className="grid gap-4 pt-4" onSubmit={submitProfile}>
                    <p className="text-ink-secondary">
                      Ultra reads this to fit its answers to your work. Other people never see it.
                    </p>
                    <div className="grid grid-cols-2 gap-4 max-md:grid-cols-1">
                      <Field label="Display name" htmlFor="settings-profile-name">
                        <Input
                          id="settings-profile-name"
                          value={profileForm.displayName}
                          onChange={(event) =>
                            updateProfileField("displayName", event.target.value)
                          }
                          placeholder="What Ultra should call you"
                          readOnly={profileSaving}
                        />
                      </Field>
                      <Field label="Title or role" htmlFor="settings-profile-title">
                        <Input
                          id="settings-profile-title"
                          value={profileForm.title}
                          onChange={(event) => updateProfileField("title", event.target.value)}
                          placeholder="PhD candidate, PI"
                          readOnly={profileSaving}
                        />
                      </Field>
                    </div>
                    <Field label="Institution" htmlFor="settings-profile-institution">
                      <Input
                        id="settings-profile-institution"
                        value={profileForm.institution}
                        onChange={(event) =>
                          updateProfileField("institution", event.target.value)
                        }
                        placeholder="Your lab, department or company"
                        readOnly={profileSaving}
                      />
                    </Field>
                    <Field label="Research interests" htmlFor="settings-profile-interests">
                      <Textarea
                        id="settings-profile-interests"
                        value={profileForm.researchInterests}
                        onChange={(event) =>
                          updateProfileField("researchInterests", event.target.value)
                        }
                        placeholder="Areas, methods, organisms or imaging modalities"
                        rows={2}
                        readOnly={profileSaving}
                      />
                    </Field>
                    <Field label="About you" htmlFor="settings-profile-bio">
                      <Textarea
                        id="settings-profile-bio"
                        value={profileForm.bio}
                        onChange={(event) => updateProfileField("bio", event.target.value)}
                        placeholder="Your background, and what you are working toward"
                        rows={4}
                        readOnly={profileSaving}
                      />
                    </Field>
                    {profileSaveError ? (
                      <Problem title="Couldn’t save your profile" details={profileSaveError}>
                        What you typed is still here. Save it again.
                      </Problem>
                    ) : null}
                    <div ref={profileActionsRef} className="flex scroll-mb-5 justify-end">
                      <Button
                        type="submit"
                        className="max-md:w-full"
                        aria-disabled={profileSaving || undefined}
                      >
                        {profileSaving ? "Saving…" : profileSaved ? "Saved" : "Save profile"}
                      </Button>
                      <span role="status" className="sr-only">
                        {profileSaved ? "Profile saved" : ""}
                      </span>
                    </div>
                  </form>
                )}
              </SettingsPage>
            ) : null}

            {usageEnabled ? (
              <TabsContent value="usage" className="px-6 pt-5 pb-6 max-md:px-4">
                <UserTokenUsagePanel
                  tokenUsage={tokenUsage}
                  loading={usageLoading}
                  error={usageError}
                  onRetry={() => setUsageLoadAttempt((attempt) => attempt + 1)}
                  density="compact"
                />
              </TabsContent>
            ) : null}

            <SettingsPage value="account" heading="Account">
              <SettingRow
                name={accountName}
                note={getAccountSubtitle(authMode, authIsAdmin)}
                lead={
                  <Avatar size="lg" className="app-settings-account-avatar">
                    <AvatarFallback className="text-small font-semibold">
                      {getAccountInitials(accountName)}
                    </AvatarFallback>
                  </Avatar>
                }
              >
                <Button type="button" variant="outline" onClick={logoutAndClose}>
                  Sign out
                </Button>
              </SettingRow>
              {authIsAdmin ? (
                <SettingRow name="Admin" note="Users, runs and issues.">
                  <Button type="button" variant="outline" onClick={openAdminAndClose}>
                    Open Admin
                  </Button>
                </SettingRow>
              ) : null}
            </SettingsPage>

            <SettingsPage value="bisque" heading="BisQue">
              {bisqueLinked ? (
                <>
                  <SettingRow
                    name="BisQue account linked"
                    note={`Signed in as ${authUser ?? ""}.${
                      bisqueImageCount === undefined
                        ? ""
                        : bisqueImageCount === null
                          ? " Its images couldn’t be counted."
                          : ` ${bisqueImageCount.toLocaleString()} ${
                              bisqueImageCount === 1 ? "image" : "images"
                            }.`
                    }`}
                    stack
                  >
                    <Button asChild variant="outline" className="max-md:flex-1">
                      <a href={bisqueRootHref} target="_blank" rel="noreferrer">
                        Open BisQue
                      </a>
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      className="max-md:flex-1"
                      aria-disabled={bisqueUnlinkBusy || undefined}
                      onClick={() => {
                        void unlinkBisqueAccount();
                      }}
                    >
                      {bisqueUnlinkBusy ? "Unlinking…" : "Unlink account"}
                    </Button>
                  </SettingRow>
                  {bisqueProblemNote}
                </>
              ) : (
                <form className="grid gap-4 pt-4" onSubmit={submitBisqueLink}>
                  <p className="text-ink-secondary">
                    Link your account once. Ultra can then search, open and analyze your BisQue
                    images, datasets and tables, and save results back.
                  </p>
                  <div className="grid grid-cols-2 gap-4 max-md:grid-cols-1">
                    <Field label="Username" htmlFor="settings-bisque-username">
                      <Input
                        ref={bisqueUsernameRef}
                        id="settings-bisque-username"
                        value={bisqueUsername}
                        onChange={(event) => setBisqueUsername(event.target.value)}
                        autoComplete="username"
                        readOnly={bisqueLinking}
                        aria-disabled={bisqueLinking || undefined}
                      />
                    </Field>
                    <Field label="Password" htmlFor="settings-bisque-password">
                      <Input
                        id="settings-bisque-password"
                        type="password"
                        value={bisquePassword}
                        onChange={(event) => setBisquePassword(event.target.value)}
                        autoComplete="current-password"
                        readOnly={bisqueLinking}
                        aria-disabled={bisqueLinking || undefined}
                      />
                    </Field>
                  </div>
                  {bisqueProblemNote}
                  <div className="flex justify-end">
                    <Button
                      type="submit"
                      className="max-md:w-full"
                      aria-disabled={
                        bisqueLinking || !bisqueUsername.trim() || !bisquePassword || undefined
                      }
                    >
                      {bisqueLinking ? "Linking…" : "Link account"}
                    </Button>
                  </div>
                </form>
              )}
            </SettingsPage>

            <SettingsPage value="about" heading="About">
              <div className="grid gap-1 py-4">
                <h3 className="text-action">Created within the UCSB Vision Research Lab</h3>
                <p className="text-ink-secondary">
                  BisQue Ultra was created by Amil Khan, a PhD student in the UCSB Vision Research
                  Lab. The lab is led by Professor B.S. Manjunath in the Department of Electrical
                  and Computer Engineering, with research spanning computer vision, image
                  processing, and machine learning applications.
                </p>
              </div>
              <div className="border-t">
                <SettingRow name="Project" note="The source code, and the public website.">
                  <Button asChild variant="outline">
                    <a href="https://github.com/amilworks/ultra" target="_blank" rel="noreferrer">
                      GitHub
                    </a>
                  </Button>
                  <Button asChild variant="outline">
                    <a
                      href="https://amilworks.github.io/ultra_website/"
                      target="_blank"
                      rel="noreferrer"
                    >
                      Website
                    </a>
                  </Button>
                </SettingRow>
                <SettingRow name="Contact" note="The creator, and a place to report a problem.">
                  <Button asChild variant="outline">
                    <a href="https://github.com/amilworks" target="_blank" rel="noreferrer">
                      Creator
                    </a>
                  </Button>
                  <Button asChild variant="outline">
                    <a
                      href="https://github.com/amilworks/ultra/issues"
                      target="_blank"
                      rel="noreferrer"
                    >
                      Issues
                    </a>
                  </Button>
                </SettingRow>
                <SettingRow name="Open source" note="The packages and fonts that Ultra is made with.">
                  <Button asChild variant="outline">
                    <a href="/licenses.txt" target="_blank" rel="noreferrer">
                      Licenses
                    </a>
                  </Button>
                </SettingRow>
              </div>
            </SettingsPage>
          </div>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
