import { MeridianSettingsIcon } from "@/components/icons/MeridianIcons";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSegment,
  DropdownMenuSegmentItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  mobileSidebarKeepOpenProps,
  SidebarMenuButton,
  useSidebar,
} from "@/components/ui/sidebar";
import { Tip } from "@/components/ui/tooltip";
import {
  getAccountDisplayName,
  getAccountInitials,
  getAccountSubtitle,
  type AuthMode,
} from "@/features/auth/accountIdentity";
import { Activity, LogOut } from "lucide-react";
import { memo, useRef } from "react";

type ThemePreference = "system" | "light" | "dark";

const THEMES: { value: ThemePreference; label: string }[] = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

type SidebarAccountSettingsButtonProps = {
  authUser: string | null;
  authMode: AuthMode | null;
  authIsAdmin: boolean;
  themePreference: ThemePreference;
  onThemePreferenceChange: (value: ThemePreference) => void;
  onOpenUsage: () => void;
  onOpenSettings: () => void;
  onLogout: () => Promise<void>;
  /** The collapsed rail has room for the avatar alone. */
  compact?: boolean;
};

export const SidebarAccountSettingsButton = memo(function SidebarAccountSettingsButton({
  authUser,
  authMode,
  authIsAdmin,
  themePreference,
  onThemePreferenceChange,
  onOpenUsage,
  onOpenSettings,
  onLogout,
  compact = false,
}: SidebarAccountSettingsButtonProps) {
  const accountName = getAccountDisplayName(authUser, authMode);
  const accountSubtitle = getAccountSubtitle(authMode, authIsAdmin);
  const initials = getAccountInitials(accountName);
  const { setOpenMobile } = useSidebar();
  // Where a choice leads, taken once the menu is gone. The drawer under it is a modal layer too, and two that
  // close in one step leave the page with `pointer-events: none` (Radix hands it back for the last one
  // alone). By then the button has the focus again, so the dialog that opens can give it back.
  const destination = useRef<(() => void) | null>(null);

  const trigger = (
    <DropdownMenuTrigger asChild>
      <SidebarMenuButton
        type="button"
        size="lg"
        className={compact ? "w-(--control) justify-center px-0" : "px-2 [&>svg]:text-muted-foreground"}
        aria-label="Open account menu"
        {...mobileSidebarKeepOpenProps}
      >
        <Avatar className="app-sidebar-account-avatar">
          <AvatarFallback className="text-caption font-semibold">{initials}</AvatarFallback>
        </Avatar>
        {compact ? null : (
          <>
            <span className="flex min-w-0 flex-1 flex-col">
              <span className="app-sidebar-account-name truncate text-small font-medium text-ink-secondary">
                {accountName}
              </span>
              <span className="truncate text-caption text-muted-foreground">{accountSubtitle}</span>
            </span>
            {/* Under the button that folds the sidebar, and under the rows' own menus. */}
            <MeridianSettingsIcon className="mr-0.5 max-md:mr-1.5" />
          </>
        )}
      </SidebarMenuButton>
    </DropdownMenuTrigger>
  );

  return (
    <div
      className="app-sidebar-user-menu shrink-0 px-2 pt-2 pb-[calc(var(--space-4)+env(safe-area-inset-bottom,0px))]"
      data-compact={compact ? "true" : undefined}
    >
      <DropdownMenu>
        {compact ? (
          <Tip side="right" label={accountName}>
            {trigger}
          </Tip>
        ) : (
          trigger
        )}
        <DropdownMenuContent
          side="top"
          align="start"
          className="w-(--radix-dropdown-menu-trigger-width) min-w-60"
          onCloseAutoFocus={() => {
            const open = destination.current;
            destination.current = null;
            if (open) {
              setOpenMobile(false);
              open();
            }
          }}
        >
          <DropdownMenuLabel>Theme</DropdownMenuLabel>
          <DropdownMenuSegment
            aria-label="Theme"
            value={themePreference}
            onValueChange={(value) => onThemePreferenceChange(value as ThemePreference)}
          >
            {THEMES.map(({ value, label }) => (
              <DropdownMenuSegmentItem key={value} value={value}>
                {label}
              </DropdownMenuSegmentItem>
            ))}
          </DropdownMenuSegment>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            onSelect={() => {
              destination.current = onOpenUsage;
            }}
          >
            <Activity aria-hidden="true" />
            <span>Usage</span>
          </DropdownMenuItem>
          <DropdownMenuItem
            onSelect={() => {
              destination.current = onOpenSettings;
            }}
          >
            <MeridianSettingsIcon />
            <span>Settings</span>
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => void onLogout()}>
            <LogOut aria-hidden="true" />
            <span>Sign out</span>
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
});
