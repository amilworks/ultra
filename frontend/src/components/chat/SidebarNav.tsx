import { memo, type ReactNode } from "react";

import {
  mobileSidebarCloseProps,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar";
import { Tip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

/** Somewhere the sidebar takes you. The open sidebar and the collapsed rail draw the same list, so neither
    can hold a place, or an order, that the other does not. */
export type SidebarPlace = {
  id: string;
  label: string;
  icon: ReactNode;
  /** The letter after ⌘⇧. App.tsx listens for it; this only names it. */
  shortcutKey?: string;
  active?: boolean;
  disabled?: boolean;
} & (
  | { onSelect?: () => void; href?: undefined }
  /** A page outside Ultra. It opens in a tab of its own. */
  | { href: string; onSelect?: undefined }
);

const shortcutLabel = (key: string): string => `⌘⇧${key.toUpperCase()}`;

function SidebarPlaceButton({ place, compact = false }: { place: SidebarPlace; compact?: boolean }) {
  const { id, label, icon, shortcutKey, active = false, disabled = false, onSelect, href } = place;
  const content = (
    <>
      {icon}
      {compact ? null : (
        <>
          <span className="min-w-0 truncate">{label}</span>
          {shortcutKey ? (
            <kbd
              aria-hidden="true"
              className="ml-auto font-mono text-caption text-ink-secondary opacity-0 transition-opacity group-hover/menu-item:opacity-100 group-has-focus-visible/menu-item:opacity-100 max-md:hidden pointer-coarse:hidden"
            >
              {shortcutLabel(shortcutKey)}
            </kbd>
          ) : null}
        </>
      )}
    </>
  );

  const button = (
    <SidebarMenuButton
      asChild={href !== undefined}
      isActive={active}
      disabled={href === undefined ? disabled : undefined}
      onClick={onSelect}
      className={cn(compact && "w-(--control) justify-center px-0")}
      data-nav={id}
      aria-label={compact ? label : undefined}
      aria-current={active ? "page" : undefined}
      aria-keyshortcuts={
        shortcutKey
          ? `Control+Shift+${shortcutKey.toUpperCase()} Meta+Shift+${shortcutKey.toUpperCase()}`
          : undefined
      }
      {...mobileSidebarCloseProps}
    >
      {href === undefined ? (
        content
      ) : (
        <a href={href} target="_blank" rel="noreferrer">
          {content}
        </a>
      )}
    </SidebarMenuButton>
  );

  return compact ? (
    <Tip side="right" label={label} shortcut={shortcutKey ? shortcutLabel(shortcutKey) : undefined}>
      {button}
    </Tip>
  ) : (
    button
  );
}

export const SidebarPlaces = memo(function SidebarPlaces({ places }: { places: SidebarPlace[] }) {
  return (
    <SidebarMenu>
      {places.map((place) => (
        <SidebarMenuItem key={place.id}>
          <SidebarPlaceButton place={place} />
        </SidebarMenuItem>
      ))}
    </SidebarMenu>
  );
});

/** The same places as icons, for the collapsed rail. Each is named by its tip. */
export function SidebarPlaceIcons({ places }: { places: SidebarPlace[] }) {
  return (
    <SidebarMenu>
      {places.map((place) =>
        place.disabled ? null : (
          <SidebarMenuItem key={place.id}>
            <SidebarPlaceButton place={place} compact />
          </SidebarMenuItem>
        )
      )}
    </SidebarMenu>
  );
}
