import { memo, useState, type ReactNode } from "react";

import { MeridianRecentsIcon } from "@/components/icons/MeridianIcons";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarTrigger,
} from "@/components/ui/sidebar";
import { Tip } from "@/components/ui/tooltip";
import type { HistoryItem } from "@/features/chat/history";
import { HistoryListStatus, type HistoryListState } from "./HistoryListStatus";
import { RunningStatusPill } from "./RunningStatusPill";
import { SidebarPlaceIcons, type SidebarPlace } from "./SidebarNav";

type CollapsedSidebarRailProps = {
  places: SidebarPlace[];
  bisquePlaces: SidebarPlace[];
  recentItems: HistoryItem[];
  recentsState: HistoryListState;
  activeConversationId: string | null;
  onOpenRecent: (conversation: HistoryItem) => void;
  /** The account button, pinned at the foot as it is in the open sidebar. */
  account: ReactNode;
};

/**
 * The sidebar with its words folded away. Every icon keeps the height it has in the open sidebar: a group
 * starts after the same gap plus the line its label takes, and Recents stands where the chats begin.
 */
export const CollapsedSidebarRail = memo(function CollapsedSidebarRail({
  places,
  bisquePlaces,
  recentItems,
  recentsState,
  activeConversationId,
  onOpenRecent,
  account,
}: CollapsedSidebarRailProps) {
  const [recentsOpen, setRecentsOpen] = useState(false);

  return (
    <nav className="app-collapsed-sidebar-rail" aria-label="Collapsed navigation">
      <div className="flex h-(--frame-header) shrink-0 items-center">
        <Tip side="right" label="Expand sidebar" shortcut="⌘B">
          <SidebarTrigger when="collapsed" aria-label="Expand sidebar" />
        </Tip>
      </div>

      <div className="flex min-h-0 w-(--control) flex-1 flex-col overflow-y-auto [scrollbar-width:none]">
        <SidebarPlaceIcons places={places} />
        <div className="mt-12">
          <SidebarPlaceIcons places={bisquePlaces} />
        </div>
        <SidebarMenu className="mt-12">
          <SidebarMenuItem>
            <Popover open={recentsOpen} onOpenChange={setRecentsOpen}>
              <Tip side="right" label="Recents">
                <PopoverTrigger asChild>
                  <SidebarMenuButton className="w-(--control) justify-center px-0" aria-label="Recents">
                    <MeridianRecentsIcon />
                  </SidebarMenuButton>
                </PopoverTrigger>
              </Tip>
              <PopoverContent
                side="right"
                align="start"
                sideOffset={8}
                aria-label="Recents"
                className="flex max-h-(--radix-popover-content-available-height) w-(--frame-list) flex-col p-1"
              >
                <h2 className="shrink-0 px-3 pt-2 pb-1 text-caption font-medium text-muted-foreground">Recents</h2>
                {recentItems.length > 0 ? (
                  <SidebarMenu className="min-h-0 overflow-y-auto">
                    {recentItems.map((conversation) => (
                      <SidebarMenuItem key={conversation.id}>
                        <SidebarMenuButton
                          isActive={conversation.id === activeConversationId}
                          aria-current={conversation.id === activeConversationId ? "page" : undefined}
                          className="text-body"
                          onClick={() => {
                            onOpenRecent(conversation);
                            setRecentsOpen(false);
                          }}
                        >
                          <span className="min-w-0 flex-1 truncate">{conversation.title}</span>
                          {conversation.running ? <RunningStatusPill size="compact" /> : null}
                        </SidebarMenuButton>
                      </SidebarMenuItem>
                    ))}
                  </SidebarMenu>
                ) : null}
                {recentItems.length === 0 || recentsState === "failed" ? (
                  <HistoryListStatus state={recentsState} />
                ) : null}
              </PopoverContent>
            </Popover>
          </SidebarMenuItem>
        </SidebarMenu>
      </div>

      {account}
    </nav>
  );
});
