import { memo, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { Button } from "@/components/ui/button";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import {
  mobileSidebarCloseProps,
  mobileSidebarKeepOpenProps,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar";
import { Check, Copy, Ellipsis, Link2, Pencil, Trash2, X } from "lucide-react";
import { RunningStatusPill } from "./RunningStatusPill";
import type { HistoryItem } from "@/features/chat/history";
import { focusIsFree } from "@/features/chat/history-focus";

type ConversationActions = {
  conversationId: string;
  conversationTitle: string;
  deleting: boolean;
  renaming: boolean;
  onCopyLink: (conversationId: string) => Promise<void>;
  onCopyId: (conversationId: string) => Promise<void>;
  onRename: (conversationId: string, conversationTitle: string) => void;
  onDelete: (conversationId: string, conversationTitle: string) => void;
};

/** One list of actions, drawn by the button at the row's end and by a right click or a long press. */
const ConversationMenuItems = ({
  Item,
  conversationId,
  conversationTitle,
  deleting,
  renaming,
  onCopyLink,
  onCopyId,
  onRename,
  onDelete,
}: ConversationActions & { Item: typeof ContextMenuItem | typeof DropdownMenuItem }) => (
  <>
    <Item
      disabled={deleting || renaming}
      onSelect={() => onRename(conversationId, conversationTitle)}
    >
      <Pencil aria-hidden="true" />
      <span>Rename chat</span>
    </Item>
    <Item onSelect={() => void onCopyLink(conversationId)}>
      <Link2 aria-hidden="true" />
      <span>Copy chat link</span>
    </Item>
    <Item onSelect={() => void onCopyId(conversationId)}>
      <Copy aria-hidden="true" />
      <span>Copy chat ID</span>
    </Item>
    <Item variant="destructive" disabled={deleting} onSelect={() => onDelete(conversationId, conversationTitle)}>
      <Trash2 aria-hidden="true" />
      <span>Delete chat</span>
    </Item>
  </>
);

type ConversationRenameEditorProps = {
  conversation: HistoryItem;
  value: string;
  disabled: boolean;
  onTitleChange: (conversationId: string, title: string) => void;
  onSubmit: () => Promise<void>;
  onCancel: (conversationId: string) => void;
};

export const ConversationRenameEditor = memo(function ConversationRenameEditor({
  conversation,
  value,
  disabled,
  onTitleChange,
  onSubmit,
  onCancel,
}: ConversationRenameEditorProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    // Saving turns the field off, and that takes the focus. When the name is still here it was not saved.
    if (!disabled && focusIsFree()) {
      inputRef.current?.focus();
    }
  }, [disabled]);

  return (
    <div className="flex items-center">
      <Input
        ref={inputRef}
        value={value}
        onChange={(event) => {
          onTitleChange(conversation.id, event.target.value);
        }}
        onFocus={(event) => {
          event.currentTarget.select();
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            void onSubmit();
          } else if (event.key === "Escape") {
            event.preventDefault();
            onCancel(conversation.id);
          }
        }}
        autoFocus
        maxLength={120}
        aria-label={`Rename ${conversation.title}`}
        data-testid="conversation-rename-input"
        className="mr-1 flex-1 rounded-row focus-visible:-outline-offset-2"
        disabled={disabled}
      />
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label="Save chat name"
        onClick={() => {
          void onSubmit();
        }}
        disabled={disabled}
      >
        <Check aria-hidden="true" />
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label="Cancel renaming chat"
        onClick={() => onCancel(conversation.id)}
        disabled={disabled}
      >
        <X aria-hidden="true" />
      </Button>
    </div>
  );
});

type ConversationHistoryRowProps = {
  conversation: HistoryItem;
  active: boolean;
  deleting: boolean;
  renaming: boolean;
  onOpen: (conversation: HistoryItem) => void;
  onCopyLink: (conversationId: string) => Promise<void>;
  onCopyId: (conversationId: string) => Promise<void>;
  onRename: (conversationId: string, conversationTitle: string) => void;
  onDelete: (conversationId: string, conversationTitle: string) => void;
};

const openConversationMenuFromKeyboard = (event: KeyboardEvent<HTMLButtonElement>): void => {
  if (event.key !== "ContextMenu" && !(event.shiftKey && event.key === "F10")) {
    return;
  }

  event.preventDefault();
  const bounds = event.currentTarget.getBoundingClientRect();
  event.currentTarget.dispatchEvent(
    new MouseEvent("contextmenu", {
      bubbles: true,
      cancelable: true,
      clientX: bounds.left + Math.min(24, bounds.width / 2),
      clientY: bounds.top + bounds.height / 2,
    })
  );
};

/* A menu is some thirty parts, and most rows are never asked for theirs. So a row draws the button alone. Its
   first press mounts the menu and is handed on to it, so the menu opens as if it had been there. */
function ConversationActionsButton(actions: ConversationActions) {
  const [firstPress, setFirstPress] = useState<Event | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (firstPress) {
      triggerRef.current?.dispatchEvent(firstPress);
    }
  }, [firstPress]);

  const button = {
    type: "button",
    showOnHover: true,
    className: "max-md:text-muted-foreground",
    disabled: actions.deleting,
    "aria-label": `Conversation actions for ${actions.conversationTitle}`,
    children: <Ellipsis aria-hidden="true" />,
    ...mobileSidebarKeepOpenProps,
  } as const;

  if (!firstPress) {
    return (
      <SidebarMenuAction
        {...button}
        aria-haspopup="menu"
        aria-expanded={false}
        onPointerDown={(event: PointerEvent) => {
          if (event.button === 0 && !event.ctrlKey) {
            event.preventDefault();
            setFirstPress(
              new window.PointerEvent("pointerdown", {
                bubbles: true,
                cancelable: true,
                pointerType: event.pointerType,
              })
            );
          }
        }}
        onKeyDown={(event: KeyboardEvent) => {
          if (["Enter", " ", "ArrowDown"].includes(event.key)) {
            event.preventDefault();
            setFirstPress(
              new window.KeyboardEvent("keydown", { bubbles: true, cancelable: true, key: event.key })
            );
          }
        }}
      />
    );
  }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <SidebarMenuAction ref={triggerRef} {...button} />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <ConversationMenuItems Item={DropdownMenuItem} {...actions} />
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export const ConversationHistoryRow = memo(function ConversationHistoryRow({
  conversation,
  active,
  deleting,
  renaming,
  onOpen,
  onCopyLink,
  onCopyId,
  onRename,
  onDelete,
}: ConversationHistoryRowProps) {
  const actions: ConversationActions = {
    conversationId: conversation.id,
    conversationTitle: conversation.title,
    deleting,
    renaming,
    onCopyLink,
    onCopyId,
    onRename,
    onDelete,
  };

  return (
    <SidebarMenuItem>
      <ContextMenu>
        <ContextMenuTrigger asChild disabled={deleting}>
          <SidebarMenuButton
            isActive={active}
            className="app-history-button text-body"
            data-conversation-id={conversation.id}
            onClick={() => onOpen(conversation)}
            onKeyDown={openConversationMenuFromKeyboard}
            aria-current={active ? "page" : undefined}
            aria-haspopup="menu"
            aria-keyshortcuts="Shift+F10"
            {...mobileSidebarCloseProps}
          >
            <span className="min-w-0 flex-1 truncate">{conversation.title}</span>
            {conversation.running ? <RunningStatusPill size="compact" /> : null}
          </SidebarMenuButton>
        </ContextMenuTrigger>
        <ContextMenuContent>
          <ConversationMenuItems Item={ContextMenuItem} {...actions} />
        </ContextMenuContent>
      </ContextMenu>
      <ConversationActionsButton {...actions} />
    </SidebarMenuItem>
  );
});
