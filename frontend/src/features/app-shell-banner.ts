import { useCallback, useState } from "react";

type ActivePanel = "chat" | "resources" | "notes" | "admin" | "training" | "scientific-viewer";

/** One line above a chat: what Ultra did instead of what was asked, or what went wrong and the way on. */
export type PageMessage =
  | { kind: "notice"; text: string }
  | {
      kind: "problem";
      title: string;
      /** What was done instead, or what to do. */
      next?: string;
      /** The raw words, folded under Details. */
      details: string;
      action?: { label: string; onSelect: () => void };
    };

export const MISSING_REQUESTED_CONVERSATION_MESSAGE =
  "That chat is no longer available. We opened your latest chat instead.";

export const MISSING_REQUESTED_CONVERSATION_NEW_MESSAGE =
  "That chat is no longer available. We started a new chat instead.";

/**
 * Holds the message of the chat on screen. It waits while another screen is open, belongs to the chat it is
 * first shown over, and is gone for good once the person goes to another chat or screen.
 */
export const usePageMessage = (
  activePanel: ActivePanel,
  activeConversationId: string | null
): [PageMessage | null, (message: PageMessage | null) => void] => {
  const [held, setHeld] = useState<{ message: PageMessage; shownOver?: string | null } | null>(null);
  const onChat = activePanel === "chat";
  if (held && held.shownOver === undefined && onChat) {
    setHeld({ ...held, shownOver: activeConversationId });
  } else if (
    held &&
    held.shownOver !== undefined &&
    (!onChat || held.shownOver !== activeConversationId)
  ) {
    setHeld(null);
  }
  const setMessage = useCallback((message: PageMessage | null): void => {
    setHeld(message && { message });
  }, []);
  return [onChat && held ? held.message : null, setMessage];
};

export const selectLatestAvailableConversation = <
  Conversation extends { id: string; hydrated: boolean; updatedAt: number },
>(
  conversations: Conversation[],
  missingConversationId: string,
  isAvailable: (conversation: Conversation) => boolean
): Conversation | undefined =>
  conversations.reduce<Conversation | undefined>((latest, conversation) => {
    if (
      conversation.id === missingConversationId ||
      !conversation.hydrated ||
      !isAvailable(conversation)
    ) {
      return latest;
    }
    return !latest || conversation.updatedAt > latest.updatedAt ? conversation : latest;
  }, undefined);
