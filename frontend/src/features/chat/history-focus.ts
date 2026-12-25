/** No one is using the focus: it fell to the page, to a control that has gone off, or to the drawer itself. */
export const focusIsFree = (): boolean => {
  const held = document.activeElement;
  return !held || held === document.body || held.matches(':disabled, [data-slot="sidebar"]');
};

const historyRows = (): HTMLElement[] =>
  Array.from(document.querySelectorAll<HTMLElement>("[data-conversation-id]"));

/** Puts the keyboard back on a chat in the sidebar once the editor or the dialog it went to is gone. With no
    such chat, as after the last one is deleted, it goes to New chat. */
export const focusHistoryRow = (conversationId: string | undefined): void => {
  if (focusIsFree()) {
    const row = historyRows().find((candidate) => candidate.dataset.conversationId === conversationId);
    const newChat = document.querySelector<HTMLElement>(
      '[data-slot="sidebar-content"] [data-nav="new-chat"]'
    );
    (row ?? newChat)?.focus();
  }
};

/** The chat that takes a deleted one's place in the sidebar: the next, or for the last one the one before. */
export const neighbouringHistoryRow = (conversationId: string): string | undefined => {
  const ids = historyRows().map((row) => row.dataset.conversationId);
  const index = ids.indexOf(conversationId);
  return index < 0 ? undefined : (ids[index + 1] ?? ids[index - 1]);
};
