/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

const blockFrom = (start: string, end: string): string => {
  const from = appSource.indexOf(start);
  expect(from, start).toBeGreaterThan(-1);
  const to = appSource.indexOf(end, from);
  expect(to, end).toBeGreaterThan(from);
  return appSource.slice(from, to + end.length);
};

describe("the list of chats while something else is under way", () => {
  it("closes only the name field of the chat that was saved", () => {
    const close = blockFrom("const closeConversationRename = useCallback(", "}, []);");
    expect(close).toContain("current?.id === conversationId ? null : current");
    expect(close).not.toContain("setPendingConversationRename(null)");
  });

  it("asks for the next page one earlier after a chat is deleted, so none is skipped", () => {
    const remove = blockFrom("await apiClient.deleteConversation(conversationId);", "} catch");
    expect(remove).toContain("setConversationListOffset((offset) => Math.max(0, offset - 1));");
  });

  it("leaves the person in the chat they went on to when the one before turns out to be gone", () => {
    const missing = blockFrom(
      "if (error instanceof ApiError && error.status === 404) {",
      "const existingFallbackConversation = selectLatestAvailableConversation("
    );
    const left = missing.match(
      /if \(currentConversation && activeConversationIdentityRef\.current !== normalizedConversationId\) \{([\s\S]*?)\n {10}\}/
    )?.[1];
    expect(left).toContain("conversation.id !== normalizedConversationId");
    expect(left).toMatch(/return;\s*$/);
    expect(left).not.toMatch(/setActiveConversationId|setPageMessage|history\./);
  });
});

describe("what is written before the chats are in", () => {
  it("is held, and goes into the first chat that opens", () => {
    const setPrompt = blockFrom("const setActivePromptValue = useCallback(", "let resolvedValue");
    expect(setPrompt).toContain("const early = draftBeforeChatsRef.current;");
    expect(setPrompt).toMatch(/early\.text = typeof nextValue === "function" \? nextValue\(early\.text\) : nextValue;/);
    const keep = blockFrom(
      "if (!activeConversation || !early.text) {",
      "[activeConversation, recordInlinePastedText, setActivePromptValue]"
    );
    expect(keep).toContain('draftBeforeChatsRef.current = { text: "", pasted: [] };');
    expect(keep).toContain(": early.text");
  });

  it("still tells what was pasted from what the person wrote", () => {
    const record = blockFrom("const recordInlinePastedText = useCallback(", "const existing =");
    expect(record).toMatch(/if \(!conversationId\) \{\s*draftBeforeChatsRef\.current\.pasted\.push\(text\);/);
    expect(appSource).toContain("early.pasted.forEach(recordInlinePastedText);");
  });

  it("is gone when another account signs in", () => {
    expect(appSource).toMatch(
      /pastedComposerTextByConversationRef\.current\.clear\(\);\s*draftBeforeChatsRef\.current = \{ text: "", pasted: \[\] \};/
    );
  });
});

describe("Home taking the focus", () => {
  it("waits while a menu or Recents is open, because it would close them", () => {
    expect(appSource).toMatch(
      /if \(welcomeStageActive && !hasBlockingOverlay\(\)\) \{\s*focusComposerTextarea\(\);/
    );
  });
});
