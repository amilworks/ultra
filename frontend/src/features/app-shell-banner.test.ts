/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { act, render, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { SystemMessage } from "@/components/prompt-kit/system-message";
import {
  MISSING_REQUESTED_CONVERSATION_MESSAGE,
  selectLatestAvailableConversation,
  usePageMessage,
  type PageMessage,
} from "./app-shell-banner";

const missingChat: PageMessage = { kind: "notice", text: MISSING_REQUESTED_CONVERSATION_MESSAGE };
const failedImport: PageMessage = {
  kind: "problem",
  title: "Couldn’t import from BisQue",
  details: "upstream connect error",
};

type Place = { panel: Parameters<typeof usePageMessage>[0]; chat: string | null };
const open = (panel: Place["panel"], chat: string | null) => {
  const hook = renderHook(({ panel, chat }: Place) => usePageMessage(panel, chat), {
    initialProps: { panel, chat },
  });
  return {
    shown: () => hook.result.current[0],
    say: (message: PageMessage | null) => act(() => hook.result.current[1](message)),
    go: (panel: Place["panel"], chat: string | null) => hook.rerender({ panel, chat }),
  };
};

describe("the message above a chat", () => {
  it("stays over the chat it is about, and is gone for good in another one", () => {
    const page = open("chat", "a");
    page.say(failedImport);
    expect(page.shown()).toBe(failedImport);
    page.go("chat", "a");
    expect(page.shown()).toBe(failedImport);
    page.go("chat", "b");
    expect(page.shown()).toBeNull();
    page.go("chat", "a");
    expect(page.shown()).toBeNull();
  });

  it("is gone for good on another screen too", () => {
    const page = open("chat", "a");
    page.say(failedImport);
    page.go("resources", "a");
    expect(page.shown()).toBeNull();
    page.go("chat", "a");
    expect(page.shown()).toBeNull();
  });

  it("belongs to the chat that is opened with it, and waits until a chat is on screen", () => {
    // A stale link says so in the same step that opens another chat, and a link may name another screen.
    const page = open("scientific-viewer", null);
    page.say(missingChat);
    page.go("scientific-viewer", "latest");
    expect(page.shown()).toBeNull();
    page.go("chat", "latest");
    expect(page.shown()).toBe(missingChat);
  });

  it("belongs to the chat that is open when it is said, also behind another screen", () => {
    const page = open("resources", "a");
    page.say(missingChat);
    expect(page.shown()).toBeNull();
    page.go("chat", "a");
    expect(page.shown()).toBe(missingChat);

    page.go("resources", "a");
    page.say(missingChat);
    page.go("chat", "b");
    expect(page.shown()).toBeNull();
    page.go("chat", "a");
    expect(page.shown()).toBeNull();
  });

  it("can be taken back, and a newer one takes the place of an older one", () => {
    const page = open("chat", "a");
    page.say(missingChat);
    page.say(failedImport);
    expect(page.shown()).toBe(failedImport);
    page.say(null);
    expect(page.shown()).toBeNull();
  });

  it("says what Ultra did instead quietly, with no mark of trouble", () => {
    const view = render(createElement(SystemMessage, null, missingChat.text));
    const line = view.getByRole("status");
    expect(line).toHaveTextContent(MISSING_REQUESTED_CONVERSATION_MESSAGE);
    expect(line).toHaveClass("text-ink-secondary");
    expect(view.queryByRole("alert")).toBeNull();
    expect(view.container.querySelector("svg")).toBeNull();
    expect(view.container.innerHTML).not.toMatch(/\bbg-/);
  });

  it("selects the latest durable fallback independent of array order", () => {
    const conversations = [
      { id: "older", hydrated: true, updatedAt: 10, available: true },
      { id: "missing", hydrated: true, updatedAt: 40, available: true },
      { id: "blank", hydrated: true, updatedAt: 50, available: false },
      { id: "newer", hydrated: true, updatedAt: 30, available: true },
      { id: "loading", hydrated: false, updatedAt: 60, available: true },
    ];

    expect(
      selectLatestAvailableConversation(
        conversations,
        "missing",
        (conversation) => conversation.available
      )?.id
    ).toBe("newer");
  });
});

describe("a chat that does not load", () => {
  const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");

  it("says so where the chat would be, with a way on, and not above a loading state that never ends", () => {
    expect(appSource).toMatch(
      /\{!conversationHydrated \? \(\s*\(loadProblem \?\? <TranscriptLoading \/>\)\s*\) :/
    );
    // The transcript is a memo, so it has to be told that this changed.
    expect(appSource).toContain("previousProps.loadProblem === nextProps.loadProblem &&");
    const problem = appSource.match(/const activeConversationLoadProblem = useMemo\([\s\S]*?\n {2}\);/)?.[0];
    expect(problem).toContain('title="Couldn’t load this chat"');
    expect(problem).toContain("details={activeConversationLoadFailure}");
    expect(problem).toMatch(/ensureConversationHydrated\(activeConversationId\);\s*\}\}\s*>\s*Try again/);
  });

  it("keeps the keyboard's place when Try again goes away while the chat loads", () => {
    const problem = appSource.match(/const activeConversationLoadProblem = useMemo\([\s\S]*?\n {2}\);/)?.[0];
    expect(problem).toContain("ref={loadAgainRef}");
    expect(problem).toMatch(/noteLoadAgain\(\);\s*void ensureConversationHydrated/);
    const focus = appSource.match(/const noteLoadAgain = useActionFocus\([\s\S]*?\n {2}\);/)?.[0];
    expect(focus).toMatch(/loadAgainRef\.current \?\?\s*\(textTakesFocusBack\(isPhoneView\)/);
  });

  it("is asked for again by the person, and not by every change to any chat", () => {
    // Compared with undefined, because a failure can come with no words.
    expect(appSource).toMatch(
      /if \(\s*!activeConversation \|\|\s*activeConversation\.hydrated \|\|\s*activeConversationLoadFailure !== undefined\s*\) \{\s*return;/
    );
  });
});
