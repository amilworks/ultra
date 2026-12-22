import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { focusHistoryRow, neighbouringHistoryRow } from "./history-focus";

const row = (id: string) =>
  document.querySelector<HTMLElement>(`[data-conversation-id="${id}"]`) as HTMLElement;

describe("where the keyboard goes in the list of chats", () => {
  beforeEach(() => {
    document.body.innerHTML = `
      <div data-slot="sidebar-content"><button data-nav="new-chat">New chat</button></div>
      <button data-conversation-id="a">A</button>
      <button data-conversation-id="b">B</button>
      <button data-conversation-id="c">C</button>
      <input id="composer" />
      <button id="save">Save</button>`;
  });
  afterEach(() => {
    document.body.innerHTML = "";
  });

  it("goes to the chat when the focus has nowhere to be", () => {
    focusHistoryRow("b");
    expect(row("b")).toHaveFocus();
  });

  it("goes to the chat from a control that has been switched off", () => {
    const save = document.querySelector<HTMLButtonElement>("#save")!;
    save.focus();
    save.disabled = true;
    focusHistoryRow("b");
    expect(row("b")).toHaveFocus();
  });

  it("never takes the focus from where the person has moved on to", () => {
    const composer = document.querySelector<HTMLInputElement>("#composer")!;
    composer.focus();
    focusHistoryRow("b");
    expect(composer).toHaveFocus();
    focusHistoryRow(undefined);
    expect(composer).toHaveFocus();
  });

  it("goes to New chat when there is no chat left to go to", () => {
    focusHistoryRow(undefined);
    expect(document.querySelector('[data-nav="new-chat"]')).toHaveFocus();
  });

  it("puts the next chat in a deleted one's place, and for the last one the one before it", () => {
    expect(neighbouringHistoryRow("a")).toBe("b");
    expect(neighbouringHistoryRow("c")).toBe("b");
    expect(neighbouringHistoryRow("gone")).toBeUndefined();
    row("b").remove();
    row("c").remove();
    expect(neighbouringHistoryRow("a")).toBeUndefined();
  });
});
