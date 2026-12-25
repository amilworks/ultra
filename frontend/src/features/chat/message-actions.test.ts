/**
 * Per-message action buttons: reveal, reach, and honesty.
 *
 * The defect this file exists to prevent was not cosmetic. Tailwind compiles
 * `group-hover:opacity-100` inside `@media (hover:hover)`, so on a touch device
 * the action row never became visible — while the coarse-pointer block grew it
 * to a 44px target. Every user message on a phone carried an invisible,
 * unlabelled, unconfirmed Delete that also removes the assistant's reply.
 */

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const styles = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const message = readFileSync(
  path.join(process.cwd(), "src/components/prompt-kit/message.tsx"),
  "utf8"
);
const codeBlock = readFileSync(
  path.join(process.cwd(), "src/components/prompt-kit/code-block.tsx"),
  "utf8"
);

const ruleFor = (selector: string): string => {
  const start = styles.indexOf(selector);
  expect(start, `missing CSS rule: ${selector}`).toBeGreaterThan(-1);
  return styles.slice(start, styles.indexOf("}", start));
};

/**
 * Absence assertions must read code, not prose. Several of these guards forbid a
 * string that the explanatory comment right above the fix necessarily quotes —
 * without stripping, the comment explaining why emerald is gone would itself
 * fail the "no emerald" check.
 */
const stripComments = (source: string): string =>
  source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");

const appCode = stripComments(appSource);
const codeBlockCode = stripComments(codeBlock);
const messageCode = stripComments(message);

describe("message actions reveal", () => {
  it("is visible on touch devices, where there is no hover to wait for", () => {
    // The whole point. Without this the row is permanently opacity:0 on phones.
    expect(styles).toMatch(
      /@media \(pointer: coarse\) \{\s*\.chat-message-actions \{\s*opacity: 1;/
    );
  });

  it("reveals on keyboard focus, not only pointer hover", () => {
    // Tabbing into an opacity-0 button previously opened a tooltip anchored to
    // nothing, with no visible control behind it.
    expect(styles).toMatch(/\.group:focus-within > \.chat-message-actions/);
  });

  it("no longer reveals via a Tailwind group-hover utility", () => {
    // That utility is the media-query trap. The reveal must stay in CSS we own.
    expect(appCode).not.toMatch(/group-hover:opacity-100/);
  });

  it("keeps the last turn's actions pinned without requiring a hover", () => {
    expect(styles).toMatch(/\.chat-message-actions\[data-pinned="true"\]/);
    // Both rows of the last turn, the question's and the answer's.
    expect(appSource).toMatch(/<MessageActions from="user" pinned=\{isLastMessage\}/);
    expect(appSource).toMatch(/<MessageActions from="assistant" pinned=\{isLastMessage\}/);
    expect(messageCode).toMatch(/data-pinned=\{pinned \|\| undefined\}/);
  });

  it("still grows the buttons to a 44px target on coarse pointers", () => {
    // Several coarse-pointer blocks exist; find the one that owns these buttons
    // rather than whichever happens to appear first in the file.
    const anchor = styles.indexOf("  .chat-message-actions button {\n    min-height: 44px;");
    expect(anchor, "coarse-pointer block no longer lists the message actions").toBeGreaterThan(-1);
    const block = styles.slice(anchor, styles.indexOf("}", anchor));
    expect(block).toMatch(/min-height: 44px/);
    expect(block).toMatch(/min-width: 44px/);
  });
});

describe("message actions interaction", () => {
  it("is the shared ghost icon Button with a Tip, and draws no surface of its own", () => {
    // Hover, press, focus and disabled all come from Button, so one look serves every icon button.
    const action = messageCode.slice(messageCode.indexOf("export function MessageAction("));
    expect(action).toMatch(/<Tip label=\{tip\}>\s*<Button/);
    expect(action).toMatch(/variant="ghost"\s*size="icon"\s*aria-label=\{label\}/);
    expect(styles).not.toMatch(/\.chat-message-action[ ,.:[{]/);
    expect(styles).not.toMatch(/\.chat-message-actions button[^{]*:(hover|active|focus)/);
  });

  it("shows and hides the row on the brand's timing, and never moves it", () => {
    const rest = ruleFor(".chat-message-actions {");
    expect(rest).toMatch(/transition: opacity var\(--motion-color\) var\(--motion-ease\)/);
    expect(rest).not.toMatch(/transform|box-shadow/);
    // Tailwind's transition-colors ships cubic-bezier(0.4, 0, 0.2, 1), which is off the brand curve.
    expect(appCode).not.toMatch(/transition-colors duration-150/);
    expect(messageCode).not.toMatch(/transition-colors/);
  });
});

describe("message actions are labelled and honest", () => {
  it("gives every icon-only button an accessible name", () => {
    // A Radix tooltip supplies aria-describedby — a description, never a name.
    // Without these a screen reader announced anonymous buttons per message.
    // Edit and Delete carry literal labels; Copy's is an expression that flips
    // with state, so assert the strings themselves rather than the attribute.
    expect(messageCode).toMatch(/aria-label=\{label\}/);
    expect(appCode).toContain('label="Edit message"');
    expect(appCode).toContain('label="Delete message"');
    for (const label of ["Copy message", "Copy response"]) {
      expect(appCode).toContain(`"${label}"`);
    }
    // Copy flips its own label so the confirmation is announced, not just drawn.
    expect(appSource).toMatch(/label=\{isCopied \? "Message copied"/);
    expect(appSource).toMatch(/label=\{isCopied \? "Response copied"/);
  });

  it("marks Delete destructive by intent, with no red at rest", () => {
    const start = appSource.indexOf('label="Delete message"');
    const props = appSource.slice(start, appSource.indexOf(">\n", start));
    expect(props).toContain('className="hover:text-destructive"');
    expect(ruleFor(".chat-message-actions {")).not.toMatch(/--danger|--destructive/);
  });

  it("routes Delete through a confirmation that names the blast radius", () => {
    // Deleting a user message also removes every consecutive assistant reply.
    expect(appSource).toMatch(/onRequestDeleteUserMessage\(message\.id\)/);
    expect(appSource).toContain("This also removes the reply it produced.");
    expect(appSource).toContain("Delete this message?");
  });

  it("promises exactly the deletion the backend performs", () => {
    // The old copy said "remove its messages from storage" while the handler ran
    // UPDATE control_threads SET status='deleted' and removed no row at all.
    // The handler now hard-deletes, so the strong wording is honest again — but
    // this pair must move together. If deletion ever softens back to a status
    // flip, this assertion is the thing that should fail.
    expect(appCode).not.toContain("remove its messages from storage");
    expect(appCode).toContain(
      "its messages, results and the files Ultra made in it are erased. Files you added stay in Resources. This can’t be undone."
    );
  });

  it("has no unwired decoration left in the row", () => {
    // Upvote/Downvote had no onClick, no state, and no endpoint at any layer.
    expect(appCode).not.toMatch(/ThumbsUp|ThumbsDown/);
  });

  it("confirms copy with an ink step, never emerald", () => {
    // emerald-500/emerald-600/... class usages, not the word in prose.
    for (const source of [appCode, codeBlockCode, messageCode]) {
      expect(source).not.toMatch(/emerald-\d/);
    }
    // The mark itself changes: the copy glyph becomes a check, in the same ink.
    expect(appCode.match(/isCopied \? <Check aria-hidden="true" \/> : <Copy/g)).toHaveLength(2);
  });

  it("disables Copy while the answer is still streaming", () => {
    // Otherwise Copy captures a truncated message.
    expect(appSource).toMatch(/disabled=\{isStreamingAssistant\}/);
    // And the row shows nothing until there is an answer to copy, without giving up its place.
    expect(appSource).toMatch(/waiting=\{isStreamingAssistant\}/);
    expect(styles).toMatch(
      /\.chat-message-actions\[data-waiting="true"\] \{\s*visibility: hidden;/
    );
  });
});

describe("a question asked again after it failed", () => {
  const block = (start: string, end: string): string => {
    const from = appCode.indexOf(start);
    expect(from, start).toBeGreaterThan(-1);
    return appCode.slice(from, appCode.indexOf(end, from));
  };
  const retry = (): string => block("const retryAssistantResponse = useCallback", "\n  );\n");
  const submit = (): string => block("const handleSubmit = async (", "const handleSubmitRef");

  it("goes past what was typed since, and an edit of it goes below that", () => {
    expect(retry()).toMatch(/if \(!options\.edit\) \{\s*return asked;/);
    expect(retry()).toMatch(/\$\{draft\.replace\(\/\\s\+\$\/, ""\)\}\\n\\n\$\{prompt\}/);
    expect(retry()).toMatch(/mergeSelectedNoteChips\(current\.selectedNotes, noteReferences\)/);
    // The draft stays, so what was pasted into it still gives no leave to search notes.
    expect(retry()).not.toMatch(/setPastedComposerTextForConversation\(conversationId, \[\]\)/);
    expect(retry()).toMatch(/pastedComposerTextByConversationRef\.current\.get\(conversationId\)/);
    const resend = block("const pending = pendingRetryRef.current;", "}, [activeConversation]);");
    expect(resend).toMatch(/preserveComposerScope: true/);
    expect(resend).toMatch(/activeConversation\.selectionImportPending\) \{\s*return;/);
  });

  it("is not refused for what is open or missing in the composer", () => {
    expect(submit()).toMatch(/const fromComposer = typeof overridePrompt !== "string";/);
    expect(submit()).toMatch(/if \(fromComposer && briefGoneFileIds\.length > 0\)/);
    expect(submit()).toMatch(
      /\(fromComposer && \(slashMenuOpen \|\| composerResourcePickerOpen \|\| composerNotePickerOpen\)\)/
    );
  });

  it("still has its files", () => {
    // Only an answer uses them up. Two ways lead to one: the stream, and asking again without it.
    expect(submit().match(/stagedUploadFileIds\.filter\(\s*\(fileId\) => !consumedUploadFileIds\.has/g)).toHaveLength(2);
    const failure = submit().slice(submit().indexOf("const partial = streamedText.trim();"));
    expect(failure).not.toMatch(/consumedUploadFileIds/);
    // After a reload they are gone, and the message says so.
    expect(appCode).toMatch(/filesGone: row\.uploadFailed === true \? true : undefined/);
    expect(appCode).toMatch(/filesGone=\{message\.filesGone\}/);
  });
});

describe("edit means one thing", () => {
  it("truncates the turn instead of only writing the composer draft", () => {
    // It used to be wired straight to setActivePromptValue: the original stayed,
    // the reply stayed, nothing re-ran, and sending produced a duplicate turn.
    expect(appCode).not.toMatch(/onEditUserMessage: setActivePromptValue/);
    expect(appSource).toMatch(/onEditUserMessage: handleEditUserMessage/);
    const start = appSource.indexOf("const handleEditUserMessage");
    expect(start).toBeGreaterThan(-1);
    const handler = appSource.slice(start, start + 5000);
    expect(handler).toMatch(/handleDeleteUserMessage\(messageId\)/);
    expect(handler).toMatch(/setActivePromptValue\(\(draft\) => \{[^}]*return content;\s*\}\)/);
    // Focusing is what makes the edit visible as an edit.
    expect(handler).toMatch(/focusComposerTextarea\(\)/);
    expect(handler).toMatch(/messageToEdit\?\.noteReferences/);
    expect(handler).toMatch(/messageToEdit\?\.excludedNoteIntentText/);
    expect(handler).toMatch(/selectedNotes: noteReferences/);
    expect(handler).toMatch(/activeSelectionContext: noteSelectionContextForChips/);
    expect(handler).toMatch(/await resealTurnNotes\(conversationId, historicalReferences\)/);
    expect(handler.indexOf("await resealTurnNotes")).toBeLessThan(
      handler.indexOf("handleDeleteUserMessage(messageId)")
    );
    expect(handler).toMatch(
      /setPastedComposerTextForConversation\([\s\S]*historicalExcludedNoteIntentText/
    );
  });

  it("is undoable, and restores the draft it replaced", () => {
    const start = appSource.indexOf("const handleEditUserMessage");
    const handler = appSource.slice(start, start + 5000);
    expect(handler).toMatch(/showUndoToast/);
    // Editing silently clobbered whatever was already typed, then persisted it.
    // It is read as it is replaced: what is typed is not in conversation.prompt.
    expect(handler).toMatch(/setActivePromptValue\(\(draft\) => \{\s*previousDraft = draft;\s*return content;/);
    expect(handler).toMatch(/setActivePromptValue\(previousDraft\)/);
  });

  it("restores an exact snapshot on undo, not the last N messages", () => {
    const start = appSource.indexOf("const confirmDeleteUserMessage");
    expect(start).toBeGreaterThan(-1);
    const handler = appSource.slice(start, start + 1200);
    expect(handler).toMatch(/previousMessages/);
    expect(handler).toMatch(/showUndoToast/);
  });
});
