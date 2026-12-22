/**
 * Composer ergonomics: paste-to-focus, huge-paste-to-attachment, ArrowUp
 * prompt recall, and the ask-about-selection chip.
 *
 * As with type-to-focus, most of the risk is in stealing an interaction that
 * meant something else, so most of these guards pin what must NOT happen.
 */

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const styles = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

const stripComments = (source: string): string =>
  source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");

const blockFrom = (start: string, end: string): string => {
  const startIndex = appSource.indexOf(start);
  expect(startIndex, `missing block: ${start.slice(0, 60)}`).toBeGreaterThan(-1);
  const endIndex = appSource.indexOf(end, startIndex);
  expect(endIndex, `unterminated block: ${start.slice(0, 60)}`).toBeGreaterThan(startIndex);
  return appSource.slice(startIndex, endIndex + end.length);
};

describe("paste-to-focus", () => {
  const effect = () =>
    blockFrom("/* Paste-to-focus: ⌘V anywhere in a chat", 'window.addEventListener("paste", handleChatPaste);');

  it("never intercepts a paste aimed at a real input", () => {
    // When the composer is focused its own onPaste owns the event; when any
    // other field is focused the paste belongs to that field.
    expect(effect()).toMatch(/isEditableEventTarget\(event\.target\)/);
    expect(effect()).toMatch(/hasBlockingOverlay\(\)/);
  });

  it("routes files through the same attach path as the composer's own paste", () => {
    expect(effect()).toMatch(/filesFromClipboard\(event\.clipboardData\)/);
    expect(effect()).toMatch(/attachFilesToActiveConversation\(pastedFiles\)/);
  });

  it("appends pasted text below the draft, never glued onto the last word", () => {
    expect(effect()).toMatch(/\\s\$\/\.test\(previous\)/);
    expect(effect()).toMatch(/`\$\{previous\}\\n\$\{pastedText\}`/);
  });

  it("stays inside the chat panel and out of the viewer", () => {
    expect(effect()).toMatch(/activePanel !== "chat" \|\| viewerOpen/);
  });

  it("does not run against a composer that cannot accept it", () => {
    expect(effect()).toMatch(/composer\.disabled/);
  });
});

describe("huge paste becomes an attachment", () => {
  it("applies in BOTH paste paths — focused composer and global", () => {
    // The conversion must not depend on where focus happened to be.
    const occurrences = appSource.match(/shouldAttachPastedText\(/g) ?? [];
    expect(occurrences.length).toBeGreaterThanOrEqual(3); // both paste paths + selection
  });

  it("reads plain text, never rich markup", () => {
    expect(appSource).toMatch(/getData\("text\/plain"\)/);
    expect(stripComments(appSource)).not.toMatch(/getData\("text\/html"\)/);
  });

  it("converts silently — the chip is the feedback, not a toast", () => {
    const helper = blockFrom("const attachPastedText = useCallback", "[attachFilesToActiveConversation]");
    expect(stripComments(helper)).not.toMatch(/showSuccessToast|showErrorToast/);
    expect(helper).toMatch(/pastedTextFile\(text\)/);
  });
});

describe("ArrowUp recalls the last prompt", () => {
  const branch = () =>
    blockFrom("// ArrowUp in an EMPTY composer recalls the last prompt", "setActivePromptValue(lastPrompt);");

  it("fires only in a genuinely empty composer", () => {
    // Any drafted text means the user is cursoring, not recalling.
    expect(branch()).toMatch(/!activePrompt\.trim\(\)/);
  });

  it("stays away from modifiers, IME, and the resource picker", () => {
    const body = branch();
    // IME composition is refused once, at the top of the app's key handler,
    // before any branch — the recall branch inherits it.
    const handler = blockFrom("const handleComposerKeyDown = (event: KeyboardEvent): boolean => {", "return false;");
    expect(handler).toMatch(/if \(event\.isComposing\) \{\s*return false;/);
    expect(body).toMatch(/!event\.metaKey/);
    expect(body).toMatch(/!event\.shiftKey/);
    expect(body).toMatch(/!composerResourcePickerOpen/);
  });

  it("recalls the text only — never the destructive edit machinery", () => {
    // handleEditUserMessage removes a turn and its reply. Far too much
    // consequence to hang off an arrow key.
    expect(stripComments(branch())).not.toMatch(/handleEditUserMessage|handleDeleteUserMessage/);
    expect(branch()).toMatch(/setActivePromptValue\(lastPrompt\)/);
  });

  it("walks back to the latest USER message, not the assistant's answer", () => {
    expect(branch()).toMatch(/role === "user"/);
  });
});

describe("the toolbar workflow picker leaves the draft its keys", () => {
  // Opened from the toolbar, the picker sits beside a draft the user keeps
  // writing. A new line or an Enter nobody aimed at a row must not apply a
  // workflow.
  const handler = () =>
    blockFrom("const handleComposerKeyDown = (event: KeyboardEvent): boolean => {", "// ArrowUp in an EMPTY composer");
  const toolbarEnter = () =>
    stripComments(
      blockFrom('if (event.key === "Enter" && composerWorkflowPickerOpen) {', "return true;")
    );

  it("keeps Shift+Enter a new line", () => {
    expect(toolbarEnter()).toMatch(/if \(event\.shiftKey\) \{\s*return false;/);
  });

  it("applies only an armed row, never the first one by default", () => {
    expect(toolbarEnter()).toMatch(/workflow\.id === resolvedActiveSlashWorkflowId/);
    expect(toolbarEnter()).not.toMatch(/(filtered|choosable)SlashWorkflows\[0\]/);
    const body = handler();
    expect(body.indexOf('if (event.key === "Enter" && composerWorkflowPickerOpen) {')).toBeLessThan(
      body.indexOf('if (event.key === "Enter") {')
    );
    const resolved = blockFrom("const resolvedActiveSlashWorkflowId = useMemo(() => {", "}, [");
    expect(resolved).toMatch(/if \(composerWorkflowPickerOpen\) \{\s*return null;\s*\}\s*return composerWorkflows\.bestComposerWorkflow\(/);
  });

  it("moves over and chooses only rows that can be chosen", () => {
    expect(appSource).toMatch(
      /const choosableSlashWorkflows = useMemo\(\s*\(\) => filteredSlashWorkflows\.filter\(\(workflow\) => !workflow\.comingSoon\)/
    );
    expect(handler()).not.toContain("filteredSlashWorkflows");
    expect(blockFrom("const resolvedActiveSlashWorkflowId = useMemo(() => {", "]);")).not.toContain(
      "filteredSlashWorkflows"
    );
  });

  it("lets go of an armed row when the query changes, so Enter follows what was typed", () => {
    expect(appSource).toMatch(
      /useEffect\(\(\) => \{\s*setActiveSlashWorkflowId\(null\);\s*\}, \[slashWorkflowQuery\]\);/
    );
  });

  it("lets only an arrow key arm a row, never the pointer", () => {
    // A pointer crossing the list on its way back to the draft is not a
    // choice. Only the typed-slash menu arms the row the pointer moves over.
    const menus = appSource.match(/<LazyComposerSlashMenu\s+mode="workflow"[\s\S]*?\/>/g) ?? [];
    expect(menus).toHaveLength(1);
    expect(menus[0]).toMatch(
      /onHighlightWorkflow=\{composerWorkflowPickerOpen \? undefined : setActiveSlashWorkflowId\}/
    );
  });

  it("opens with no highlight left over from an earlier slash session", () => {
    const start = blockFrom("const startBriefWorkflow = useCallback((): void => {", "}, [");
    expect(start).toMatch(/setComposerWorkflowPickerOpen\(true\);/);
    expect(start).toMatch(/setActiveSlashWorkflowId\(null\);/);
  });

  it("leaves no chosen row armed for the next typed slash", () => {
    // Cleared before the resource-picker branch, so it holds on both paths.
    const select = blockFrom(
      "const handleSelectComposerWorkflow = (workflow: ComposerWorkflowDefinition): void => {",
      "const needsResourcePicker ="
    );
    expect(select).toMatch(/setActiveSlashWorkflowId\(null\);/);
  });
});

describe("the workflow menu footer holds its height", () => {
  it("reserves and clamps two lines, so the rows above it never move under the pointer", () => {
    const rule = styles.match(/\.composer-menu-context\s*\{([^}]*)\}/)?.[1] ?? "";
    expect(rule).toMatch(/min-height:\s*calc\(2em \* var\(--line-height-small\)\);/);
    // The reserved height is two lines only while the footer is set in small.
    expect(rule).not.toMatch(/font|line-height:/);
    expect(styles).toMatch(/\.composer-menu-footer\s*\{[^}]*font:\s*var\(--type-small\);/s);
    // The clamp only applies inside a vertical -webkit-box.
    expect(rule).toMatch(/display:\s*-webkit-box;/);
    expect(rule).toMatch(/-webkit-box-orient:\s*vertical;/);
    expect(rule).toMatch(/-webkit-line-clamp:\s*2;/);
    expect(rule).toMatch(/overflow:\s*hidden;/);
  });
});

describe("ask-about-selection", () => {
  it("captures the text at show time, before the click can collapse it", () => {
    const effect = blockFrom("/* Ask-about-selection: highlight transcript text", "useEffect(() => {");
    expect(effect).toMatch(/text: string;/);
    // And the chip's mousedown is neutralised as the second line of defence.
    expect(appSource).toMatch(/onMouseDown=\{\(event\) => \{\s*event\.preventDefault\(\);\s*\}\}/);
  });

  it("only offers itself on transcript text", () => {
    expect(appSource).toMatch(/closest\("\.pk-message"\)/);
  });

  it("shows on mouseup, hides on collapse — never flickers mid-drag", () => {
    const effect = blockFrom("const measureSelection = ", 'window.addEventListener("mouseup", reveal);');
    expect(effect).toMatch(/selectionchange/);
    expect(appSource).toMatch(/window\.addEventListener\("mouseup", reveal\)/);
  });

  it("quotes as a visible markdown blockquote the user can edit", () => {
    expect(appSource).toMatch(/draftWithQuotedSelection\(previous, ask\.text\)/);
  });

  it("captures selections KaTeX-aware — formulas quote as TeX, not glyph soup", () => {
    // selection.toString() on rendered math yields the visible layer's glue
    // characters; textFromSelection swaps each full render for the original
    // TeX in its annotation node. Unit-tested in lib/selection-capture.test.ts.
    expect(appSource).toMatch(/const text = textFromSelection\(selection\)/);
    expect(stripComments(appSource)).not.toMatch(/const text = selection\.toString\(\)/);
  });

  it("routes an oversized selection through the attachment path", () => {
    const callback = blockFrom("const askAboutSelection = useCallback", "focusComposerTextarea();");
    expect(callback).toMatch(/shouldAttachPastedText\(ask\.text\)/);
    expect(callback).toMatch(/attachPastedText\(ask\.text\)/);
  });

  it("is portaled, named by its visible text, and dismissed by Escape", () => {
    expect(appSource).toMatch(/createPortal\(/);
    // WCAG 2.5.3: the visible "Ask about this" IS the accessible name — an
    // aria-label overriding visible text breaks voice-control users.
    expect(stripComments(appSource)).not.toContain('aria-label="Ask about the selected text"');
    expect(appSource).toMatch(/event\.key === "Escape" \|\| isEditableEventTarget\(event\.target\)/);
  });

  it("collapses the selection when consumed — the resurrection fix", () => {
    // Review-confirmed: without this, Escape's own keyup (and the chip click's
    // own mouseup) re-measured the still-live selection and re-showed the chip
    // one frame after every dismissal.
    const callback = blockFrom("const askAboutSelection = useCallback", "focusComposerTextarea();");
    expect(callback).toMatch(/window\.getSelection\(\)\?\.removeAllRanges\(\)/);
  });

  it("guards the keyup reveal symmetrically with the keydown dismiss", () => {
    const reveal = blockFrom("const reveal = (event: Event): void =>", "window.requestAnimationFrame");
    expect(reveal).toMatch(/event\.key === "Escape" \|\| isEditableEventTarget\(event\.target\)/);
    expect(reveal).toMatch(/closest\("\.chat-selection-ask"\)/);
  });

  it("offers itself on fine pointers only — touch keeps the native callout", () => {
    expect(appSource).toMatch(/!window\.matchMedia\("\(pointer: fine\)"\)\.matches/);
  });

  it("stands down off-viewport, under overlays, and against a disabled composer", () => {
    const measure = blockFrom("const measureSelection = ", "const reveal =");
    expect(measure).toMatch(/rect\.bottom < 0/);
    expect(measure).toMatch(/hasBlockingOverlay\(\)/);
    expect(measure).toMatch(/composerRef\.current\?\.disabled/);
  });

  it("sits below every Radix overlay and selects only KaTeX's visible layer", () => {
    const chipRule = styles.slice(
      styles.indexOf(".chat-selection-ask {"),
      styles.indexOf("}", styles.indexOf(".chat-selection-ask {"))
    );
    expect(chipRule).toMatch(/z-index: var\(--layer-nav\)/);
    expect(styles).toMatch(/\.katex-mathml \{\s*user-select: none/);
  });

  it("dresses in the house language: quiet rest, brand motion, the float shadow, reduced-motion opt-out", () => {
    const rule = styles.slice(
      styles.indexOf(".chat-selection-ask {"),
      styles.indexOf("@media (prefers-reduced-motion: reduce) {", styles.indexOf(".chat-selection-ask {"))
    );
    // The shared ghost Buttons bring the ink and the hover; the float brings only the surface.
    const chip = appSource.slice(
      appSource.indexOf('className="chat-selection-ask"'),
      appSource.indexOf("</div>", appSource.indexOf('className="chat-selection-ask"'))
    );
    expect(chip).toMatch(/<Button[\s\S]*?variant="ghost"[\s\S]*?Ask about this/);
    expect(chip).not.toMatch(/<button/);
    expect(rule).toMatch(/background: var\(--bg-raised\)/);
    expect(rule).toMatch(/animation: transcript-fade-in var\(--motion-float\) var\(--motion-ease\)/);
    expect(rule).toMatch(/border-radius: var\(--radius-control\)/);
    // A float: the one shadow, defined per theme at the token, so no rule here
    // needs a .dark twin; hover changes ink and edge, never the elevation.
    expect(rule).toMatch(/box-shadow: var\(--shadow\)/);
    expect(styles).not.toMatch(/\.dark \.chat-selection-ask/);
    expect(rule).not.toMatch(/transition:[^;]*(box-shadow|transform)/);
    const reducedIndex = styles.indexOf("@media (prefers-reduced-motion: reduce) {", styles.indexOf(".chat-selection-ask {"));
    expect(styles.slice(reducedIndex, reducedIndex + 300)).toMatch(/\.chat-selection-ask \{\s*animation: none/);
  });
});
