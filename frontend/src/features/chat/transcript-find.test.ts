/**
 * ⌘F find-within-conversation wiring.
 *
 * Browser find is defeated in both transcript modes (Virtuoso virtualization;
 * the windowed tail behind "Show earlier messages"), so find runs over message
 * DATA and drives the scroller. These guards pin the wiring that makes that
 * true — and the interception boundaries that keep native find everywhere else.
 */

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const styles = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const stripCommentsLocal = (source: string): string =>
  source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");

const bar = readFileSync(
  path.join(process.cwd(), "src/components/chat/TranscriptFindBar.tsx"),
  "utf8"
);

describe("⌘F interception", () => {
  const shortcut = () =>
    appSource.slice(
      appSource.indexOf("const handleFindShortcut"),
      appSource.indexOf('window.addEventListener("keydown", handleFindShortcut)')
    );

  it("intercepts plain ⌘F/^F only — ⌘⇧F and ⌥⌘F pass through", () => {
    expect(shortcut()).toMatch(/!event\.altKey/);
    expect(shortcut()).toMatch(/!event\.shiftKey/);
    expect(shortcut()).toMatch(/event\.key\.toLowerCase\(\) === "f"/);
  });

  it("stands down outside the chat panel, in the viewer, and under dialogs", () => {
    // Resources and the viewer render plain DOM where native find works.
    const effect = appSource.slice(
      appSource.indexOf("/* ⌘F/^F opens (or refocuses) the bar."),
      appSource.indexOf("[activeMessages.length, activePanel, authStatus, openTranscriptFind, viewerOpen]")
    );
    expect(effect).toMatch(/activePanel !== "chat" \|\| viewerOpen/);
    expect(effect).toMatch(/hasBlockingOverlay\(\)/);
  });

  it("closes when the conversation switches — stale match lists lie", () => {
    expect(appSource).toMatch(/\}, \[activeConversationIdForFind\]\);/);
  });
});

describe("navigation defeats virtualization", () => {
  it("searches message data, not the DOM", () => {
    expect(appSource).toMatch(/computeTranscriptFindMatches\(activeMessages, transcriptFindQuery\)/);
  });

  it("drives Virtuoso by index for long chats", () => {
    expect(appSource).toMatch(/virtuosoRef\.current\?\.scrollToIndex\(\{ index, align: "center" \}\)/);
    expect(appSource).toMatch(/ref=\{virtuosoRef\}/);
  });

  it("widens the message window when the match is behind the fold", () => {
    expect(appSource).toMatch(/setMessageWindow\(messages\.length - index\)/);
  });

  it("keys the scroll target on primitives so streaming deltas cannot yank the scroll", () => {
    const memo = appSource.slice(
      appSource.indexOf("const transcriptFindTarget = useMemo"),
      appSource.indexOf("transcriptFindActive,\n    ]")
    );
    expect(memo).toMatch(
      /currentFindMessageId,\s*currentFindMessageIndex,\s*currentFindOccurrence,\s*transcriptFindNonce,/
    );
  });

  it("goes to the match itself, and to its message only when the page has no such match", () => {
    const effect = appSource.slice(
      appSource.indexOf("/* ⌘F: bring the current match into view."),
      appSource.indexOf("}, [findTarget]);")
    );
    // The message is the second way: holdFindMatch looks for the match first (lib/transcript-find.test.ts).
    // What it returns ends it, so the next target does not meet the last one still scrolling.
    expect(effect).toMatch(/return holdFindMatch\(findTarget, transcript, \(\) => \{\s*if \(shouldVirtualizeMessages\) \{\s*virtuosoRef/);
    // A chat held at its bottom goes back there when the rows on the way take their height.
    expect(effect.indexOf("stopScroll();")).toBeGreaterThan(-1);
    expect(effect.indexOf("stopScroll();")).toBeLessThan(effect.indexOf("holdFindMatch("));
  });

  it("leaves room for the bar above a phone's first message", () => {
    expect(styles).toMatch(
      /@media \(max-width: 719\.98px\) \{\s*\.chat-find-bar \+ \[role="log"\] \.chat-transcript \{\s*padding-top:/
    );
    expect(appSource).toContain('className="chat-transcript px-4');
  });

  it("clamps the index while matches shift under a streaming answer", () => {
    expect(appSource).toMatch(/Math\.min\(transcriptFindIndex, transcriptFindMatches\.length - 1\)/);
  });

  it("participates in the transcript's memo comparator", () => {
    expect(appSource).toMatch(/previousProps\.findTarget === nextProps\.findTarget/);
  });

  it("both message row variants carry the identity the painter needs", () => {
    const tags = appSource.match(/data-message-id=\{message\.id\}/g) ?? [];
    expect(tags.length).toBe(2);
  });
});

describe("highlighting", () => {
  it("retries paint until the scrolled-to row has mounted", () => {
    const effect = appSource.slice(
      appSource.indexOf("/* Paint highlights over mounted rows."),
      appSource.indexOf("transcriptFindQuery,\n  ]);")
    );
    expect(effect).toMatch(/!currentLocated && attempts < 12/);
    expect(effect).toMatch(/window\.setTimeout\(apply, 90\)/);
  });

  it("uses the Custom Highlight API tints on the brand precedent", () => {
    expect(styles).toMatch(/::highlight\(ultra-find-match\) \{\s*background-color: color-mix\(in oklab, var\(--brand\) 20%, transparent\)/);
    expect(styles).toMatch(/::highlight\(ultra-find-current\)/);
  });

  it("clears highlights on close and on conversation switch", () => {
    const closes = appSource.match(/clearTranscriptFindHighlights\(\)/g) ?? [];
    expect(closes.length).toBeGreaterThanOrEqual(3);
  });
});

describe("the bar itself", () => {
  it("is a labelled search landmark with labelled controls", () => {
    expect(bar).toContain('role="search"');
    expect(bar).toContain('aria-label="Find in conversation"');
    for (const label of ["Previous match", "Next match", "Close find"]) {
      expect(bar).toContain(`aria-label="${label}"`);
    }
  });

  it("uses the shared icon Button and Tip — no bespoke button styling", () => {
    expect(bar.match(/<Tip label="(Previous|Next|Close)" side="bottom">\s*<Button\s+type="button"\s+variant="ghost"\s+size="icon"/g)).toHaveLength(3);
    expect(bar).not.toMatch(/<button/);
    expect(styles).not.toMatch(/\.chat-find-bar [^{,]*button/);
  });

  it("Enter advances, Shift+Enter retreats, Escape closes, IME is respected", () => {
    expect(bar).toMatch(/event\.nativeEvent\.isComposing/);
    expect(bar).toMatch(/event\.shiftKey/);
    expect(bar).toMatch(/onPrevious\(\)/);
    expect(bar).toMatch(/event\.key === "Escape"/);
  });

  it("announces the count politely, in tabular figures", () => {
    expect(bar).toContain('aria-live="polite"');
    expect(styles).toMatch(/\.chat-find-count \{[^}]*font-variant-numeric: tabular-nums/s);
  });

  it("is a float: centered, on the raised surface, with the one shadow", () => {
    const rule = styles.slice(
      styles.indexOf(".chat-find-bar {"),
      styles.indexOf("}", styles.indexOf(".chat-find-bar {"))
    );
    expect(rule).toMatch(/border-radius: var\(--radius-panel\)/);
    expect(rule).toMatch(/border: 1px solid var\(--raised-edge\)/);
    expect(rule).toMatch(/box-shadow: var\(--shadow\)/);
    expect(rule).toMatch(/left: 50%/);
    expect(rule).toMatch(/translateX\(-50%\)/);
    expect(rule).toMatch(/background: var\(--bg-raised\)/);
  });

  it("rings as one field shell for the keyboard and suppresses every inner ring", () => {
    // The review screenshot showed a stray blue UA focus ring on the input. The shared field-shell
    // rules carry both halves: the input draws nothing, and the bar rings unless a pointer did it.
    expect(styles).toMatch(
      /:is\([^)]*\.chat-find-bar\s*\)\s*:is\(input, textarea\):focus-visible \{\s*outline: none;\s*box-shadow: none;/
    );
    expect(styles).toMatch(
      /:root:not\(\[data-focus-source="pointer"\]\)\s*:is\([^)]*\.chat-find-bar\s*\):has\(:is\(input, textarea\):focus\) \{\s*outline: 2px solid var\(--ring\);\s*outline-offset: 2px;/
    );
    expect(styles).not.toMatch(/\.chat-find-bar:focus-within \{/);
  });

  it("hardens per the second adversarial review", () => {
    // ⌘F on Apple, Ctrl+F elsewhere — never both; layout-independent via code.
    expect(appSource).toMatch(/isApplePlatform\s*\? event\.metaKey && !event\.ctrlKey\s*: event\.ctrlKey && !event\.metaKey/);
    expect(appSource).toMatch(/event\.code === "KeyF"/);
    // The welcome screen keeps native find — nothing for data find to search.
    expect(appSource).toMatch(/activeMessages\.length === 0/);
    // flushSync focus: an rAF gap would let type-to-focus steal keystrokes.
    const openStart = appSource.indexOf("const openTranscriptFind");
    const open = appSource.slice(
      openStart,
      appSource.indexOf("}, [activeConversation?.id]);", openStart)
    );
    expect(open).toMatch(/flushSync/);
    expect(stripCommentsLocal(open)).not.toMatch(/requestAnimationFrame/);
    // Highlights repaint as virtualized rows mount on scroll.
    expect(appSource).toMatch(/window\.addEventListener\("scroll", repaintOnScroll, \{ capture: true, passive: true \}\)/);
    // The clamp writes back, so a shrunk-then-grown match list cannot teleport.
    expect(appSource).toMatch(/setTranscriptFindIndex\(clampedTranscriptFindIndex\)/);
    // Find is gated to the conversation it was opened in.
    expect(appSource).toMatch(/transcriptFindConversationId === activeConversationIdForFind/);
  });

  it("keeps the current match out of the ambient tint and readable in the dark", () => {
    const lib = readFileSync(path.join(process.cwd(), "src/lib/transcript-find.ts"), "utf8");
    // Stacked tints dropped the current match below WCAG AA in both themes.
    expect(lib).toMatch(/ranges\.splice\(currentIndex, 1\)/);
    expect(styles).toMatch(/\.dark ::highlight\(ultra-find-current\) \{\s*background-color: color-mix\(in oklab, var\(--brand\) 32%, transparent\)/);
  });

  it("yields to small viewports and keeps its live region mounted", () => {
    expect(styles).toMatch(/\.chat-find-bar \{[^}]*max-width: calc\(100% - var\(--space-24\)\)/s);
    // A live region inserted with its content is not reliably announced.
    expect(bar).not.toMatch(/query\.trim\(\) \? \(\s*<span/);
    expect(bar).toMatch(/aria-live="polite"/);
    // Escape closes from the buttons too — the handler lives on the container.
    expect(bar).toMatch(/<div\s*\n\s*className="chat-find-bar"[\s\S]{0,900}onKeyDown/);
  });

  it("anchors OUTSIDE the scroll container so it cannot ride away with content", () => {
    // ChatContainerRoot is the scroller (overflow-y-auto); the bar must be its
    // sibling under the non-scrolling relative wrapper, rendered before it.
    const wrapper = appSource.indexOf('className="relative min-h-0 flex-1 overflow-hidden"');
    const barAt = appSource.indexOf("<TranscriptFindBar", wrapper);
    const rootAt = appSource.indexOf("<ChatContainerRoot", wrapper);
    expect(barAt).toBeGreaterThan(wrapper);
    expect(barAt).toBeLessThan(rootAt);
  });
});
