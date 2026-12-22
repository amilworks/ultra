import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const tokensSource = readFileSync(path.join(process.cwd(), "src/tokens.css"), "utf8");
const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const screenHeaderSource = readFileSync(
  path.join(process.cwd(), "src/components/layout/ScreenHeader.tsx"),
  "utf8"
);
const sidebarSource = readFileSync(
  path.join(process.cwd(), "src/components/ui/sidebar.tsx"),
  "utf8"
);

describe("chat accessibility + reading-flow contract", () => {
  it("keeps exactly one <main> landmark in the app shell", () => {
    // SidebarInset (components/ui/sidebar.tsx) already renders <main>. The app
    // shell nested a second one inside it, so assistive tech announced two main
    // regions and "skip to main content" was ambiguous.
    expect(appSource).toMatch(
      /<SidebarInset>[\s\S]{0,600}?<div\s+ref=\{setMainShellElement\}/
    );
    expect(appSource).not.toMatch(
      /<SidebarInset>[\s\S]{0,600}?<main\s+ref=\{setMainShellElement\}/
    );
  });

  it("gives every view a single document heading, and hides it only where nothing on screen names the view", () => {
    // Without this the outline started at an H2 inside model prose, so a
    // heading rotor opened onto whatever the model happened to write.
    expect(appSource).toMatch(/const documentHeading =/);
    expect(appSource).toMatch(
      /\{documentHeading \? <h1 className="sr-only">\{documentHeading\}<\/h1> : null\}/
    );
    // A drawn title is the h1 itself: the ScreenHeader's, or on a phone the one in the top bar. Beside
    // either of them the hidden one would say the same name again.
    expect(screenHeaderSource).toMatch(/<h1 data-slot="screen-title"/);
    expect(appSource).toContain('const MobileShellTitle = isPhoneView && mobileShellTitle ? "h1" : "div";');
    expect(appSource).toMatch(
      /const documentHeading =\s*activePanel !== "chat" \|\| \(isPhoneView && mobileShellTitle\)\s*\? null/
    );
  });

  it("labels each transcript turn with its speaker", () => {
    // The transcript is one role="log" region; unlabeled turn divs read as
    // continuous prose with no way to tell who was speaking.
    expect(appSource).toMatch(/role="article"\s+aria-label="You said"/);
    expect(appSource).toMatch(/role="article"\s+aria-label="Ultra said"/);
  });

  it("contains scroll inside reasoning traces so gestures do not chain", () => {
    // Measured 19,029px of content in a 352px window sitting in the reading
    // path: an un-contained trace swallows the gesture, then hands the
    // momentum back to the transcript mid-scroll.
    expect(stylesSource).toMatch(
      /\.reasoning-trace-body\s*\{[^}]*overscroll-behavior:\s*contain;/s
    );
  });
});

describe("skip link", () => {
  it("is the first focusable control and jumps to the composer", () => {
    // Everything the sidebar holds — nav plus an unbounded conversation
    // history — precedes the transcript and composer in the DOM, so reaching
    // the thing you came to use meant tabbing past dozens of controls.
    expect(appSource).toMatch(/className="app-skip-link"/);
    expect(appSource).toMatch(
      /const composer = composerRef\.current;\s*if \(composer\) \{\s*composer\.focus\(\{ caret: "end" \}\);\s*\} else \{\s*mainShellElement\?\.focus\(\);/
    );
    // A button, not an href="#..." anchor: this app keeps navigation state in
    // the query string with no router, and a hash would write a phantom entry.
    expect(appSource).not.toMatch(/className="app-skip-link"[\s\S]{0,80}href=/);
  });

  it("stays in the tab order while hidden, and reveals on plain focus", () => {
    // display:none / visibility:hidden would drop it from the tab order —
    // the one thing it must stay in.
    // Comments are stripped first: the rule's own comment explains why
    // display:none is wrong, and would otherwise trip these assertions.
    const rule = (stylesSource.match(/\.app-skip-link\s*\{[^}]*\}/s)?.[0] ?? "").replace(
      /\/\*[\s\S]*?\*\//g,
      ""
    );
    expect(rule).not.toMatch(/display:\s*none/);
    expect(rule).not.toMatch(/visibility:\s*hidden/);
    expect(rule).toMatch(/opacity:\s*0/);
    // `:focus`, not `:focus-visible` — it is unreachable by pointer anyway.
    expect(stylesSource).toMatch(/\.app-skip-link:focus\s*\{[^}]*opacity:\s*1;/s);
  });
});

describe("code keyboard focus", () => {
  it("draws the ring on the box that can be seen, not on lines wider than it", () => {
    // The pre is as wide as its longest line, so its own ring showed only a top and a bottom edge.
    expect(stylesSource).toMatch(/\.pk-code-render pre:focus-visible\s*\{\s*outline:\s*none;\s*\}/);
    expect(stylesSource).toMatch(
      /\.pk-code-render:has\(pre:focus-visible\)\s*\{[^}]*outline:\s*2px solid var\(--ring\);\s*outline-offset:\s*-2px;/s
    );
    expect(stylesSource).toMatch(/\.pk-code-render\s*\{[^}]*overflow:\s*auto;/s);
  });
});

describe("quotes in an answer", () => {
  it("marks a quote wherever it stands, inside a list item too", () => {
    expect(stylesSource).toMatch(
      /\.pk-markdown blockquote\s*\{\s*border-left:\s*2px solid var\(--line-strong\);[^}]*color:\s*var\(--text-secondary\);/s
    );
  });
});

describe("sidebar keyboard focus", () => {
  it("restores a visible focus ring on the flat sidebar controls", () => {
    // These controls ship Tailwind's `outline-hidden` + `focus-visible:ring-2`,
    // and Tailwind paints that ring through box-shadow — which every flat
    // sidebar control then erases with a resting `box-shadow: none`. Measured
    // under real keyboard focus: :focus-visible matched and --tw-ring-shadow
    // resolved to a real 2px ring while the composed box-shadow stayed none,
    // leaving the conversation list with no visible focus at all (WCAG 2.4.7).
    // Stated as an outline so a resting box-shadow can never erase it again, once, in the shared row that
    // every place and every chat is drawn with.
    const row = sidebarSource.match(/const sidebarMenuButtonVariants = cva\([\s\S]*?\n\)/)?.[0] ?? "";
    expect(row).toContain(
      "focus-visible:outline-2 focus-visible:outline-solid focus-visible:-outline-offset-2"
    );
    for (const file of ["SidebarNav.tsx", "ConversationHistoryRow.tsx", "SidebarAccountSettingsButton.tsx"]) {
      const source = readFileSync(path.join(process.cwd(), "src/components/chat", file), "utf8");
      expect(source, file).toContain("<SidebarMenuButton");
    }
    // And nothing outside the part may take the ring away again.
    expect(stylesSource).not.toMatch(/\.app-history-button[^{]*\{[^}]*outline/s);
  });

  it("keeps the resting sidebar flat", () => {
    // The fix must be focus-visible-only: a pointer click never triggers it.
    expect(sidebarSource).not.toMatch(/(?<!\[variant=floating\]:)\bshadow-|\bring-/);
    expect(sidebarSource).not.toMatch(/(?<![-\w])focus:/);
  });
});

describe("display-math copy affordance", () => {
  it("reserves a gutter so the button never sits on the equation", () => {
    // Measured 27x13px of overlap on every display block at both widths —
    // on touch the button is permanently visible, so it covered glyphs
    // permanently. Symmetric padding keeps display math optically centered.
    expect(stylesSource).toMatch(
      /\.pk-math-display-shell \.katex-display,[\s\S]{0,120}?\.katex-display\s*\{[^}]*padding-inline:\s*calc\(var\(--control-sm\) \+ var\(--space-4\)\);/s
    );
  });

  it("grows the hit area to the house touch minimum without growing the ink", () => {
    // The box stays the small control (28), and a coarse pointer reaches 8 past it on every side: 44.
    const markdownSource = readFileSync(
      path.join(process.cwd(), "src/components/prompt-kit/markdown.tsx"),
      "utf8"
    );
    expect(markdownSource).toContain(
      'className="pk-math-copy size-(--control-sm) pointer-coarse:after:-inset-2"'
    );
    expect(tokensSource).toMatch(/--control-sm:\s*1\.75rem;/);
    // Always on show where there is no hover to wait for.
    expect(stylesSource).toMatch(
      /@media \(hover: none\)\s*\{\s*\.pk-math-copy\s*\{\s*opacity:\s*1;/
    );
  });
});
