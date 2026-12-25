/**
 * Welcome stage — the empty-chat composition contract.
 *
 * On an empty, hydrated DESKTOP chat, question + composer + what else to do render
 * as one centered cluster: the primary action sits where the eye lands, not
 * docked a viewport away. The first send drops the flag (the optimistic
 * message makes messages.length > 0) and the same composer instance re-docks
 * by reflow — never by remount, so the draft and focus survive. Phones keep
 * their own composer-forward hero (thumb reach wants the dock).
 */

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const styles = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const tokens = readFileSync(path.join(process.cwd(), "src/tokens.css"), "utf8");
const welcomeSource = readFileSync(
  path.join(process.cwd(), "src/components/chat/Welcome.tsx"),
  "utf8"
);

const blockFrom = (start: string, end: string): string => {
  const startIndex = appSource.indexOf(start);
  expect(startIndex, `missing block: ${start.slice(0, 60)}`).toBeGreaterThan(-1);
  const endIndex = appSource.indexOf(end, startIndex);
  expect(endIndex, `unterminated block: ${start.slice(0, 60)}`).toBeGreaterThan(startIndex);
  return appSource.slice(startIndex, endIndex + end.length);
};

describe("the welcome stage flag", () => {
  it("shares empty-chat identity across layouts while the centered stage stays desktop-only", () => {
    const landingFlag = blockFrom("const newChatLandingActive =", ";");
    expect(landingFlag).toContain('activePanel === "chat"');
    expect(landingFlag).toContain("activeConversationHydrated");
    expect(landingFlag).toContain("activeMessages.length === 0");

    const welcomeFlag = blockFrom("const welcomeStageActive =", ";");
    expect(welcomeFlag).toContain("newChatLandingActive");
    expect(welcomeFlag).toContain("!isPhoneView");
  });

  it("rides the main shell as a data attribute the CSS keys on", () => {
    expect(appSource).toContain(
      'data-welcome-stage={welcomeStageActive ? "true" : undefined}'
    );
  });

  it("keeps the composer expanded on the welcome stage — no idle pill under the hero", () => {
    // Both collapse attributes must be suppressed while the composer is the
    // welcome stage's primary element.
    // The composer learns about the stage as a prop, and its state model
    // treats the welcome stage as "composing" — never the resting line.
    expect(appSource).toMatch(/welcomeStage=\{welcomeStageActive\}/);
    const model = readFileSync(
      path.join(process.cwd(), "src/components/composer/composerModel.ts"),
      "utf8"
    );
    expect(model).toMatch(/inputs\.welcomeStage\s*\) \{\s*return "composing";/);
  });
});

describe("the centered-cluster layout", () => {
  it("centers with `safe` and never fights the report-canvas grid", () => {
    expect(styles).toMatch(
      /\.app-main-shell\[data-welcome-stage="true"\]:not\(\[data-report-canvas\]\)\s*\{[^}]*justify-content:\s*safe center;/s
    );
    expect(styles).toMatch(
      /\.app-main-shell\[data-welcome-stage="true"\]:not\(\[data-report-canvas\]\)\s+\.chat-stage-scroller\s*\{[^}]*flex:\s*0 1 auto;/s
    );
  });

  it("lays out what stands under the composer and paints none of it", () => {
    const starters = styles.match(/\.welcome-starters\s*\{[^}]*\}/s)?.[0];
    expect(starters).toBeTruthy();
    expect(starters).toContain("gap: var(--space-8);");
    expect(starters).toContain("align-items: center;");
    // Every button there is the shared one, so its look and its focus are too.
    expect(styles).not.toMatch(/\.welcome-(?:starter-chip|starting-point)/);
    for (const [, body] of styles.matchAll(/\.welcome-(?:starters|resume-mobile)[^{]*\{([^}]*)\}/g)) {
      expect(body).not.toMatch(/background|border|color|font|box-shadow|#[0-9a-fA-F]{3,8}/);
    }
    expect(welcomeSource).not.toMatch(/<button\b/);
  });

  it("takes the question away on a phone while a list opens over it, and keeps its place", () => {
    const phone = styles.slice(styles.indexOf("/* The composer is docked on a phone, so the question"));
    const rule = phone.match(/^[\s\S]*?\n\}\n/)?.[0] ?? "";
    expect(rule).toContain("@media (max-width: 719.98px)");
    expect(rule).toMatch(
      /body:has\(\.composer-popover\) \.welcome-greeting \{\s*visibility: hidden;\s*\}/
    );
    // Every list that opens from the text is that popover; the desktop greeting is beside it.
    expect(
      readFileSync(path.join(process.cwd(), "src/components/composer/Composer.tsx"), "utf8").match(
        /className="composer-popover/g
      )
    ).toHaveLength(1);
    expect(styles.match(/:has\(\.composer-popover\)/g)).toHaveLength(1);
  });

  it("keeps the scientific field subordinate to the question", () => {
    expect(styles).toMatch(
      /\.meridian-field\s*\{[^}]*width:\s*min\(39rem, 88%\);[^}]*height:\s*clamp\(82px, 13vh, 142px\);[^}]*opacity:\s*0\.82;/s
    );
  });

  it("uses a restrained typographic hierarchy for the welcome prompt", () => {
    expect(styles).toMatch(/\.welcome-question\s*\{[^}]*font:\s*var\(--type-display\);/s);
    expect(tokens).toMatch(/--type-display:\s*300 1\.625rem\/2rem/);
    // The greeting over it is a body line in muted, on a desktop and a phone.
    expect(welcomeSource).toContain(
      '<p className="text-body text-muted-foreground">Welcome back, {name}</p>'
    );
  });

  it("keeps history at full ink on the welcome stage", () => {
    // It used to rest at 62%, which took the group labels down to 2.4:1.
    expect(styles).not.toMatch(/\.app-sidebar-history-scroll[^{]*\{[^}]*opacity/);
  });
});

describe("starter chips", () => {
  const starters = () => blockFrom("<WelcomeStarters\n", "/>");

  it("shows one contextual resume-or-continue action and tucks generic starts behind a menu", () => {
    expect(appSource).toMatch(/\{welcomeStageActive \? \(\s*<WelcomeStarters\n/);
    expect(starters()).toContain("primaryAction={welcomePrimaryAction}");
    expect(welcomeSource.match(/<WelcomeResumeButton\b/g)).toHaveLength(1);
    expect(welcomeSource).toContain("data-kind={action.kind}");
    expect(welcomeSource.match(/\{ label: "[^"]+", icon: \w+, onSelect: \w+ \}/g)).toHaveLength(3);
  });

  it("wires every choice to a REAL destination — live state, not canned copy", () => {
    // Resume or Continue uses the same conversation-opening path as history.
    expect(starters()).toContain("onOpenConversation={openConversationById}");
    // The dashboard choice drafts into the composer and focuses it.
    expect(starters()).toContain("onDraftDashboard={startDashboardDraft}");
    // Lens is the same navigation the sidebar performs.
    expect(starters()).toContain("onOpenLens={openScientificViewerPanel}");
    // First-use accounts can connect their scientific library in place.
    expect(starters()).toContain(
      'onConnectBisque={bisqueCredentialsLinked ? undefined : () => openSettings("bisque")}'
    );
  });

  it("only offers Continue when a real prior conversation exists", () => {
    const source = blockFrom("const welcomeStarterConversation = useMemo(", ");");
    expect(source).toContain("item.id !== activeConversationId");
    expect(source).toContain("item.title.trim().length > 0");
    // Continue is the fallback only when no resumable run or draft outranks it.
    const primary = blockFrom(
      "const welcomePrimaryAction = useMemo<",
      "[conversations, welcomeResumeTarget, welcomeStarterConversation]);"
    );
    expect(primary).toContain("if (welcomeResumeTarget)");
    expect(primary).toContain("return welcomeStarterConversation");
    expect(primary).toContain('kind: "continue"');
  });

  it("expands first-use starting points without an onboarding modal", () => {
    expect(starters()).toContain(
      'firstUse={historyListState === "ready" && historyItems.length === 0}'
    );
    expect(appSource).not.toContain("WelcomeOnboardingDialog");
  });

  it("drafts the dashboard prompt instead of auto-sending anything", () => {
    const draft = blockFrom("const startDashboardDraft = useCallback", "]);");
    expect(draft).toContain("setActivePromptValue(");
    expect(draft).toContain("focusComposerTextarea()");
    expect(draft).not.toContain("handleSubmit");
  });
});

describe("the task-first welcome contract", () => {
  it("keeps account analytics out of the New Chat canvas", () => {
    expect(blockFrom("<WelcomeGreeting\n", "\n          />")).not.toMatch(/usage/i);
    expect(blockFrom("<WelcomeStarters\n", "/>")).not.toMatch(/usage/i);
    expect(welcomeSource).not.toMatch(/usage/i);
    expect(appSource).not.toContain("useBlankChatTokenUsage");
  });

  it("does not retain dead welcome-usage chrome", () => {
    expect(styles).not.toContain(".welcome-usage-disclosure");
    expect(styles).not.toContain(".welcome-usage-link");
    expect(styles).not.toContain(".blank-chat-usage-panel");
  });
});
