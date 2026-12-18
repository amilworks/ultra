import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

describe("post-authentication landing", () => {
  it("opens a clean New Chat when the URL does not name a conversation", () => {
    const start = appSource.indexOf("const targetConversationId = readConversationIdFromLocation();");
    const end = appSource.indexOf("setConversationsHydrated(true);", start);
    const bootstrap = appSource.slice(start, end);

    expect(start).toBeGreaterThan(-1);
    expect(end).toBeGreaterThan(start);
    expect(bootstrap).toContain("const shouldOpenNewChat = !targetConversationId;");
    expect(bootstrap).toContain(
      "const landingConversation = shouldOpenNewChat ? createConversationState() : null;"
    );
    expect(bootstrap).toMatch(/if\s*\(\s*targetConversationId\s*&&/);
    expect(bootstrap).toContain("if (landingConversation)");
  });

  it("keeps deep links authoritative and never publishes the blank landing id", () => {
    expect(appSource).toContain("shouldExposeConversationInUrl(urlConversation)");
    expect(appSource).toContain("readConversationIdFromLocation()");
    expect(appSource).toContain("prependResolvedConversation(");
  });

  it("starts a new investigation in High mode so Pro remains an explicit choice", () => {
    const start = appSource.indexOf("const createConversationState = ()");
    const end = appSource.indexOf("const toMillis =", start);
    const factory = appSource.slice(start, end);

    expect(factory).toContain("composerWorkflowPreset: null");
    expect(factory).not.toContain("PRO_MODE_COMPOSER_WORKFLOW_PRESET");
  });

  it("offers phones the resume chip the desktop welcome stage shows", () => {
    // The phone landing skips the welcome stage, so this chip is the only
    // landing path back to an active run or an unsent draft on a phone.
    const start = appSource.indexOf(
      '{newChatLandingActive && isPhoneView && welcomePrimaryAction?.kind === "resume" ? ('
    );
    const end = appSource.indexOf(") : null}", start);
    const chip = appSource.slice(start, end);

    expect(start).toBeGreaterThan(-1);
    expect(end).toBeGreaterThan(start);
    // Below the docked composer, like the desktop stage's starter row.
    expect(start).toBeGreaterThan(appSource.indexOf('className="app-composer-shell '));
    expect(chip).toContain('className="welcome-resume-mobile"');
    expect(chip).toContain("openConversationById(welcomePrimaryAction.conversationId)");
    expect(stylesSource).toMatch(
      /\.welcome-resume-mobile \.welcome-starter-chip\s*\{[^}]*min-height:\s*2\.75rem;/
    );
  });

  it("hides the phone resume chip while typing without moving the composer", () => {
    // Unmounting the chip on the first keystroke would drop the docked
    // composer above it by the chip's height, so the draft only hides it:
    // the box stays, and the hidden chip is inert.
    const start = appSource.indexOf(
      '{newChatLandingActive && isPhoneView && welcomePrimaryAction?.kind === "resume" ? ('
    );
    const chip = appSource.slice(start, appSource.indexOf(") : null}", start));

    expect(start).toBeGreaterThan(-1);
    expect(chip).not.toContain("!activePrompt.trim()");
    expect(chip).toContain('data-hidden={activePrompt.trim() ? "true" : undefined}');
    expect(chip).toContain("inert={activePrompt.trim().length > 0}");
    expect(stylesSource).toMatch(
      /\.welcome-resume-mobile\[data-hidden="true"\]\s*\{\s*visibility:\s*hidden;\s*\}/
    );
  });
});
