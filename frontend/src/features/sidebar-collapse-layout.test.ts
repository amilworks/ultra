/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { tokenValue } from "@/test/cssTokens";

const appSource = readFileSync(path.join(process.cwd(), "src/App.tsx"), "utf8");
const collapsedRailSource = readFileSync(
  path.join(process.cwd(), "src/components/chat/CollapsedSidebarRail.tsx"),
  "utf8"
);
const runningStatusSource = readFileSync(
  path.join(process.cwd(), "src/components/chat/RunningStatusPill.tsx"),
  "utf8"
);
const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const sidebarPartSource = readFileSync(
  path.join(process.cwd(), "src/components/ui/sidebar.tsx"),
  "utf8"
);

describe("sidebar collapse layout", () => {
  it("wires the desktop sidebar to the collapsed icon rail", () => {
    expect(collapsedRailSource.includes("function CollapsedSidebarRail")).toBe(true);
    expect(collapsedRailSource.includes('aria-label="Collapsed navigation"')).toBe(true);
    expect(appSource.includes('collapsible="icon"')).toBe(true);
    expect(appSource.includes("<CollapsedSidebarRail")).toBe(true);
    expect(appSource.includes("onOpenRecent={openHistoryItem}")).toBe(true);
    expect(appSource.includes("const collapsedRecentItems")).toBe(true);
  });

  it("never calls an account empty while its chats are on the way or did not arrive", () => {
    // What each state says is held in HistoryListStatus.test.tsx. Both forms of the sidebar draw it.
    expect(appSource).toMatch(
      /const historyListState: HistoryListState =\s*conversationListFailure !== null \? "failed" : conversationsHydrated \? "ready" : "loading";/
    );
    expect(appSource).toContain("<HistoryListStatus state={historyListState} />");
    expect(appSource).toContain("recentsState={historyListState}");
    expect(collapsedRailSource).toContain("<HistoryListStatus state={recentsState} />");
    expect(`${appSource}${collapsedRailSource}`).not.toMatch(/>\s*No chats yet/);
    expect(appSource.match(/setConversationListFailure\(normalizeApiError\(error\)\)/g)).toHaveLength(1);
    expect(appSource.match(/setConversationListFailure\(null\)/g)).toHaveLength(1);
  });

  it("says once that the chats did not load: in the open sidebar, else in the page", () => {
    expect(appSource).toMatch(
      /conversationListFailure !== null && newChatLandingActive && \(isPhoneView \|\| !sidebarOpen\)/
    );
    // The server's words are folded under Details, and nothing prints them in the open.
    expect(appSource).toMatch(/title: "Couldn’t load your chats",\s*details: conversationListFailure,/);
    expect(appSource).not.toMatch(/`Failed to |"Failed to /);
  });

  it("draws the rail only where it can be seen, and nothing of the sidebar on a key", () => {
    expect(appSource).toMatch(/\{isPhoneView \? null : \(\s*<CollapsedSidebarRail/);
    // One handler that changes with every key undoes the memo of every row.
    for (const [name, end] of [
      ["requestConversationDelete", "\\[\\]\\s*\\)"],
      ["startConversationRename", "\\[conversationDeletingById, conversationRenamingById\\]\\s*\\)"],
      ["copyConversationLink", "\\[copyOrSay\\]\\)"],
      ["copyConversationId", "\\[copyOrSay\\]\\)"],
      ["openHistoryItem", "\\[openConversationById\\]\\s*\\)"],
    ]) {
      expect(appSource).toMatch(new RegExp(`const ${name} = useCallback\\([\\s\\S]{0,700}?${end};`));
    }
    expect(appSource).toMatch(/const sidebarPlaces = useMemo\(/);
    expect(appSource).toMatch(/const bisquePlaces = useMemo\(/);
    expect(appSource).toMatch(/const accountMenuProps = useMemo\(/);
    expect(appSource).toContain("account={compactAccountButton}");
  });

  it("keeps the reference rail motion and task-first blank chat", () => {
    expect(tokenValue("light", "--motion-sidebar")).toBe("280ms");
    // The words fold away and nothing else moves: the frame takes the sidebar's own time, and the rail and
    // the open sidebar trade places by opacity alone.
    expect(sidebarPartSource.match(/duration-\(--motion-sidebar\)/g)).toHaveLength(2);
    expect(sidebarPartSource).not.toMatch(/duration-\d|ease-linear/);
    const railShown = stylesSource.match(
      /\[data-slot="sidebar"\]\[data-collapsible="icon"\] \.app-collapsed-sidebar-rail\s*\{([^}]*)\}/s
    )?.[1];
    expect(railShown).toMatch(/opacity:\s*1;/);
    expect(railShown).toMatch(/visibility:\s*visible;/);
    expect(railShown).not.toMatch(/transform/);
    expect(appSource.includes("<UserTokenUsagePanel")).toBe(false);
    expect(appSource.includes('onOpenUsage: () => openSettings("usage")')).toBe(true);
    // Soft well keeps one invitation everywhere, the welcome stage included.
    expect(
      readFileSync(path.join(process.cwd(), "src/components/composer/composerModel.ts"), "utf8")
    ).toContain('return "Ask Ultra…";');
    expect(appSource).toMatch(/\{welcomeStageActive \? \(\s*<WelcomeStarters/);
    expect(appSource.includes('const welcomeHeadline = "What are you working on?";')).toBe(false);
    expect(appSource.includes("Santa Barbara weather")).toBe(false);
    expect(stylesSource).toMatch(/\.welcome-greeting\s*\{/);
    expect(stylesSource).toMatch(/\.app-shell-brand\s*\{[^}]*font-weight:\s*400;/s);
  });

  it("makes the sidebar brand a ghost new-chat button", () => {
    expect(appSource).toMatch(
      /<Button\s+type="button"\s+variant="ghost"\s+className="app-sidebar-brand-button[^"]*"\s+onClick=\{createNewConversation\}/s
    );
    expect(appSource).toMatch(/aria-label="Start a new chat"/);
    // The shared ghost button draws it: no rule of its own.
    expect(stylesSource).not.toContain(".app-sidebar-brand-button");
  });

  it("marks running sidebar chats with the point of light, not a spinner", () => {
    // SUPERSESSION, on purpose: this test previously pinned CircularLoader
    // (and rejected a "beacon" dot). Meridian reverses that decision as a
    // design rule — the product's one reserved accent, brass, marks a running
    // instrument with LIGHT rather than motion. The dot breathes (opacity),
    // never spins, and holds still under prefers-reduced-motion.
    expect(runningStatusSource.includes("running-status-point")).toBe(true);
    expect(runningStatusSource.includes("CircularLoader")).toBe(false);
    expect(stylesSource.includes(".running-status-point")).toBe(true);
    expect(stylesSource).toMatch(
      /\.running-status-pill\s*\{[^}]*--running-status-ink:\s*var\(--accent-live\);/s
    );
    // The old per-theme ink overrides are gone — the brass token themes itself.
    expect(stylesSource).not.toMatch(/\.dark \.running-status-pill/);
  });

  it("keeps Lens on the original sidebar icon with active-only top-layer fill", () => {
    expect(appSource.includes("LensSidebarIcon")).toBe(true);
    expect(stylesSource).toMatch(/\.app-lens-sidebar-icon\[data-lens-icon="active"\]/);
    expect(stylesSource).toMatch(
      /\[data-nav\]\[data-active="true"\]:hover\s+\.app-lens-sidebar-icon\[data-lens-icon="active"\]\s*>\s*path:first-of-type\s*\{[^}]*fill:\s*currentColor;/s
    );
    expect(stylesSource).not.toMatch(/@keyframes app-lens-active-hover/);
    expect(stylesSource).not.toMatch(/app-lens-active-hover/);
  });

  it("keeps a mobile-visible trigger for the sidebar sheet", () => {
    expect(appSource).toMatch(/className="app-mobile-shell-bar md:hidden"/);
    expect(appSource).toMatch(/className="app-mobile-sidebar-trigger"/);
    expect(appSource).toMatch(/aria-label="Open navigation"/);
    // Menu, name, one action: the middle column gives way first, and both ends are 44.
    expect(stylesSource).toMatch(/\.app-mobile-shell-bar\s*\{[^}]*height:\s*var\(--frame-phone-header\);/s);
    expect(stylesSource).toMatch(
      /\.app-mobile-shell-bar\s*\{[^}]*grid-template-columns:\s*var\(--control-lg\) minmax\(0, 1fr\) var\(--control-lg\);/s
    );
    // In the drawer the whole list scrolls as one, and the account row under it stays put.
    expect(appSource).toMatch(
      /className="app-sidebar-history-scroll [^"]*\bmax-md:flex-none max-md:overflow-visible"/
    );
    expect(appSource).toMatch(
      /<\/SidebarContent>\s*<SidebarAccountSettingsButton \{\.\.\.accountMenuProps\} \/>\s*<\/Sidebar>/
    );
    expect(stylesSource).toMatch(
      /@media \(min-width:\s*720px\)\s*\{[^}]*\.app-mobile-shell-bar\s*\{[^}]*display:\s*none;/s
    );
  });
});
