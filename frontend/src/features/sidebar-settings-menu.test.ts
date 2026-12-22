import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const readSource = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

describe("sidebar settings menu", () => {
  it("composes a shadcn settings entry below chat history with a relevant settings dialog", () => {
    const app = readSource("src/App.tsx");
    const accountButton = readSource("src/components/chat/SidebarAccountSettingsButton.tsx");
    const deferredToaster = readSource("src/components/DeferredToaster.tsx");
    const toastLib = readSource("src/lib/toast.ts");
    const settingsDialog = readSource("src/components/AppSettingsDialog.tsx");

    expect(accountButton).toMatch(/function SidebarAccountSettingsButton/);
    expect(app).toMatch(/const LazyAppSettingsDialog = lazyNamed/);
    expect(settingsDialog).toMatch(/export function AppSettingsDialog/);
    expect(settingsDialog).toMatch(/<AvatarFallback className="text-small font-semibold">/);
    expect(settingsDialog).toMatch(/<Dialog open={open} onOpenChange={onOpenChange}>/);
    expect(settingsDialog).toMatch(/<DialogTitle[^>]*>\s*Settings\s*<\/DialogTitle>/);
    expect(settingsDialog).toMatch(/<TabsList/);
    // A few choices that apply at once are a segment, in Settings and in the account menu.
    expect(settingsDialog).toMatch(/<ToggleGroup[\s\S]{0,400}?aria-label="Appearance"/);
    expect(accountButton).toMatch(/<DropdownMenuSegment\s+aria-label="Theme"/);
    expect(deferredToaster).toMatch(/const LazyToaster = lazy/);
    expect(toastLib).toMatch(/import type \* as Sonner from "sonner";/);
    expect(app).not.toMatch(
      /import\s+\{[^}]*\b(?:Toaster|toast)\b[^}]*\}\s+from "sonner";/
    );
    expect(deferredToaster).not.toMatch(
      /import\s+\{[^}]*\b(?:Toaster|toast)\b[^}]*\}\s+from "sonner";/
    );
    expect(toastLib).not.toMatch(
      /import\s+\{[^}]*\b(?:Toaster|toast)\b[^}]*\}\s+from "sonner";/
    );
    // Settings answers on the page that was used, so nothing floats over the dialog.
    expect(settingsDialog).not.toMatch(/sonner|Toast\(|components\/ui\/alert"/);
    expect(settingsDialog).toMatch(/<Problem/);
    expect(settingsDialog).toMatch(/onLinkBisqueAccount/);
    expect(settingsDialog).toMatch(/onUnlinkBisqueAccount/);
    expect(settingsDialog).toMatch(/settings-bisque-username/);
    expect(settingsDialog).toMatch(/settings-bisque-password/);
    expect(app).toMatch(/const \[bisqueCredentialsLinked,\s*setBisqueCredentialsLinked\]/);
    expect(app).toMatch(/setBisqueCredentialsLinked\(Boolean\(session\.bisque_linked\)\)/);
    expect(app).toMatch(
      /authStatus !== "authenticated" \|\|\s*\(authMode !== "bisque" && authMode !== "workos"\) \|\|\s*!bisqueCredentialsLinked \|\|\s*!bisqueNavLinks/
    );
    expect(settingsDialog).toMatch(/const bisqueLinked = Boolean\(bisqueCredentialsLinked && authUser\)/);
    expect(app).toMatch(
      /apiClient\.searchBisqueResources\(\{\s*resourceType: "image",\s*scope: "owner",\s*limit: 1,\s*countAll: true,/s
    );
    expect(app).toMatch(/type BisqueResourceCounts/);
    expect(app).toMatch(/formatBisqueShortcutLabel/);
    expect(app).toMatch(/resourceType: "image",\s*scope: "owner",\s*limit: 1,\s*countAll: true/s);
    expect(app).toMatch(/resourceType: "dataset",\s*scope: "owner",\s*limit: 1,\s*countAll: true/s);
    expect(app).toMatch(/resourceType: "table",\s*scope: "owner",\s*limit: 1,\s*countAll: true/s);
    expect(app).toMatch(
      /formatBisqueShortcutLabel\(\s*bisqueResourceCounts\?\.image,\s*"image",\s*"images"\s*\)/s
    );
    expect(app).toMatch(
      /formatBisqueShortcutLabel\(\s*bisqueResourceCounts\?\.dataset,\s*"dataset",\s*"datasets"\s*\)/s
    );
    expect(app).toMatch(
      /formatBisqueShortcutLabel\(\s*bisqueResourceCounts\?\.table,\s*"table",\s*"tables"\s*\)/s
    );
    expect(app).not.toMatch(/<span>View Images<\/span>/);
    expect(app).not.toMatch(/<span>View Datasets<\/span>/);
    expect(app).not.toMatch(/<span>View Tables<\/span>/);
    expect(settingsDialog).toMatch(/BisQue account linked/);
    expect(settingsDialog).toMatch(/Open BisQue/);
    expect(settingsDialog).toMatch(/Unlink account/);
    expect(app + settingsDialog).not.toMatch(/successfully/i);
    const settingsLinkHandler = app.match(
      /const linkBisqueAccountFromSettings = useCallback\([\s\S]*?\n {2}\);\n\n {2}const requestAccount/
    )?.[0];
    expect(settingsLinkHandler, "Settings BisQue link handler is missing").toBeDefined();
    expect(settingsLinkHandler).toMatch(
      /const imageCount = await loadOptionalBisqueImageCount\(\(options\) =>\s*apiClient\.searchBisqueResources\(options\)\s*\)/s
    );
    expect(deferredToaster).toMatch(/<LazyToaster/);
    expect(accountButton).toMatch(/app-sidebar-user-menu/);
    expect(accountButton).toMatch(/<Avatar className="app-sidebar-account-avatar">/);
    expect(accountButton).toMatch(/label: "Dark"[\s\S]*<span>Settings<\/span>/);
    expect(app).not.toMatch(/app-theme-menu-button/);
    expect(app).toMatch(/id: "new-chat",\s*label: "New chat",/);
    // The mobile sidebar chat-search was removed by request; guard against reintroduction.
    expect(app).not.toMatch(/Search chats/);
    expect(app).not.toMatch(/mobileConversationQuery/);
    expect(accountButton).toMatch(/<Settings aria-hidden="true" \/>/);
    expect(settingsDialog).toMatch(/href="https:\/\/github\.com\/amilworks\/ultra"/);
  });

  it("draws the sidebar, the account menu and Settings with the shared parts alone", () => {
    const styles = readSource("src/styles.css");
    const sidebar = readSource("src/components/ui/sidebar.tsx");
    const settingsDialog = readSource("src/components/AppSettingsDialog.tsx");

    // Each of these was a second copy of a row, a menu, a field or a card. The part is the only authority.
    for (const copy of [
      "app-new-chat-button",
      "app-resource-browser-button",
      "app-bisque-browser-button",
      "app-bisque-link-button",
      "app-history-button",
      "app-sidebar-account-button",
      "app-sidebar-account-menu",
      "app-settings-nav-item",
      "app-settings-row",
      "app-settings-panel-heading",
      "app-settings-close-button",
      "app-settings-bisque",
    ]) {
      expect(styles, copy).not.toContain(`.${copy}`);
    }
    expect(styles).not.toMatch(/--sidebar-(eyebrow|radius-(action|menu)|item)-?/);
    expect(styles).not.toMatch(/var\(--fg\)/);

    // Rows are the control height everywhere: 36 at a desk, 44 under a thumb. The account row is a line taller.
    expect(sidebar).toMatch(/default: "h-\(--control\)"/);
    expect(sidebar).toMatch(/lg: "h-13"/);
    // One voice for every group label, in the quietest size and never heavier than the rows it names.
    expect(sidebar).toMatch(
      /data-slot="sidebar-group-label"[\s\S]{0,200}?h-7 [^"]*text-caption font-medium text-muted-foreground/
    );

    // The page list is the same row again, beside the page on a desktop and a line of tabs on a phone.
    expect(settingsDialog).toMatch(/variant=\{isPhone \? "line" : "rows"\}/);
    expect(settingsDialog).toMatch(/orientation=\{isPhone \? "horizontal" : "vertical"\}/);
    expect(settingsDialog).toMatch(/md:w-56 md:border-r md:bg-sidebar/);
    expect(settingsDialog).not.toMatch(/animate-spin|Loader/);
  });

  it("keeps the Settings dialog inside the viewport while centering on the main pane", () => {
    const styles = readSource("src/styles.css");
    const ruleMatch = styles.match(
      /\.app-settings-dialog\[data-slot="dialog-content"\]\s*\{([^}]*)\}/s
    );

    expect(ruleMatch, "settings dialog rule is missing").not.toBeNull();
    const rule = ruleMatch?.[1] ?? "";
    expect(rule).toMatch(
      /--settings-dialog-main-offset:\s*calc\(var\(--sidebar-width\) \/ 2\);/
    );
    expect(rule).toMatch(
      /--settings-dialog-width:\s*min\(55rem, calc\(100vw - 2rem\)\);/
    );

    // Folding the sidebar moves the middle of the page, and the dialog with it.
    expect(styles).toMatch(
      /body:has\(\[data-slot="sidebar"\]\[data-state="collapsed"\]\) \.app-settings-dialog\[data-slot="dialog-content"\]\s*\{[^}]*--settings-dialog-main-offset:\s*1\.75rem;/s
    );

    // 880 by 560 beside the sidebar, and never past an edge of the window.
    const desktop = styles.match(
      /@media \(min-width: 720px\)\s*\{\s*\.app-settings-dialog\[data-slot="dialog-content"\]\s*\{([^}]*)\}/s
    )?.[1];
    expect(desktop).toMatch(
      /left:\s*min\(\s*calc\(50% \+ var\(--settings-dialog-main-offset\)\),\s*calc\(100vw - \(var\(--settings-dialog-width\) \/ 2\) - 1rem\)\s*\);/s
    );
    expect(desktop).toMatch(/(?<!-)width:\s*var\(--settings-dialog-width\);/);
    expect(desktop).toMatch(/max-width:\s*var\(--settings-dialog-width\);/);
    expect(desktop).toMatch(/height:\s*min\(35rem, calc\(100dvh - 2rem\)\);/);

    // A sheet on a phone, over everything but the top edge.
    expect(styles).toMatch(
      /@media \(max-width: 719\.98px\)\s*\{\s*\.app-settings-dialog\[data-slot="dialog-content"\]\s*\{[^}]*height:\s*calc\(100dvh - var\(--control-lg\)\);/s
    );
  });

  it("offers a sidebar CTA to link BisQue and opens settings on the BisQue tab", () => {
    const app = readSource("src/App.tsx");
    const settingsDialog = readSource("src/components/AppSettingsDialog.tsx");

    // The settings dialog can be opened directly to a chosen tab.
    expect(settingsDialog).toMatch(/initialTab\?: SettingsTab;/);
    expect(settingsDialog).toMatch(/initialTab = "general"/);
    expect(settingsDialog).toMatch(/<Tabs\s+defaultValue=\{initialTab\}/);
    expect(app).toMatch(/const openSettings = useCallback\(/);
    expect(app).toMatch(/initialTab=\{settingsInitialTab\}/);
    expect(app).toMatch(/onOpenSettings: \(\) => openSettings\("general"\)/);

    // Unlinked users get a Link-BisQue CTA that jumps to the BisQue settings tab;
    // the resource counts only render once linked.
    expect(app).toMatch(
      /\.\.\.\(bisqueCredentialsLinked\s*\? \[[\s\S]*?id: "bisque-images"[\s\S]*?\]\s*: \[\s*\{\s*id: "bisque-link",\s*label: "Link BisQue account",[^}]*onSelect: \(\) => openSettings\("bisque"\),/
    );

    // The BisQue settings tab is decluttered: keep the why/login, drop the
    // redundant production/shortcut/Ultra-panel sections.
    expect(settingsDialog).toMatch(/Link your account once\. Ultra can then search, open and analyze your BisQue/);
    expect(settingsDialog).not.toMatch(/BisQue production/);
    expect(settingsDialog).not.toMatch(/Ultra panels/);
    expect(settingsDialog).not.toMatch(/app-settings-link-grid/);
  });
});
