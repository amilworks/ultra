import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const read = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const app = read("src/App.tsx");
const composer = read("src/components/composer/Composer.tsx");
const menuContent = read("src/components/composer/ComposerMenuContent.tsx");
const styles = read("src/styles.css");

describe("composer intelligence selector", () => {
  it("keeps one labelled intelligence control beside the send actions", () => {
    expect(app).toMatch(/type ComposerIntelligenceMode = "high" \| "pro";/);
    expect(app).toMatch(/const activeComposerIntelligenceMode: ComposerIntelligenceMode =/);
    expect(app).toMatch(/const handleSelectComposerIntelligenceMode = useCallback/);
    expect(app).toMatch(/mode=\{activeComposerIntelligenceMode\}/);
    expect(app).toMatch(/onChangeMode=\{handleSelectComposerIntelligenceMode\}/);

    expect(composer.match(/data-testid="composer-mode-tag"/g)).toHaveLength(1);
    expect(composer).toMatch(/aria-label=\{`Intelligence: \$\{modeLabel\}`\}/);
    expect(composer).toMatch(/<DropdownMenuLabel>Intelligence<\/DropdownMenuLabel>/);
    expect(composer).toMatch(/data-intelligence-mode="pro"/);
    // The shared menu, the shared radio rows, and one check at the end of the row.
    expect(composer).toMatch(
      /<DropdownMenuLabel>Intelligence<\/DropdownMenuLabel>\s*<DropdownMenuRadioGroup\s+aria-label="Intelligence"/
    );
    expect(composer.match(/<Check className="ml-auto text-foreground" aria-hidden="true" \/>/g)).toHaveLength(2);
    const actionsStart = composer.indexOf('<div className="composer-end">');
    expect(actionsStart).toBeGreaterThan(-1);
    const modePosition = composer.indexOf("{modeTag}", actionsStart);
    expect(modePosition).toBeGreaterThan(actionsStart);
    expect(modePosition).toBeLessThan(composer.indexOf('aria-label="Send prompt"', actionsStart));
    // The old toolbar selector and slim echo are gone: exactly one control.
    expect(app).not.toMatch(/composer-intelligence-selector|composer-slim-intelligence-trigger/);
    expect(composer).not.toMatch(/composer-intelligence-selector|composer-slim-intelligence-trigger/);

    // The trigger is the shared ghost button and the menu is the shared menu:
    // the composer only keeps it from animating, and never paints it.
    expect(composer).toMatch(/variant="ghost"\s+className="composer-tag gap-1 text-muted-foreground aria-expanded:text-foreground"/);
    expect(menuContent).toContain("composer-control-menu");
    const menuRules = [...styles.matchAll(/([^{}]*\.composer-control-menu\b[^{}]*)\{([^}]*)\}/g)];
    expect(menuRules.length).toBeGreaterThan(0);
    for (const [, , body] of menuRules) {
      expect(body).not.toMatch(/background|border|box-shadow|font|padding|color/);
    }
    expect(styles).toMatch(/\.composer-control-menu\s*\{\s*animation:\s*none;\s*\}/);
    expect(styles).not.toMatch(/@keyframes app-composer-pro-sheen/);
    expect(styles).not.toMatch(/\.composer-pro-button/);
  });

  it("introduces Pro on Home with one line in the flow, and never over the composer", () => {
    // The composer knows nothing of announcements.
    expect(composer).not.toMatch(/ProNotice|proIntro|OneTimeNotice/);
    expect(app).toMatch(/const proNoticeActive = proModeIntroEligible && newChatLandingActive;/);
    expect(app).toMatch(/onTryPro=\{\(\) => handleSelectComposerIntelligenceMode\("pro"\)\}/);
    // One element, handed to the greeting on a phone and to the starters on a desktop.
    expect(app.match(/<ProNotice\b/g)).toHaveLength(1);
    expect(app).toMatch(/notice=\{isPhoneView \? welcomeNotice : null\}/);
    expect(app).toMatch(/<WelcomeStarters\s+notice=\{proNotice\}/);
    expect(app).not.toContain('className="composer-pro-intro"');
    expect(styles).not.toContain(".one-time-notice");
    expect(styles).not.toContain(".composer-pro-intro");
  });
});
