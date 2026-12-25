import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const readSource = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const appSource = readSource("src/App.tsx");
const composerSource = readSource("src/components/composer/Composer.tsx");
const tipSource = readSource("src/components/ui/tooltip.tsx");
const buttonSource = readSource("src/components/ui/button.tsx");

const sendTip = composerSource.slice(
  composerSource.indexOf('<Tip label="Send"'),
  composerSource.indexOf("</Tip>", composerSource.indexOf('<Tip label="Send"'))
);

describe("composer send tooltip contract", () => {
  it("shares the exact disabled predicate across one real send button and its tooltip", () => {
    expect(appSource).toMatch(/submitDisabled=\{composerSubmitDisabled\}/);
    expect(composerSource.match(/aria-label="Send prompt"/g)).toHaveLength(1);
    expect(sendTip.match(/<Button\b/g)).toHaveLength(1);
    expect(sendTip).toContain('type="submit"');
    expect(sendTip).toContain("disabled={submitDisabled}");
    expect(sendTip).toContain('aria-label="Send prompt"');
    expect(sendTip).not.toContain("title=");
  });

  it("keeps the tip around the button when it is disabled, and silent then", () => {
    // Wrapping only an enabled button would mount a new one with the first
    // letter of a draft, and drop a press that had already begun.
    expect(composerSource).not.toMatch(/submitDisabled \? [^:]*<(?:Button|Tip)/);
    // A disabled button takes no pointer and no focus, so nothing opens its tip.
    expect(buttonSource).toContain("disabled:pointer-events-none");
    expect(tipSource).toMatch(/<TooltipTrigger asChild/);
  });

  it("shows the word and the key, and hides both from the accessible name", () => {
    expect(composerSource).toMatch(/<Tip label="Send" shortcut="↵">/);
    expect(sendTip).toContain('aria-keyshortcuts="Enter"');
    expect(tipSource).toMatch(/aria-hidden/);
  });

  it("preserves form-submit and plain Enter send paths", () => {
    expect(composerSource).toMatch(/<form\s+className="composer"/);
    expect(composerSource).toMatch(/onSubmit=\{\(event\) => \{\s*event\.preventDefault\(\);\s*if \(!hydrated \|\| running \|\| submitDisabled\) \{\s*return;\s*\}\s*props\.onSubmit\(\);/);
    expect(composerSource).toMatch(/if \(!state\.submitDisabled\) \{\s*state\.onSubmit\(\);\s*\}\s*return true;\s*\}, \[\]\);/);
  });

  it("draws no tooltip of its own", () => {
    expect(readSource("src/styles.css")).not.toMatch(/\.app-composer-(?:submit-)?tooltip/);
    expect(composerSource).not.toMatch(/<Tooltip(?:Trigger|Content)?\b/);
  });
});
