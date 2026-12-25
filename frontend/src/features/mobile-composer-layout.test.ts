import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const read = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const appSource = read("src/App.tsx");
const composerSource = read("src/components/composer/Composer.tsx");
const stylesSource = read("src/styles.css");
const tokensSource = read("src/tokens.css");

describe("mobile composer layout", () => {
  it("wires scroll-away state to the composer's read mode", () => {
    expect(appSource).toMatch(/const \[composerScrolledAway,\s*setComposerScrolledAway\]/);
    expect(appSource).toMatch(/onScrolledAwayChange=\{setComposerScrolledAway\}/);
    expect(appSource).toMatch(/readMode=\{composerScrolledAway\}/);
    expect(appSource).toMatch(/phone=\{isPhoneView\}/);
  });

  it("gives phones 44px controls and rows from the form tokens", () => {
    expect(tokensSource).toMatch(/--control-lg:\s*2\.75rem;/);
    expect(tokensSource).toMatch(
      /@media \(max-width: 719\.98px\), \(pointer: coarse\)\s*\{\s*:root\s*\{[^}]*--control:\s*var\(--control-lg\);/s
    );
    // The bar is tall enough for them at every width, so it never changes height.
    expect(stylesSource).toMatch(/\.composer-bar\s*\{[^}]*height:\s*var\(--control-lg\);/s);
    expect(stylesSource).toMatch(/\.composer-menu-row\s*\{[^}]*min-height:\s*var\(--control\);/s);
    // A field under 16px makes a phone zoom the page.
    expect(stylesSource).toMatch(/\.composer-menu-search\s*\{[^}]*font-size:\s*var\(--entry-size\);/s);
    const attach = read("src/components/composer/ComposerAttachMenu.tsx");
    expect(attach).toContain("max-md:w-(--control)");
    expect(attach).toMatch(/<span className="max-md:hidden">Attach<\/span>/);
    expect(composerSource).toMatch(/data-layout=\{phone \? "phone" : "desktop"\}/);
  });

  it("raises the composer above transcript controls while a menu or the picker is open", () => {
    expect(composerSource).toMatch(/data-menu-open=\{menuOpen \|\| mentionOpen \|\| controlMenuOpen \? "true" : undefined\}/);
    expect(appSource).toMatch(/menuOpen=\{slashMenuOpen \|\| composerResourcePickerOpen\}/);
    expect(stylesSource).toMatch(/\.composer\[data-menu-open="true"\]\s*\{\s*z-index:\s*var\(--layer-nav\);/);
  });

  it("keeps the touch picker in the shared collision-aware menu surface", () => {
    expect(composerSource).toMatch(/variant=\{phone \? "sheet" : "popover"\}/);
    expect(composerSource).toContain("<PopoverPrimitive.Portal>");
    expect(composerSource).toMatch(/collisionPadding=\{12\}/);
    expect(composerSource).toMatch(/\{menuOpen \? menus : picker\}/);
    expect(stylesSource).not.toMatch(/\.composer-menus\s*\{[^}]*\bheight:\s*0;/s);
    expect(stylesSource).toMatch(
      /\.composer-popover\s*\{[^}]*max-height:[^;}]*var\(--radix-popover-content-available-height\)/s
    );
    expect(stylesSource).toMatch(
      /\.composer-menu\s*\{[^}]*border-radius:\s*var\(--radius-card\);[^}]*background:\s*var\(--bg-raised\);[^}]*box-shadow:\s*var\(--shadow\);/s
    );
    expect(stylesSource).toMatch(
      /\.composer-menu-list\s*\{[^}]*min-height:\s*0;[^}]*overflow-y:\s*auto;/s
    );
  });
});
