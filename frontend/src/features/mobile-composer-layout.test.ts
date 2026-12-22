import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const read = (relativePath: string): string =>
  readFileSync(path.join(process.cwd(), relativePath), "utf8");

const appSource = read("src/App.tsx");
const composerSource = read("src/components/composer/Composer.tsx");
const stylesSource = read("src/styles.css");

describe("mobile composer layout", () => {
  it("wires scroll-away state to the composer's read mode", () => {
    expect(appSource).toMatch(/const \[composerScrolledAway,\s*setComposerScrolledAway\]/);
    expect(appSource).toMatch(/onScrolledAwayChange=\{setComposerScrolledAway\}/);
    expect(appSource).toMatch(/readMode=\{composerScrolledAway\}/);
    expect(appSource).toMatch(/phone=\{isPhoneView\}/);
  });

  it("gives phones a taller bar with 44px controls", () => {
    const phone = stylesSource.match(
      /@media \(max-width:\s*640px\)\s*\{\s*\.composer\s*\{([^}]*)\}/
    )?.[1];
    expect(phone).toBeDefined();
    expect(phone).toMatch(/--composer-bar:\s*3rem;/);
    expect(stylesSource).toMatch(/\.composer-note-picker\s*\{\s*--composer-control:\s*2\.75rem;\s*--composer-row:\s*2\.75rem;/);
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
    expect(stylesSource).toMatch(/\.composer-menu\s*\{[^}]*background:\s*var\(--composer-raised\);/s);
    expect(stylesSource).toMatch(
      /\.composer-menu-list\s*\{[^}]*min-height:\s*0;[^}]*overflow-y:\s*auto;/s
    );
  });
});
