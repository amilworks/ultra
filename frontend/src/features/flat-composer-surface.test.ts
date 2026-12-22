import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

/* Soft well stays stable through focus, content changes, and running. */
const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
const composerSource = readFileSync(
  path.join(process.cwd(), "src/components/composer/Composer.tsx"),
  "utf8"
);

const rule = (selector: string): string => {
  const start = stylesSource.indexOf(`${selector} {`);
  expect(start, `missing rule ${selector}`).toBeGreaterThan(-1);
  return stylesSource.slice(start, stylesSource.indexOf("}", start));
};

describe("the composer bar", () => {
  it("keeps one softly inset surface through rest, composition, and running", () => {
    const card = rule(".composer-card");
    expect(card).toMatch(/border:\s*1px solid transparent;/);
    expect(card).toMatch(/border-radius:\s*var\(--composer-radius\);/);
    expect(card).toMatch(/background:\s*var\(--composer-surface\);/);
    expect(card).toMatch(/box-shadow:\s*none;/);
    expect(stylesSource).not.toMatch(
      /\.composer\[data-stage="(?:rest|composing|running)"\] \.composer-card[^}]*\{[^}]*(?:background|box-shadow):/s
    );
    expect(stylesSource).not.toContain("--composer-shell-shadow");
  });

  it("keeps one stable control bar in every writing state", () => {
    expect(rule(".composer")).toMatch(/--composer-bar:\s*2\.75rem;/);
    const bar = rule(".composer-bar");
    expect(bar).toMatch(/align-items:\s*center;/);
    expect(bar).toMatch(/height:\s*var\(--composer-bar\);/);
    expect(rule(".composer-control")).toMatch(/height:\s*var\(--composer-control\);/);
    // No control ever bottom-anchors to a growing text block.
    expect(stylesSource).not.toMatch(/\.composer-bar\s*\{[^}]*align-items:\s*flex-end/s);
  });

  it("keeps the writing area visible at ordinary rest and above its controls", () => {
    const text = rule(".composer-text");
    expect(text).toMatch(/max-height:\s*240px;/);
    expect(text).toMatch(/overflow-y:\s*auto;/);
    expect(text).toMatch(/padding:\s*0 0\.125rem 0\.5rem;/);
    expect(text).toMatch(/font-size:\s*var\(--font-size-reading\);/);
    const closed = rule('.composer[data-read-mode="true"] .composer-text');
    expect(closed).toMatch(/max-height:\s*0;/);
    expect(closed).toMatch(/opacity:\s*0;/);
    expect(stylesSource).not.toContain('.composer[data-stage="rest"] .composer-text');
    expect(composerSource).toMatch(/<div className="composer-text">/);
    expect(composerSource).toMatch(/<div className="composer-bar">/);
    // The bar renders after the text block: text above, controls beneath.
    expect(composerSource.indexOf('<div className="composer-text">')).toBeLessThan(
      composerSource.indexOf('<div className="composer-bar">')
    );
    const beforeText = composerSource.slice(
      composerSource.indexOf('className="composer-card"'),
      composerSource.indexOf('<div className="composer-text">')
    );
    expect(beforeText).toContain("className={statusClass}");
    const status = rule(".composer-status");
    expect(status).toMatch(/white-space:\s*normal;/);
    expect(status).not.toMatch(/overflow:\s*hidden|text-overflow:\s*ellipsis/);
  });

  it("marks focus at the existing neutral boundary without changing geometry", () => {
    expect(stylesSource).not.toMatch(/\.composer-card:focus-within\s*\{/);
    const focus = rule(".composer-card:has(.composer-editor:focus-visible)");
    expect(focus).toMatch(/border-color:\s*var\(--composer-well-focus\);/);
    expect(focus).not.toMatch(/padding|border-width|background|box-shadow/);
  });

  it("marks a file drop along the same neutral boundary", () => {
    const drag = rule(".pk-file-upload-drag .composer-card");
    expect(drag).toMatch(/border-color:\s*var\(--composer-ink\);/);
    expect(drag).not.toMatch(/outline|inset 0 0 0/);
  });

  it("uses sentence-case controls and keeps Send as the ink action", () => {
    const tag = rule(".composer-tag");
    expect(tag).toMatch(/font-family:\s*(?:inherit|var\(--font-sans\));/);
    expect(tag).toMatch(/background:\s*transparent;/);
    expect(tag).not.toMatch(/text-transform:\s*uppercase;/);
    expect(composerSource).toMatch(/data-testid="composer-mode-tag"/);
    expect(composerSource).toMatch(/data-testid="composer-workflow-tag"/);
    expect(rule(".composer-send")).toMatch(/background:\s*var\(--primary\);/);
    expect(rule(".composer-card")).toMatch(/cursor:\s*text;/);
    expect(composerSource).toMatch(/onMouseDown=\{handleCardMouseDown\}/);
    expect(composerSource).not.toMatch(/composerSummary|status = summary/);
  });
});
