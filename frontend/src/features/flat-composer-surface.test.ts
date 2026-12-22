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
    expect(card).toMatch(/border:\s*1px solid var\(--field-edge\);/);
    expect(card).toMatch(/border-radius:\s*var\(--radius-panel\);/);
    expect(card).toMatch(/background:\s*var\(--bg-sunk\);/);
    expect(card).not.toMatch(/box-shadow/);
    expect(stylesSource).not.toMatch(
      /\.composer\[data-stage="(?:rest|composing|running)"\] \.composer-card[^}]*\{[^}]*(?:background|box-shadow):/s
    );
    // The well has no palette and no scale of its own: it reads the system's.
    expect(stylesSource).not.toMatch(/--composer-[\w-]+:/);
  });

  it("keeps one stable control bar in every writing state", () => {
    const bar = rule(".composer-bar");
    expect(bar).toMatch(/align-items:\s*center;/);
    expect(bar).toMatch(/height:\s*var\(--control-lg\);/);
    // Its buttons are the shared ones, so nothing here sizes or paints a button.
    expect(stylesSource).not.toMatch(/\.composer-(?:control|send|stop|attach|tag)\s*(?:,|\{)[^}]*(?:height|background|border-radius|font-size):/);
    expect(stylesSource).not.toMatch(/\.composer-send\b/);
    // No control ever bottom-anchors to a growing text block.
    expect(stylesSource).not.toMatch(/\.composer-bar\s*\{[^}]*align-items:\s*flex-end/s);
  });

  it("keeps the writing area visible at ordinary rest and above its controls", () => {
    const text = rule(".composer-text");
    expect(text).toMatch(/max-height:\s*240px;/);
    expect(text).toMatch(/overflow-y:\s*auto;/);
    expect(text).toMatch(/padding:\s*0 var\(--space-2\) var\(--space-8\);/);
    expect(text).toMatch(/font:\s*var\(--type-reading\);/);
    expect(rule(".composer-editor")).toMatch(
      /min-height:\s*calc\(2em \* var\(--line-height-reading\)\);/
    );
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
    // What the run says, then what goes with the message, then the message.
    expect(beforeText).toMatch(
      /\{collapsed \? null : status\}\s*<div className="composer-extras">\{extras\}<\/div>/
    );
    const status = rule(".composer-status");
    expect(status).toMatch(/overflow-wrap:\s*anywhere;/);
    expect(status).not.toMatch(/overflow:\s*hidden|text-overflow:\s*ellipsis|white-space:\s*nowrap/);
  });

  it("marks focus at the existing neutral boundary without changing geometry", () => {
    expect(stylesSource).not.toMatch(/\.composer-card:focus-within\s*\{/);
    const focus = rule(".composer-card:has(.composer-editor:focus-visible)");
    expect(focus).toMatch(/border-color:\s*var\(--line-strong\);/);
    expect(focus).not.toMatch(/padding|border-width|background|box-shadow/);
  });

  it("marks a file drop along the same neutral boundary", () => {
    const drag = rule(".pk-file-upload-drag .composer-card");
    expect(drag).toMatch(/border-color:\s*var\(--line-strong\);/);
    expect(drag).toMatch(/border-style:\s*dashed;/);
    expect(drag).toMatch(/background:\s*var\(--fill-1\);/);
    expect(drag).not.toMatch(/outline|box-shadow|border-width/);
    // The zone over the whole chat is drawn the same way.
    const zone = rule(".app-chat-drop-overlay-zone");
    expect(zone).toMatch(/border:\s*1px dashed var\(--line-strong\);/);
    expect(zone).toMatch(/background:\s*var\(--fill-1\);/);
    expect(zone).toMatch(/pointer-events:\s*none;/);
    expect(zone).not.toMatch(/box-shadow/);
  });

  it("uses sentence-case controls and keeps Send as the ink action", () => {
    for (const testId of ["composer-mode-tag", "composer-workflow-tag"]) {
      const tag = composerSource.slice(0, composerSource.indexOf(`data-testid="${testId}"`));
      expect(tag.slice(tag.lastIndexOf("<Button")), testId).toContain('variant="ghost"');
    }
    expect(stylesSource).not.toMatch(/\.composer[^{]*\{[^}]*text-transform:\s*uppercase;/);
    // Send is the one filled button: the default variant, made round.
    const send = composerSource.slice(0, composerSource.indexOf('className="composer-send rounded-pill'));
    const sendButton = send.slice(send.lastIndexOf("<Button"));
    expect(sendButton).toContain('aria-label="Send prompt"');
    expect(sendButton).not.toContain("variant=");
    expect(rule(".composer-card")).toMatch(/cursor:\s*text;/);
    expect(composerSource).toMatch(/onMouseDown=\{handleCardMouseDown\}/);
    expect(composerSource).not.toMatch(/composerSummary|status = summary/);
  });
});
