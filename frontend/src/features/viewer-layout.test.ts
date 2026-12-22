import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

describe("scientific viewer responsive layout", () => {
  it("keeps the direct-image WebGL canvas out of the mobile height calculation", () => {
    // Three.js updates the backing canvas dimensions after every ResizeObserver
    // measurement. The canvas must not be a normal-flow child, or its intrinsic
    // backing-store height can feed back into the 2D shell and grow the Lens viewer.
    expect(stylesSource).toMatch(
      /\.viewer-direct-image-canvas,[^{]*\{[^}]*position:\s*absolute;[^}]*inset:\s*0;/s
    );
  });

  it("fits the picture to the workspace instead of covering following controls", () => {
    // The stage takes what is left of the screen and clips the picture; nothing gives it a height of its own.
    expect(stylesSource).toMatch(
      /\.viewer-panes\s*\{[^}]*grid-template-rows:\s*minmax\(0, 1fr\);[^}]*min-height:\s*0;/s
    );
    const stage = stylesSource.match(/\n\.viewer-stage\s*\{([^}]*)\}/)?.[1] ?? "";
    expect(stage).toMatch(/min-height:\s*0;/);
    expect(stage).toMatch(/overflow:\s*hidden;/);
    expect(stage).toMatch(/background:\s*var\(--viewer-bg\);/);
    expect(stage).not.toMatch(/(?:^|[;\s])(?:height|border|box-shadow):/);
  });

  it("puts the panel beside the picture from 1080, and under it below", () => {
    // Below 1080 the picture keeps its height when a group of the panel opens, and the two scroll together.
    expect(stylesSource).toMatch(
      /\n\.viewer-panes\[data-viewer-panel="true"\]\s*\{[^}]*grid-template-rows:\s*max\(16rem, 60%\) auto;[^}]*overflow-y:\s*auto;/s
    );
    expect(stylesSource).toMatch(
      /@media \(min-width: 1080px\)\s*\{\s*\.viewer-panes\[data-viewer-panel="true"\]\s*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\) var\(--frame-list\);/s
    );
  });

  it("keeps a volume on its own dark ground in both themes", () => {
    expect(stylesSource).toMatch(/\n\.viewer-stage-volume\s*\{[^}]*background:\s*#08090b;/s);
    expect(stylesSource).not.toMatch(/\.dark[^{]*\.viewer-stage/);
  });

  it("writes on a picture only on the dark glass", () => {
    const glass = stylesSource.match(
      /\n\.viewer-zoom-toolbar,\n([^{]*)\{([^}]*background:\s*var\(--glass\);[^}]*color:\s*var\(--on-glass\);[^}]*)\}/
    );
    for (const words of [
      ".viewer-stage-label",
      ".viewer-scale-bar",
      ".viewer-orientation-label",
      ".viewer-fallback-note",
      ".viewer-volume-axis-cue",
      ".viewer-volume-scale-bar",
    ]) {
      expect(glass?.[1], words).toContain(words);
    }
  });

  it("keeps high-dimensional channel catalogs in a bounded virtual viewport", () => {
    // Its height, and the height of a row, are set where the windowing counts on them: ChannelControls.tsx.
    expect(stylesSource).toMatch(
      /\.viewer-channel-catalog\s*\{[^}]*overflow-y:\s*auto;[^}]*overscroll-behavior:\s*contain;/s
    );
    const controls = readFileSync(
      path.join(process.cwd(), "src/components/viewer/ChannelControls.tsx"),
      "utf8"
    );
    expect(controls).toContain("style={{ height: browserHeight }}");
    expect(controls).toMatch(/style=\{\{\s*height: CHANNEL_ROW_HEIGHT,\s*transform:/);
  });
});
