import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const stylesSource = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");

describe("the class names of the viewer", () => {
  it("has a rule for each one in the markup, so nobody looks for a style that is not there", () => {
    const folder = path.join(process.cwd(), "src/components/viewer");
    const files = readdirSync(folder, { recursive: true, encoding: "utf8" });
    const read = (name: string) => readFileSync(path.join(folder, name), "utf8");
    const styles = stylesSource + read("hdf5/hdf5-viewer.css");
    const markup = files.filter((name) => name.endsWith(".tsx") && !name.includes(".test.")).map(read).join("\n");
    const names = (markup.match(/className=(?:"[^"]*"|\{[^}]*\})/g) ?? []).flatMap(
      (found) => found.match(/(?<![\w-])viewer-[a-z0-9-]+/g) ?? []
    );
    // The export of a picture finds its label by this one, and a test finds the distance by the other.
    const readElsewhere = ["viewer-scale-bar-label", "viewer-mpr-distance-readout"];
    expect(names.length).toBeGreaterThan(50);
    const unstyled = [...new Set(names)].filter((name) => !new RegExp(`\\.${name}(?![\\w-])`).test(styles));
    expect(unstyled.filter((name) => !readElsewhere.includes(name))).toEqual([]);
  });
});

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

  it("gives the name a line of its own until there is room for the controls beside it", () => {
    const areas = (rule: string | undefined) => rule?.match(/grid-template-areas:([^;]*);/)?.[1].match(/"[^"]*"/g);
    expect(areas(stylesSource.match(/\n\.viewer-workspace\s*\{([^}]*)\}/)?.[1])).toEqual([
      '"head"',
      '"note"',
      '"files"',
      '"tools"',
      '"panes"',
    ]);
    const wide = stylesSource.match(
      /@media \(min-width: 1080px\)\s*\{\s*\.viewer-workspace:not\(\.viewer-workspace-headless\)\s*\{([^}]*)\}/
    )?.[1];
    expect(areas(wide)).toEqual(['"head tools"', '"note note"', '"files files"', '"panes panes"']);
    // No other width changes the order.
    expect(stylesSource.match(/\.viewer-workspace[^{}]*\{[^}]*grid-template-areas:/g)).toHaveLength(2);
  });

  it("never takes the size of the picture away: the name is cut in the middle instead", () => {
    expect(stylesSource).toMatch(
      /\.viewer-workspace > \[data-slot="screen-header"\] > \[data-slot="screen-context"\]\s*\{\s*flex-shrink:\s*0;/
    );
  });

  it("puts the name over the controls in full screen on a phone, where they do not fit on one line", () => {
    const phone = stylesSource.slice(stylesSource.lastIndexOf("@media (max-width: 719.98px)", stylesSource.indexOf(".viewer-fullscreen-toggle {")));
    expect(phone).toMatch(
      /\.viewer-shell\[data-viewer-fullscreen="true"\] \.viewer-surface-toolbar\s*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\) auto;[^}]*height:\s*auto;/
    );
    expect(phone).toMatch(/\.viewer-fullscreen-name\s*\{\s*grid-column:\s*1 \/ -1;/);
  });

  it("edges the crosshair, which is light, for a bright picture", () => {
    expect(stylesSource).toMatch(
      /\.viewer-crosshair-line\s*\{[^}]*outline:\s*1px solid var\(--scrim\);[^}]*background:\s*var\(--viewer-crosshair\);/
    );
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
    expect(stylesSource).toMatch(/\n\.viewer-stage-volume\s*\{[^}]*background:\s*var\(--viewer-volume\);/s);
    const tokens = readFileSync(path.join(process.cwd(), "src/tokens.css"), "utf8");
    expect(tokens.match(/--viewer-volume:[^;]*;/g)).toEqual(["--viewer-volume: #08090b;"]);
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

  it("keeps the readings around a volume clear of each other", () => {
    // The scale is at the bottom left; the slices are at the right of it, and above it on a narrow stage.
    const at = (selector: string) =>
      Array.from(stylesSource.matchAll(new RegExp(`\\n\\.${selector}\\s*\\{([^}]*)\\}`, "g")), (rule) => rule[1]).join("");
    for (const scale of ["viewer-scale-bar", "viewer-volume-scale-bar"]) {
      expect(at(scale), scale).toMatch(/bottom:\s*var\(--space-12\);\s*left:\s*var\(--space-12\);/);
    }
    expect(at("viewer-volume-slice-cue")).toMatch(/right:\s*var\(--space-12\);\s*bottom:\s*var\(--space-12\);/);
    expect(stylesSource).toMatch(
      /@container viewer-volume \(max-width: 44rem\)\s*\{\s*\.viewer-volume-slice-cue\s*\{[^}]*bottom:\s*4rem;/s
    );
  });

  it("draws the keyboard ring over the picture, which would cover the ring of the element it lies in", () => {
    // Only for the keyboard: a press focuses the picture from script, and the browser rings that too.
    expect(stylesSource).toMatch(
      /\n:root:not\(\[data-focus-source="pointer"\]\) \.viewer-canvas-root:focus-visible::after\s*\{[^}]*outline:\s*2px solid var\(--ring\);[^}]*pointer-events:\s*none;/s
    );
    expect(stylesSource).toMatch(/\n\.viewer-canvas-root:focus-visible\s*\{\s*outline:\s*none;\s*\}/);
    expect(stylesSource.match(/\.viewer-canvas-root:focus/g)).toHaveLength(2);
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
