/// <reference types="node" />

import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const read = (name: string) =>
  readFileSync(path.join(process.cwd(), "src/components/viewer/hdf5", name), "utf8");

const css = read("hdf5-viewer.css");
const navigatorSource = read("Hdf5Navigator.tsx");
const SOURCES = [
  "Hdf5Overview.tsx",
  "Hdf5Inspector.tsx",
  "Hdf5DatasetPreview.tsx",
  "Hdf5Navigator.tsx",
  "MaterialsHdf5Dashboard.tsx",
  "PhaseMetadataSummary.tsx",
].map((name) => ({ name, source: read(name) }));

/** A top-level at-rule block, from its marker to the next one. */
const block = (marker: string) => {
  const start = css.indexOf(marker);
  expect(start, `expected to find ${marker}`).toBeGreaterThan(-1);
  const next = css.slice(start + marker.length).search(/\n@(?:container|media)/);
  return next === -1 ? css.slice(start) : css.slice(start, start + marker.length + next);
};

const stackedBlock = block("@container hdf5shell (max-width: 719px)");
const phoneBlock = block("@media (max-width: 719.98px)");
/** The rules outside every regime block. */
const baseRules = css.slice(0, css.indexOf("@container"));

describe("hdf5 viewer layout regimes", () => {
  it("decides the regime by the shell container, never the viewport", () => {
    /* An expanded app sidebar takes ~260px, so a "desktop" window can still
       host a narrow viewer. The stacked/two-pane decision must follow the
       shell's own width; viewport media queries reintroduce the crushed
       two-pane in an ~880px window. The one @media left is the phone form,
       where the page has no gutter of its own. */
    expect(css).toMatch(/\.viewer-hdf-shell\s*\{[^}]*container:\s*hdf5shell \/ size;/);
    expect(css.match(/@media[^{]*/g)).toEqual(["@media (max-width: 719.98px) "]);
    expect(phoneBlock).not.toMatch(/grid-template|flex-direction|height:/);
    /* Column widths inside the container are container-relative units. */
    expect(baseRules).toMatch(
      /\.viewer-hdf-split\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\) clamp\(16rem,\s*30cqw,\s*var\(--frame-list\)\);/
    );
    expect(baseRules).not.toMatch(/\.viewer-hdf-split\s*\{[^}]*vw/);
  });

  it("keeps the shell free of padding, so the CSS and the script measure the same width", () => {
    /* A container query sees the content box, clientWidth the padding box. */
    expect(css).not.toMatch(/\.viewer-hdf-shell\s*\{[^}]*padding/);
  });

  it("content-sizes the stacked rows so the page can scroll", () => {
    /* AUTO rows stop growing once a definite container is full, so the
       stacked panes were fit-distributed to the viewport and lost their
       overflow. max-content rows overflow into the page, the one scrollport
       of this regime. */
    expect(stackedBlock).toMatch(/\.viewer-hdf-page\s*\{[^}]*overflow-y:\s*auto;/);
    expect(stackedBlock).toMatch(
      /\.viewer-hdf-split\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\);[^}]*grid-auto-rows:\s*max-content;/
    );
    /* Nothing between the page and its content may take a share of the height. */
    expect(stackedBlock).toMatch(
      /\.viewer-hdf-page :is\(\.viewer-hdf-fill, \.viewer-hdf-main, \.viewer-hdf-scroll, \.viewer-metadata\)\s*\{[^}]*flex:\s*none;/
    );
  });

  it("lets the dataset list fill its side, and bounds it when stacked", () => {
    /* The shared list stops at 320px. */
    expect(baseRules).toMatch(
      /\.viewer-hdf-dataset-list\s*\{[^}]*flex:\s*1;[^}]*min-height:\s*0;[^}]*max-height:\s*none;/
    );
    expect(stackedBlock).toMatch(
      /\.viewer-hdf-dataset-list\s*\{[^}]*flex:\s*none;[^}]*max-height:\s*clamp\(12rem,\s*50cqh,\s*26rem\);/
    );
  });

  it("lets a crowded control line wrap, and shares a narrow line out between the views", () => {
    expect(baseRules).toMatch(/\.viewer-hdf-bar\s*\{[^}]*flex-wrap:\s*wrap;/);
    /* One line that scrolls. The shared part would break it. */
    expect(stackedBlock).toMatch(
      /\.viewer-hdf-segments\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*width:\s*100%;[^}]*overflow-x:\s*auto;/
    );
    expect(stackedBlock).toMatch(
      /\.viewer-hdf-segments > \[data-slot="tabs-trigger"\]\s*\{[^}]*flex:\s*1 0 auto;/
    );
  });

  it("gives the picture all the height that is left, or a height of its own when stacked", () => {
    expect(baseRules).toMatch(/\.viewer-hdf-stage\s*\{[^}]*flex:\s*1;[^}]*min-height:\s*12rem;/);
    expect(stackedBlock).toMatch(
      /\.viewer-hdf-stage\s*\{[^}]*flex:\s*none;[^}]*height:\s*clamp\(16rem,\s*60cqh,\s*32rem\);/
    );
  });

  it("never lets navigator auto-scroll escape the dataset list", () => {
    /* scrollIntoView walks EVERY scrollable ancestor. In the stacked layout
       that includes the page, so both this component's active-row follower
       and cmdk's own selection scroller yanked the page down to the dataset
       list (on open and on every filter keystroke). The follower must do
       bounded scrollTop math on the list element, and cmdk must be starved of
       a selection in the stacked regime (its scroller targets
       [aria-selected="true"]), from the first paint on. */
    expect(navigatorSource).not.toMatch(/\.scrollIntoView\(/);
    expect(navigatorSource).toMatch(/closest\('\[data-hdf5-dataset-list="true"\]'\)/);
    /* The JS twin observes the SAME container the CSS queries, the shell,
       at the same 720px threshold. A viewport hook here silently diverges
       from the container regime when the app sidebar is expanded. */
    expect(navigatorSource).toMatch(/closest\(".viewer-hdf-shell"\)/);
    expect(navigatorSource).toMatch(/clientWidth < 720/);
    expect(navigatorSource).not.toMatch(/useBreakpoint\(/);
    expect(navigatorSource).toMatch(/useState\(true\);\n\s*const shellProbeRef/);
    expect(navigatorSource).toMatch(/stackedLayout\s*\? \{ value: "", defaultValue: "" \}/);
  });

  it("draws no boxes of its own", () => {
    /* The panes stand on the page; the only grounds here are the picture's
       and the sunk one that sample text has. */
    expect(css).not.toMatch(/box-shadow|border:|border-(?:top|right|bottom|left):/);
    expect(css.match(/background(?:-color)?:[^;]+;/g)).toEqual(["background: var(--bg-sunk);"]);
    for (const { name, source } of SOURCES) {
      expect(source, name).not.toMatch(/@\/components\/ui\/card/);
    }
  });

  it("keeps the explainer copy out of the viewer chrome", () => {
    /* The surface is for looking at data, not for narrating the UI. These
       strings were removed on purpose: the tab names and controls are the
       documentation. */
    for (const { name, source } of SOURCES) {
      for (const phrase of [
        /Keep the selected dataset context/,
        /Dataset details/,
        /Use Volume for 3D preview inspection/,
        /uses bounded atlas data/,
        /Use charts for a quick read/,
        /<strong>Table preview<\/strong>/,
      ]) {
        expect(source, name).not.toMatch(phrase);
      }
    }
    /* What is left to say about how values were read is said in captions. */
    expect(read("Hdf5DatasetPreview.tsx")).toMatch(/className="viewer-hdf-caption"/);
    expect(read("Hdf5Inspector.tsx")).toMatch(/className="viewer-hdf-caption"/);
  });
});
