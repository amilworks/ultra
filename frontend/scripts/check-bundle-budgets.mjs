import fs from "node:fs";
import path from "node:path";

import { FILE as LICENSES } from "./licenses.mjs";

const repoRoot = path.resolve(import.meta.dirname, "..");
const distAssetsDir = path.join(repoRoot, "dist", "assets");
const manifestPath = path.join(repoRoot, "dist", ".vite", "manifest.json");

const budgets = [
  // 2026-09-02: the composer brief (inline @tokens, prefix chips, whisper) is
  // first-paint UI and lives in the shell; the @ picker is its own chunk below.
  // Shell measured 475.1 KiB before it and 488.4 KiB after (+13.3 KiB):
  // budget 490_000 → 505_000, keeping the same ~5 KiB of headroom.
  // 2026-12-24: menus that stay inside a small window, one loading line for a file and its viewer,
  // and a sidebar that starts folded in a low window live in the shell. It measured
  // 490.6 KiB before them and 491.9 KiB after, and 493.8 KiB with the sidebar's new icons, which
  // come at the same time: budget 505_000 → 508_000, for ~2 KiB of headroom.
  { label: "app-shell", pattern: /^index-.*\.js$/, maxBytes: 508_000 },
  // The composer's editor is its own chunk; ProseMirror core is shared with Notes.
  { label: "composer-editor", pattern: /^ComposerEditor-.*\.js$/, maxBytes: 30_000 },
  { label: "vendor-prosemirror", pattern: /^vendor-prosemirror-.*\.js$/, maxBytes: 420_000 },
  { label: "auth-screen", pattern: /^AuthScreen-.*\.js$/, maxBytes: 25_000 },
  { label: "composer-slash-menu", pattern: /^ComposerSlashMenu-.*\.js$/, maxBytes: 20_000 },
  { label: "composer-workflows", pattern: /^composer-workflows-.*\.js$/, maxBytes: 20_000 },
  { label: "notes-access", pattern: /^notes-access-.*\.js$/, maxBytes: 18_000 },
  { label: "notes-recovery", pattern: /^notes-recovery-.*\.js$/, maxBytes: 18_000 },
  { label: "chat-run-steps", pattern: /^ChatRunSteps-.*\.js$/, maxBytes: 15_000 },
  {
    label: "inline-data-quick-preview",
    pattern: /^InlineDataQuickPreview-.*\.js$/,
    maxBytes: 20_000,
  },
  {
    label: "tool-result-quick-preview",
    pattern: /^ToolResultQuickPreview-.*\.js$/,
    maxBytes: 12_000,
  },
  { label: "tool-result-cards", pattern: /^ToolResultCards-.*\.js$/, maxBytes: 32_000 },
  { label: "tool-image-carousel", pattern: /^ToolImageCarousel-.*\.js$/, maxBytes: 16_000 },
  { label: "upload-viewer", pattern: /^UploadViewerSheet-.*\.js$/, maxBytes: 120_000 },
  { label: "vendor-ui", pattern: /^vendor-ui-.*\.js$/, maxBytes: 250_000 },
  { label: "route-charts", pattern: /^chart-.*\.js$/, maxBytes: 380_000 },
  { label: "viewer-manifest", pattern: /^viewerManifest-.*\.js$/, maxBytes: 60_000 },
  {
    label: "prompt-markdown",
    manifestKey: "src/components/prompt-kit/markdown.tsx",
    maxBytes: 220_000,
  },
  { label: "rehype-katex", pattern: /^rehype-katex-.*\.js$/, maxBytes: 300_000 },
  { label: "shiki-runtime", pattern: /^shiki-.*\.js$/, maxBytes: 165_000 },
  { label: "vendor-three", pattern: /^vendor-three-.*\.js$/, maxBytes: 560_000 },
  // The Gaussian-splat runtime. Big, but lazy: only the scene3d viewer imports it,
  // it is excluded from modulePreload, and it never enters the app shell.
  { label: "vendor-spark", pattern: /^vendor-spark-.*\.js$/, maxBytes: 5_600_000 },
  // The Lens viewer, and its engine: the WebAssembly, the workers that run it, and the bindings
  // between them. `cargo xtask verify-wasm` limits what is downloaded of the modules, after
  // compression. Here are about the same limits before it.
  // 2026-12-25: when another picture of a file cannot be opened, the viewer goes back to the one
  // before it and says why. It also says that a session has ended when the picture is complete,
  // and what coarser data may miss. It measured 109.1 KiB before that and 111.9 KiB after:
  // budget 115_000 → 118_000, for ~3 KiB of headroom.
  // 2026-12-26: one contrast for all files, a window for what is in sight, marks for what a window
  // cuts off, and a better start for a file. It measured 112.7 KiB before that and 120.8 KiB after:
  // budget 118_000 → 127_000, for ~3 KiB of headroom.
  // 2026-12-26: it plays time and slices, and makes videos. A chunk of its own for the videos would
  // take out only 6.5 KiB. With this and with masks it measures 149.8 KiB:
  // budget 127_000 → 157_000, for ~3 KiB of headroom.
  // 2026-12-27: plates: the map of the wells, the way from one to the next, and one look and one
  // contrast for all of them. It also sees when a file holds the numbers of objects. With both it
  // measures 168.2 KiB: budget 157_000 → 176_000, for ~4 KiB of headroom.
  { label: "lens-viewer", pattern: /^LensViewer-.*\.js$/, maxBytes: 176_000 },
  // 2026-12-27: the reader finds a window for what is in sight and one for broken pixels, says where
  // something is, finds thresholds, and sees numbers of objects. It measured 921.6 KiB before that
  // and 977.1 KiB after: budget 950_000 → 1_010_000, for ~9 KiB of headroom.
  // 2026-12-28: it reads slices across x and y from chunks of their own. It measures 983.5 KiB:
  // budget 1_010_000 → 1_020_000, for ~12 KiB of headroom.
  { label: "lens-data", pattern: /^data_bg-.*\.wasm$/, maxBytes: 1_020_000 },
  // 2026-12-28: the engine loads what the line can carry: a slice before the volume beside it, those
  // across x and y from chunks of their own, the next steps of what plays, and less on a phone. A
  // volume that is mostly empty gets a finer level. It measured 851.9 KiB before that and 900.8 KiB
  // after: budget 900_000 → 940_000, for ~17 KiB of headroom.
  // 2026-12-28: what plays keeps its pace. It measures 923.9 KiB: budget 940_000 → 960_000, for
  // ~14 KiB of headroom.
  { label: "lens-render-webgpu", pattern: /^render_webgpu_bg-.*\.wasm$/, maxBytes: 960_000 },
  // Comes with the first video. It measures 209.7 KiB, and has ~10 KiB of headroom.
  { label: "lens-video", pattern: /^video_bg-.*\.wasm$/, maxBytes: 225_000 },
  { label: "lens-render-webgl", pattern: /^render_webgl_bg-.*\.wasm$/, maxBytes: 3_100_000 },
  // 2026-12-28: it also works the decoder of the browser, for videos. With this it measures 18.6 KiB:
  // budget 15_000 → 21_000, for ~2 KiB of headroom.
  { label: "lens-data-worker", pattern: /^data\.worker-.*\.js$/, maxBytes: 21_000 },
  { label: "lens-render-worker", pattern: /^render\.worker-.*\.js$/, maxBytes: 5_000 },
  { label: "lens-webgpu-bindings", pattern: /^render_webgpu-.*\.js$/, maxBytes: 45_000 },
  { label: "lens-webgl-bindings", pattern: /^render_webgl-.*\.js$/, maxBytes: 45_000 },
];

const formatBytes = (value) => `${(value / 1024).toFixed(1)} KiB`;

if (!fs.existsSync(distAssetsDir)) {
  throw new Error(`Bundle assets directory not found: ${distAssetsDir}`);
}

const assets = fs
  .readdirSync(distAssetsDir)
  .filter((entry) => entry.endsWith(".js") || entry.endsWith(".wasm"))
  .map((entry) => {
    const fullPath = path.join(distAssetsDir, entry);
    return {
      file: entry,
      size: fs.statSync(fullPath).size,
    };
  });

const manifest = fs.existsSync(manifestPath)
  ? JSON.parse(fs.readFileSync(manifestPath, "utf8"))
  : {};
const failures = [];

const resolveBudgetAsset = (budget) => {
  if (budget.manifestKey) {
    const manifestEntry = manifest[budget.manifestKey];
    const file = manifestEntry?.file ? path.basename(manifestEntry.file) : null;
    return file ? assets.find((asset) => asset.file === file) : undefined;
  }
  const matches = assets.filter(({ file }) => budget.pattern.test(file));
  return matches.toSorted((left, right) => right.size - left.size)[0];
};

for (const budget of budgets) {
  const asset = resolveBudgetAsset(budget);
  if (!asset) {
    failures.push(
      budget.manifestKey
        ? `Missing expected bundle chunk for ${budget.label}. Manifest key: ${budget.manifestKey}`
        : `Missing expected bundle chunk for ${budget.label}. Pattern: ${budget.pattern}`
    );
    continue;
  }
  if (asset.size > budget.maxBytes) {
    failures.push(
      `${budget.label} exceeded budget: ${asset.file} is ${formatBytes(asset.size)} (budget ${formatBytes(
        budget.maxBytes
      )})`
    );
  }
}

// Chunk-isolation invariants. A size budget alone cannot catch these: three.js is
// imported by both the volume viewer and Spark's splat runtime, and when Rolldown
// hoists the shared three core into vendor-spark, vendor-three shrinks to a stub that
// imports it — every budget still passes while opening a NIfTI volume silently pulls
// 5 MB of Gaussian-splat runtime. Assert the dependency direction, not just the bytes.
const isolationRules = [
  {
    from: /^index-.*\.js$/,
    mustNotImport: "vendor-prosemirror",
    why: "the app shell must not pull the editor runtime; the composer loads it lazily",
  },
  {
    // Two viewers share the volume canvas, and Rolldown names a shared chunk after any module in it. So
    // this one is found by a class name only that canvas writes.
    holds: "viewer-volume-orientation-triad",
    mustNotImport: "vendor-spark",
    why: "the volume viewer must not pull the Gaussian-splat runtime",
  },
  {
    from: /^vendor-three-.*\.js$/,
    mustNotImport: "vendor-spark",
    why: "three.js core must live in vendor-three, not inside vendor-spark",
  },
];

for (const rule of isolationRules) {
  const read = (file) => fs.readFileSync(path.join(distAssetsDir, file), "utf8");
  const match = assets.find(({ file }) => (rule.holds ? read(file).includes(rule.holds) : rule.from.test(file)));
  if (!match) {
    failures.push(`Missing expected bundle chunk for isolation rule: ${rule.holds ?? rule.from}`);
    continue;
  }
  const source = read(match.file);
  // A STATIC import is the violation. Vite also lists a lazy chunk's own
  // dependencies as preload strings in whoever imports it dynamically — that
  // string names the chunk without loading it, and is not a dependency edge.
  const staticImport = new RegExp(`(?:from|import)\\s*["']\\./${rule.mustNotImport}`);
  if (staticImport.test(source)) {
    failures.push(
      `${match.file} must not import ${rule.mustNotImport}: ${rule.why}. ` +
        `Check the advancedChunks group priorities in vite.config.ts.`
    );
  }
}

// What the page loads before it shows anything: its own chunk and those that this one imports
// statically. The chunk that starts the engine is the one that names the WebAssembly files.
const firstChunks = new Set(Object.keys(manifest).filter((key) => manifest[key].isEntry));
for (const key of firstChunks) {
  const { file, imports = [], assets: named = [] } = manifest[key] ?? {};
  imports.forEach((name) => firstChunks.add(name));
  if (named.some((name) => name.endsWith(".wasm"))) {
    failures.push(`${file} must not contain the Lens engine: load it with import() when a page needs it`);
  }
}

// Settings has a link to it. If it were missing, the server would answer with the app instead.
const licenses = path.join(repoRoot, "dist", LICENSES);
if (!fs.existsSync(licenses) || !/^react \d/m.test(fs.readFileSync(licenses, "utf8"))) {
  failures.push(`dist/${LICENSES} must name the packages in the page: see scripts/licenses.mjs`);
}

const sortedAssets = [...assets].sort((left, right) => right.size - left.size);
console.log("Frontend bundle report:");
for (const asset of sortedAssets) {
  console.log(`- ${asset.file}: ${formatBytes(asset.size)}`);
}

if (failures.length > 0) {
  throw new Error(failures.join("\n"));
}
