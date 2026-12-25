import path from "node:path";
import { defineConfig } from "vite";

/** Which page: `scene3d-harness.html` or, with HARNESS=lens, `lens-harness.html`. */
const page = `${process.env.HARNESS ?? "scene3d"}-harness`;

/**
 * Builds ONLY a dev harness page, separately from the app, so verifying a renderer on a real
 * GPU never adds a page or a byte to the product bundle. Driven by scripts/verify-scene3d.mjs
 * and scripts/verify-lens.mjs, which serve this output plus their data over an ephemeral port
 * and drive it with Playwright.
 */
export default defineConfig({
  root: __dirname,
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  // As in vite.config.ts.
  worker: { format: "es" },
  build: {
    outDir: process.env.HARNESS_OUT_DIR ?? path.resolve(__dirname, `../.tmp/${page}`),
    emptyOutDir: true,
    // The harness is a debugging tool; readable output beats small output.
    minify: false,
    rollupOptions: {
      input: path.resolve(__dirname, `${page}.html`),
    },
  },
});
