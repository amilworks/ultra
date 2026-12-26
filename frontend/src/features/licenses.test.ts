/// <reference types="node" />

import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { folderOf, notices, OTHERS, styles } from "../../scripts/licenses.mjs";

const root = process.cwd();
let modules = "";

/** Installs a package that has been made up, and says where. */
function install(name: string, facts: object, files: Record<string, string> = {}): string {
  const folder = path.join(modules, name);
  mkdirSync(folder, { recursive: true });
  writeFileSync(
    path.join(folder, "package.json"),
    JSON.stringify({ name, version: "1.0.0", license: "MIT", ...facts }),
  );
  for (const [file, text] of Object.entries(files)) writeFileSync(path.join(folder, file), text);
  return folder;
}

beforeEach(() => {
  modules = path.join(mkdtempSync(path.join(tmpdir(), "licenses-")), "node_modules");
});

afterEach(() => {
  rmSync(path.dirname(modules), { recursive: true });
});

describe("the list of the work of others", () => {
  it("has a text once, with all packages that it is for", () => {
    const list = notices(
      [
        install("one", {}, { LICENSE: "Copyright Ada\n\nDo what\nyou want.\n" }),
        install("two", {}, { "license.md": "Copyright Ada\r\n\r\nDo what you want.  ", NOTICE: "By Grace" }),
      ],
      root,
    );
    expect(list.match(/Copyright Ada/g)).toHaveLength(1);
    expect(list).toMatch(/\none 1\.0\.0, two 1\.0\.0\n-+\n\nCopyright Ada/);
    expect(list).toContain("By Grace");
  });

  it("stops the build for a license that nobody has looked at", () => {
    const folder = install("strict", { license: "MIT OR GPL-3.0" }, { LICENSE: "All rights" });
    expect(() => notices([folder], root)).toThrow("the license of strict 1.0.0 is MIT OR GPL-3.0");
    expect(() => notices([install("silent", { license: undefined })], root)).toThrow("is not named");
  });

  it("names the author of a package without a license file", () => {
    const folder = install("bare", { author: { name: "Ada" }, repository: "https://example.org/bare" });
    const list = notices([folder], root);
    expect(list).toContain("bare 1.0.0 comes without a license file. It is by Ada");
    expect(list).toContain("https://example.org/bare");
  });

  it("gives a package without a license file that of its neighbor in the same project", () => {
    const repository = { url: "https://example.org/project" };
    const list = notices(
      [install("bare", { repository }), install("full", { repository }, { LICENSE: "Copyright Ada" })],
      root,
    );
    expect(list).toMatch(/\nbare 1\.0\.0, full 1\.0\.0\n-+\n\nCopyright Ada/);
  });

  it("has every license text that lies among the sources", () => {
    const listed = Object.values(OTHERS).flat();
    const lying = ["src", "licenses"].flatMap((folder) =>
      readdirSync(path.join(root, folder), { recursive: true, encoding: "utf8" })
        .map((file) => path.join(folder, file))
        .filter((file) => /(\.txt|\/licen[cs]e(\.md)?)$/i.test(file)),
    );
    // The usual text of the MIT license is for packages without a file, and the engine's is a part.
    const known = [...listed, "licenses/MIT.txt", "src/lens/engine/wasm/licenses.txt"];
    expect(lying.filter((file) => !known.includes(file))).toEqual([]);
  });

  it("ends with the packages of the Lens engine", () => {
    const list = notices([], root);
    expect(list).toMatch(/THE WEBASSEMBLY MODULES OF LENS[^]*\nwgpu \d[^]*Rust's standard library/);
    expect(list).toContain("The color maps of Lens");
  });
});

describe("the owner of a module", () => {
  it("is the innermost package that it lies in", () => {
    const store = "/app/node_modules/.pnpm/@scope+pkg@1.0.0/node_modules";
    expect(folderOf(`${store}/@scope/pkg/dist/index.js`, root)).toBe(`${store}/@scope/pkg`);
    expect(folderOf(`\0${store}/dep/index.js?commonjs-module`, root)).toBe(`${store}/dep`);
  });

  it("is us for a module among the sources", () => {
    expect(folderOf("/app/src/App.tsx", root)).toBeNull();
  });

  it("is the bundler for the lines that it adds", () => {
    expect(folderOf("\0vite/preload-helper.js", root)).toMatch(/node_modules\/vite$/);
    expect(() => folderOf("\0unknown/helper.js", root)).toThrow('"unknown" is in the page');
  });
});

it("finds the packages that a stylesheet takes in", () => {
  const css = '@import "tailwindcss";\n@import "@scope/pkg/style.css";\n@import "./tokens.css";';
  expect(styles(css)).toEqual(["tailwindcss", "@scope/pkg"]);
});
