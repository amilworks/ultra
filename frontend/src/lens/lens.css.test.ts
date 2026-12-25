import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { expect, it } from "vitest";

const folder = path.join(process.cwd(), "src/lens");
const read = (name: string) => readFileSync(path.join(folder, name), "utf8");
const frame = read("lens.css");

/** Every name of this kind in the files with this ending, once. */
const namesIn = (ending: string, name: RegExp) => {
  const files = readdirSync(folder, { recursive: true, encoding: "utf8" });
  const found = files
    .filter((file) => file.endsWith(ending) && !file.includes(".test."))
    .flatMap((file) => read(file).match(name) ?? []);
  return [...new Set(found)];
};

it("there is a rule for each class name of Lens, and none for a name that nobody uses", () => {
  // The session makes the box for the picture, and the engine the canvas in it.
  const used = [...namesIn(".tsx", /(?<![\w./-])lens-[a-z0-9-]+/g), "lens-box", "lens-canvas"];
  expect(used.length).toBeGreaterThan(20);
  expect(namesIn(".css", /(?<=\.)lens-[a-z0-9-]+/g).sort()).toEqual(used.sort());
});

it("nothing of the engine is seen before it has drawn something of the file", () => {
  expect(frame).toMatch(
    /\.lens-stage\[data-has-picture="false"\] \.lens-host \{\s*visibility: hidden;/,
  );
});

it("before the first file the stage has no ground until there are words", () => {
  const frames = readFileSync(path.join(process.cwd(), "src/styles.css"), "utf8");
  expect(frames).toMatch(
    /\.viewer-stage-wait:has\(\[data-late="false"\]\) \{\s*background: none;/,
  );
});

it("the focus ring of Metadata stands beside its words, and they on the edge of the column", () => {
  expect(frame).toMatch(
    /\.lens-metadata \{\s*inset-inline: calc\(-1 \* (var\(--space-\d+\))\);\s*padding-inline: \1;/,
  );
});
