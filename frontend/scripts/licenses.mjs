import fs from "node:fs";
import path from "node:path";

/**
 * The work of others in the page, and the licenses that go along with it, as /licenses.txt.
 *
 * Nearly every license asks that its text and the names of the owners stay with each copy, and
 * everybody who opens the page gets one. Only the bundler knows what is really in the page, so
 * the list is made with every build. The WebAssembly modules of Lens bring theirs along, which
 * `cargo xtask build-wasm` writes.
 */

/** Settings has a link to it. */
export const FILE = "licenses.txt";

/** Asking for little more than their notice, they fit a project under the MIT license. The list
    for the Rust packages is in engine/deny.toml. */
const ALLOWED = ["0BSD", "Apache-2.0", "ISC", "MIT"];

/** How the names of files begin in which a package says whose it is. */
const NOTICE = /^(licen[cs]e|copying|copyright|notice|unlicense|attribution)/i;

/** What is in no package, and what packages do not tell about themselves. */
export const OTHERS = {
  "Ultra Sans (a font made from DM Sans, with Greek letters from Inter)": [
    "src/assets/fonts/OFL-DM-Sans.txt",
    "src/assets/fonts/OFL-1.1-DMSans.txt",
    "src/assets/fonts/OFL-1.1.txt",
  ],
  "Ultra Mono (a font made from DM Mono, with Greek letters from JetBrains Mono)": [
    "src/assets/fonts/OFL-1.1-DMMono.txt",
    "src/assets/fonts/OFL-1.1-JetBrainsMono.txt",
  ],
  "Inter (a font)": ["src/assets/fonts/OFL-1.1.txt"],
  "JetBrains Mono (a font)": ["src/assets/fonts/OFL-1.1-JetBrainsMono.txt"],
  "KaTeX's fonts": ["licenses/katex-fonts.txt"],
  "shadcn/ui (the base of many buttons, menus and fields)": ["node_modules/shadcn/LICENSE.md"],
  "prompt-kit (the base of the chat)": ["licenses/prompt-kit.txt"],
  "Parts inside packages": ["licenses/inside-packages.txt"],
};

const INTRODUCTION = `THE WORK OF OTHERS IN ULTRA

Ultra is under the MIT license: https://github.com/amilworks/ultra/blob/main/LICENSE
Below are the fonts, packages and other parts in it that are not its own, with their licenses.
The source of a package is at https://www.npmjs.com/package/<name>/v/<version>.
`;

/** The folder of the package that a module is from. Nothing for a module of our own. */
export function folderOf(id, root) {
  const inside = /^\0?(.*[\\/]node_modules[\\/](?:@[^\\/]+[\\/])?[^\\/]+)[\\/]/.exec(id);
  if (inside) {
    return inside[1];
  }
  // The bundler and what it is made of add a few lines of their own.
  const tool = /^\0([^/]+)/.exec(id);
  return tool ? installed(tool[1], installed("vite", root)) : null;
}

/** The folder of a package that a file can import. */
function installed(name, from) {
  for (let folder = from; ; folder = path.dirname(folder)) {
    const place = path.join(folder, "node_modules", name);
    if (fs.existsSync(path.join(place, "package.json"))) {
      return fs.realpathSync(place);
    }
    if (folder === path.dirname(folder)) {
      throw new Error(`${FILE}: "${name}" is in the page, and nobody knows whose it is.`);
    }
  }
}

/** Packages that a stylesheet of ours takes in. The bundler does not name them. */
export function styles(css) {
  const imports = css.matchAll(/@import\s+["']((?:@[^/"']+\/)?[^./"'][^/"']*)/g);
  return [...imports].map(([, name]) => name);
}

/** The same words without blanks at the ends of lines. */
function read(file) {
  return fs
    .readFileSync(file, "utf8")
    .replace(/^\uFEFF/, "")
    .replace(/[^\S\n]*\r?\n/g, "\n")
    .trim();
}

function describe(folder) {
  const { name, version, license, author, repository } = JSON.parse(
    fs.readFileSync(path.join(folder, "package.json"), "utf8")
  );
  const files = fs.readdirSync(folder).filter((file) => NOTICE.test(file));
  return {
    title: `${name} ${version}`,
    license,
    author: author?.name ?? author,
    home: repository?.url ?? repository,
    // Vite also lists what it is made of, and nothing of that is in the page.
    texts: files
      .sort()
      .map((file) => read(path.join(folder, file)).split("\n# Licenses of bundled dep")[0]),
  };
}

function check({ title, license }) {
  const names = (license ?? "?").split(/[\s()/]+/).filter((word) => !/^(AND|OR|)$/.test(word));
  if (names.some((name) => !ALLOWED.includes(name))) {
    throw new Error(
      `${FILE}: the license of ${title} is ${license ?? "not named"}. ` +
        "Whether it fits the page has to be decided in scripts/licenses.mjs."
    );
  }
}

/** What stands in for the file that a package has forgotten: that of a neighbor from the same
    project, or who has written it, and the usual text. */
function missing({ title, license, author, home }, packages) {
  const neighbor = packages.find(
    (other) => home && other.home === home && other.license === license && other.texts.length > 0
  );
  if (neighbor) {
    return neighbor.texts;
  }
  if (!license.includes("MIT")) {
    throw new Error(`${FILE}: ${title} has no license file.`);
  }
  const usual = read(path.join(import.meta.dirname, "../licenses/MIT.txt"));
  return [
    `${title} comes without a license file. It is by ${author} (${home})\n` +
      `and says that its license is ${license}.\n\n${usual}`,
  ];
}

/** The whole file: what there is, then each text once with all that it is for. */
export function notices(folders, root) {
  const packages = [...folders].map(describe).sort((a, b) => (a.title < b.title ? -1 : 1));
  const texts = new Map();
  const add = (title, text) => {
    const words = text.replace(/\s+/g, " ");
    const known = texts.get(words) ?? { titles: new Set(), text };
    known.titles.add(title);
    texts.set(words, known);
  };
  for (const [title, files] of Object.entries(OTHERS)) {
    files.forEach((file) => add(title, read(path.join(root, file))));
  }
  for (const own of packages) {
    check(own);
    (own.texts.length ? own.texts : missing(own, packages)).forEach((text) => add(own.title, text));
  }
  const rule = "-".repeat(80);
  return [
    INTRODUCTION,
    ...Object.keys(OTHERS),
    "",
    ...new Set(packages.map(({ title, license }) => `${title}: ${license}`)),
    ...[...texts.values()].map(
      ({ titles, text }) => `\n${rule}\n${[...titles].join(", ")}\n${rule}\n\n${text}`
    ),
    `\n${"=".repeat(80)}\n`,
    read(path.join(root, "src/lens/engine/wasm/licenses.txt")),
    "",
  ].join("\n");
}

/** Two plugins, because workers are bundled apart from the page, and before it. */
export function licenses() {
  const folders = new Set();
  let root = "";
  const collect = (bundle) => {
    const ids = Object.values(bundle).flatMap(({ modules }) => Object.keys(modules ?? {}));
    for (const id of ids) {
      const folder = folderOf(id, root);
      if (folder) {
        folders.add(folder);
      } else if (id.endsWith(".css")) {
        styles(read(id)).forEach((name) => folders.add(installed(name, path.dirname(id))));
      }
    }
  };
  return {
    worker: {
      name: "licenses-of-workers",
      generateBundle: (_options, bundle) => collect(bundle),
    },
    page: {
      name: "licenses",
      apply: "build",
      configResolved(config) {
        root = config.root;
      },
      generateBundle(_options, bundle) {
        collect(bundle);
        // Not every server says that a text is in UTF-8. The first character does.
        this.emitFile({ type: "asset", fileName: FILE, source: `\uFEFF${notices(folders, root)}` });
      },
    },
  };
}
