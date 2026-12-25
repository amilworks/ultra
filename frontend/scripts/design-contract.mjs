// Meridian design contract: counts what the rules forbid and fails when a count goes up, so the design
// system can only be used more. `pnpm design:check` runs it, and so does design-contract.test.ts.
//
//   node scripts/design-contract.mjs                 check src/ against design-system/budget.json
//   node scripts/design-contract.mjs --list radius   show every place one rule is broken
//   node scripts/design-contract.mjs --write         lower the budget to today's counts (it never raises one)
//
// Options: --src <dir> (default src), --budget <file> (default design-system/budget.json).
// Run it from frontend/, where postcss resolves.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(name); return i < 0 ? fallback : args[i + 1]; };
const SRC = path.resolve(opt("--src", "src")), BUDGET = path.resolve(opt("--budget", "design-system/budget.json"));
const require = createRequire(path.resolve("package.json")), postcss = require("postcss"), ts = require("typescript");

const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(dir, e.name)) : [path.join(dir, e.name)]));
const files = walk(SRC).filter((f) => !/\.(test|spec)\.[a-z]+$/.test(f));
const read = (f) => fs.readFileSync(f, "utf8");
const css = files.filter((f) => f.endsWith(".css")), tsx = files.filter((f) => f.endsWith(".tsx")), code = files.filter((f) => /\.(tsx?|mts|mjs)$/.test(f));

const decls = [], widths = [];
for (const file of css) {
  const at = path.relative(SRC, file), root = postcss.parse(read(file), { from: file });
  root.walkDecls((d) => {
    for (let p = d.parent; p; p = p.parent) if (p.type === "atrule" && p.name === "font-face") return;
    decls.push({ at: `${at}:${d.source.start.line}`, prop: d.prop, value: d.value.replace(/\s+/g, " "), sel: (d.parent.selector ?? `@${d.parent.name}`).replace(/\s+/g, " ") });
    // `md:` and `lg:` are media queries too.
    if (/^--breakpoint-\w+$/.test(d.prop)) widths.push({ at: `${at}:${d.source.start.line}`, width: d.value });
  });
  root.walkAtRules("media", (a) => { for (const m of a.params.matchAll(/(?:(?:min|max)-width:|width\s*[<>]=?)\s*([\d.]+(?:px|rem|em))/g)) widths.push({ at: `${at}:${a.source.start.line}`, width: m[1] }); });
}
const styles = decls.filter((d) => !d.prop.startsWith("--")), cssRule = (test) => styles.filter(test).map((d) => `${d.at}  ${d.sel.slice(0, 70)} { ${d.prop}: ${d.value.slice(0, 60)} }`);
const tsxRule = (re, skip = () => false) => tsx.filter((f) => !skip(path.relative(SRC, f))).flatMap((f) => { const t = read(f); return [...t.matchAll(re)].map((m) => `${path.relative(SRC, f)}:${t.slice(0, m.index).split("\n").length}  ${m[0].trim().slice(0, 60)}`); });

/* `title` is a tooltip on an element, and on a component that passes it down. A component that takes `title`
   for itself (Problem, EmptyState, ListRow) writes it on the page, so its use is not one. An iframe needs one: it is the frame's name. */
const titles = [], writesTitle = new Set();
for (const f of tsx) {
  const root = ts.createSourceFile(f, read(f), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const visit = (n) => {
    const props = ts.isFunctionLike(n) && n.parameters[0]?.name;
    if (props && ts.isObjectBindingPattern(props) && props.elements.some((e) => (e.propertyName ?? e.name).getText() === "title")) {
      let owner = n.name ? n : n.parent;
      while (ts.isCallExpression(owner)) owner = owner.parent; // forwardRef, memo
      if (owner.name) writesTitle.add(owner.name.getText());
    }
    if (ts.isJsxAttribute(n) && n.name.getText() === "title") titles.push({ tag: n.parent.parent.tagName.getText(), hit: `${path.relative(SRC, f)}:${root.getLineAndCharacterOfPosition(n.getStart()).line + 1}  ${n.getText().replace(/\s+/g, " ").slice(0, 60)}` });
    ts.forEachChild(n, visit);
  };
  visit(root);
}

const COLOUR = /#[0-9a-f]{3,8}\b|\b(?:rgb|hsl|oklch|oklab)a?\([^)]*\)/i;
const HUE = /\b(?:text|bg|border|fill|stroke|ring|from|to|via)-(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3}(?:\/\d+)?/g;
/* Comments name tokens without reading them. */
const names = new Set(decls.filter((d) => /^--[\w-]+$/.test(d.prop)).map((d) => d.prop)), source = code.map(read).join("\n").replace(/\/\*[\s\S]*?\*\/|(?<=^|\s)\/\/.*$/gm, "");
for (const re of [/["'`](--[\w-]+)["'`]\s*[:\]]/g, /setProperty\(\s*["'`](--[\w-]+)/g]) for (const m of source.matchAll(re)) names.add(m[1]);
const reads = decls.flatMap((d) => [...d.value.matchAll(/var\(\s*(--[\w-]+)\s*(,)?/g)].map((m) => ({ ...d, name: m[1], fallback: !!m[2] })));
const SUPPLIED = /^--(tw|radix|vh|spacing|color|font|text-(?:xs|sm|base|lg|xl)|sidebar-width|skeleton|initial|normal|toast|cell)/;

/* A token is read by a declaration, by code, or, in @theme, by a class that carries its name. An alias nobody
   reads reads nothing, so what is behind it is unread as well. KEPT are sets kept whole: a swatch for each series,
   and a class for each job in the type table, though answers and notes take theirs in CSS. */
const KEPT = /^--(color-chart-\d|text-reading.*)$/;
const CLASS = {
  color: (n) => `(?:bg|text|border(?:-[trblxyse])?|outline|ring|fill|stroke|from|via|to|divide|decoration|caret|accent|placeholder)-${n}`,
  text: (n) => `text-${n}`,
  radius: (n) => `rounded(?:-[a-z]{1,2})?-${n}`,
  breakpoint: (n) => `(?:max-)?${n}(?=:)`,
  default: () => "", // Tailwind reads these itself.
};
const themed = new Set(decls.filter((d) => d.sel === "@theme").map((d) => d.prop)), classes = `${source}\n${css.map(read).join("\n").match(/@apply[^;]+/g)?.join("\n") ?? ""}`;
const inCode = new Set(source.replace(/["'`]--[\w-]+["'`]\s*[:\]]|setProperty\(\s*["'`]--[\w-]+/g, "").match(/--[a-z][\w-]*/g));
const asClass = (name) => { const [, space, n] = name.match(/^--([a-z]+)-(.+?)(?:--[a-z-]+)?$/) ?? []; return themed.has(name) && !!CLASS[space] && new RegExp(`(?<![\\w-])${CLASS[space](n)}(?![\\w-])`).test(classes); };
const numbered = [...inCode].filter((n) => n.endsWith("-")); // `var(--chart-${n})`
const alive = new Set([...names].filter((n) => inCode.has(n) || asClass(n) || KEPT.test(n) || numbered.some((start) => n.startsWith(start) && /^\d+$/.test(n.slice(start.length)))));
for (const r of reads) if (!r.prop.startsWith("--")) alive.add(r.name);
for (let before = -1; before !== alive.size;) { before = alive.size; for (const r of reads) if (alive.has(r.prop)) alive.add(r.name); }

export const RULES = {
  "type-size": ["font sizes that do not read a type token", cssRule((d) => d.prop === "font-size" && !/var\(--|^(inherit|0|1em|100%|unset)$/.test(d.value))],
  "type-class": ["Tailwind sizes and corners written as a number", tsxRule(/\b(?:text|rounded|leading|tracking)-\[[\d.-]+(?:px|rem|em)?\]/g)],
  "radius": ["corner radii that do not read a radius role", cssRule((d) => /^border(-(top|bottom)-(left|right))?-radius$/.test(d.prop) && !/var\(--|^(0|0px|inherit|50%|unset)$/.test(d.value))],
  "shadow": ["shadows other than the one float shadow", cssRule((d) => d.prop === "box-shadow" && !/^(none|inherit|unset)$|^var\(--/.test(d.value))],
  "colour": ["colour literals outside the token blocks", cssRule((d) => COLOUR.test(d.value))],
  "hue-class": ["raw palette classes in components", tsxRule(HUE)],
  "hex-in-tsx": ["hex colours in components", tsxRule(/["'`(:\s](#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b/g)],
  "ring-as-shadow": ["focus rings drawn as a shadow, which box-shadow: none erases", tsxRule(/focus-visible:ring-\[?[\w.]+\]?/g)],
  "undefined-token": ["reads of a token nobody defines, so the declaration is dropped", reads.filter((r) => !names.has(r.name) && !r.fallback && !SUPPLIED.test(r.name)).map((r) => `${r.at}  ${r.sel.slice(0, 70)} { ${r.prop}: var(${r.name}) }`)],
  "unread-token": ["tokens defined and never read", [...names].filter((n) => !alive.has(n) && !/^--(tw|animate)/.test(n)).map((n) => `${decls.find((d) => d.prop === n)?.at ?? "code"}  ${n}`)],
  // In px alone: a rem in a media query grows with the browser's own letter, and the two then part company.
  "breakpoint": ["distinct widths in media queries other than 720px and 1080px", [...new Set(widths.map((w) => w.width))].filter((width) => !["719px", "719.98px", "720px", "1079px", "1079.98px", "1080px"].includes(width)).map((width) => `${widths.find((w) => w.width === width).at}  ${width}`)],
  "layer": ["z-index values that do not read a layer token", cssRule((d) => d.prop === "z-index" && !/var\(--|^(auto|inherit|0|1|-1)$/.test(d.value))],
  "native-title": ["title attributes doing a tooltip's job", titles.filter((t) => t.tag !== "iframe" && !writesTitle.has(t.tag)).map((t) => t.hit)],
  "raw-button": ["buttons that skip the shared Button", tsxRule(/<button\b/g, (f) => f.startsWith("components/ui/"))],
};

const only = opt("--list");
if (only) { if (!RULES[only]) { console.error(`No rule "${only}". Rules: ${Object.keys(RULES).join(", ")}`); process.exit(2); } console.log(RULES[only][1].join("\n")); process.exit(0); }
const budget = fs.existsSync(BUDGET) ? JSON.parse(read(BUDGET)) : null, next = {}; let over = 0;
for (const [id, [what, hits]] of Object.entries(RULES)) {
  const n = hits.length, cap = budget?.[id]; next[id] = Math.min(n, cap ?? n);
  const verdict = cap === undefined ? "no budget" : n > cap ? `OVER by ${n - cap}` : n < cap ? `ok, ${cap - n} under` : "ok"; if (cap !== undefined && n > cap) over++;
  console.log(`${id.padEnd(16)} ${String(n).padStart(4)}  ${verdict.padEnd(14)} ${what}`);
}
if (args.includes("--write")) { fs.mkdirSync(path.dirname(BUDGET), { recursive: true }); fs.writeFileSync(BUDGET, JSON.stringify(next, null, 2) + "\n"); console.log(`Budget written to ${BUDGET}`); }
if (over) { console.error(`\n${over} rule${over > 1 ? "s are" : " is"} over budget. Run with --list <rule> to see where.`); process.exit(1); }
