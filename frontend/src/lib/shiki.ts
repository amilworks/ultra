import { createBundledHighlighter } from "shiki/core";
import { createJavaScriptRegexEngine } from "shiki/engine/javascript";

const languageLoaders = {
  bash: () => import("shiki/langs/bash"),
  csv: () => import("shiki/langs/csv"),
  css: () => import("shiki/langs/css"),
  diff: () => import("shiki/langs/diff"),
  dockerfile: () => import("shiki/langs/dockerfile"),
  html: () => import("shiki/langs/html"),
  ini: () => import("shiki/langs/ini"),
  javascript: () => import("shiki/langs/javascript"),
  json: () => import("shiki/langs/json"),
  jsx: () => import("shiki/langs/jsx"),
  markdown: () => import("shiki/langs/markdown"),
  python: () => import("shiki/langs/python"),
  r: () => import("shiki/langs/r"),
  sql: () => import("shiki/langs/sql"),
  toml: () => import("shiki/langs/toml"),
  tsx: () => import("shiki/langs/tsx"),
  typescript: () => import("shiki/langs/typescript"),
  xml: () => import("shiki/langs/xml"),
  yaml: () => import("shiki/langs/yaml"),
} as const;

type SupportedLanguageId = keyof typeof languageLoaders;

const languageAliases: Record<string, SupportedLanguageId | "text"> = {
  console: "bash",
  js: "javascript",
  jsonc: "json",
  plaintext: "text",
  py: "python",
  shell: "bash",
  shellscript: "bash",
  sh: "bash",
  text: "text",
  ts: "typescript",
  yml: "yaml",
  zsh: "bash",
};

const createAppHighlighter = createBundledHighlighter({
  engine: createJavaScriptRegexEngine,
  langs: languageLoaders,
  themes: {
    "github-dark": () => import("shiki/themes/github-dark"),
    "github-light": () => import("shiki/themes/github-light"),
  },
});

type Highlighter = Awaited<ReturnType<typeof createAppHighlighter>>;

let highlighterPromise: Promise<Highlighter> | null = null;

const loadedLanguagePromises = new Map<SupportedLanguageId, Promise<void>>();

const ensureLanguage = (
  highlighter: Highlighter,
  lang: SupportedLanguageId
): Promise<void> => {
  let p = loadedLanguagePromises.get(lang);
  if (!p) {
    p = highlighter.loadLanguage(lang).then(() => undefined);
    loadedLanguagePromises.set(lang, p);
  }
  return p;
};

const resolveLanguage = (language: string): SupportedLanguageId | "text" => {
  const normalized = language.trim().toLowerCase();
  if (!normalized) {
    return "text";
  }
  if (normalized in languageLoaders) {
    return normalized as SupportedLanguageId;
  }
  return languageAliases[normalized] ?? "text";
};

const getHighlighter = async (): Promise<Highlighter> => {
  if (highlighterPromise) {
    return highlighterPromise;
  }
  // NOTE: languageAliases is intentionally NOT passed as `langAlias` here.
  // resolveLanguage() maps user-facing ids to canonical grammar ids before any
  // shiki call, and passing our alias map to shiki creates circular aliases
  // with the grammars' own registered aliases (e.g. our `shellscript -> bash`
  // vs the grammar's `bash -> shellscript`), which throws at tokenize time.
  highlighterPromise = createAppHighlighter({
    langs: [],
    themes: ["github-light", "github-dark"],
  });
  return highlighterPromise;
};

// Both themes were drawn for their own grounds. On the sunk surface code stands on here, these
// colours fall under 4.5:1, so each is replaced by the same hue, one step stronger.
const COLOR_REPLACEMENTS = {
  "github-light": {
    "#d73a49": "#c42f3d",
    "#e36209": "#b04c00",
    "#22863a": "#1f7a35",
    "#6a737d": "#5f6871",
  },
  "github-dark": { "#6a737d": "#8b949e" },
} as const;

export const codeToHtml = async ({
  code,
  lang,
  theme,
}: {
  code: string;
  lang: string;
  theme: "github-light" | "github-dark";
}): Promise<string> => {
  const highlighter = await getHighlighter();
  const source = code || "";
  if (!source) {
    return "<pre><code></code></pre>";
  }
  const resolved = resolveLanguage(lang);
  if (resolved !== "text") {
    await ensureLanguage(highlighter, resolved);
  }
  return highlighter.codeToHtml(source, {
    lang: resolved,
    theme,
    colorReplacements: COLOR_REPLACEMENTS[theme],
  });
};
