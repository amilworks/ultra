import { Check, Copy } from "lucide-react";
import React, { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/tooltip";
import {
  isShellLikeLanguage,
  normalizeCodeForClipboard,
  normalizeCodeForDisplay,
  writeClipboardText,
} from "@/lib/clipboard";
import { cn } from "@/lib/utils";

export type CodeBlockProps = {
  children?: React.ReactNode;
  className?: string;
} & React.HTMLProps<HTMLDivElement>;

function CodeBlock({ children, className, ...props }: CodeBlockProps) {
  return (
    <div
      className={cn(
        "not-prose group/codeblock flex w-full flex-col overflow-hidden rounded-card bg-sunk",
        className
      )}
      {...props}
    >
      {children}
    </div>
  );
}

export type CodeBlockCodeProps = {
  code: string;
  language?: string;
  theme?: "auto" | "github-light" | "github-dark";
  showToolbar?: boolean;
  showLanguage?: boolean;
  showCopyButton?: boolean;
  className?: string;
} & React.HTMLProps<HTMLDivElement>;

const formatLanguageLabel = (language: string): string => {
  const trimmed = language.trim().toLowerCase();
  if (!trimmed) {
    return "Plain text";
  }
  const canonicalLabels: Record<string, string> = {
    bash: "Bash",
    console: "Terminal",
    csv: "CSV",
    css: "CSS",
    dockerfile: "Dockerfile",
    html: "HTML",
    ini: "INI",
    javascript: "JavaScript",
    json: "JSON",
    jsonc: "JSONC",
    jsx: "JSX",
    markdown: "Markdown",
    plaintext: "Plain text",
    shell: "Shell",
    shellscript: "Shell",
    sh: "Shell",
    sql: "SQL",
    text: "Plain text",
    toml: "TOML",
    tsx: "TSX",
    typescript: "TypeScript",
    xml: "XML",
    yaml: "YAML",
    yml: "YAML",
    zsh: "Zsh",
  };
  if (canonicalLabels[trimmed]) {
    return canonicalLabels[trimmed];
  }
  return trimmed
    .split(/[-_]/g)
    .map((chunk) => (chunk ? chunk[0].toUpperCase() + chunk.slice(1) : chunk))
    .join(" ");
};

const escapeHtml = (input: string): string =>
  input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

const useResolvedTheme = (): "light" | "dark" => {
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">(() => {
    if (typeof document === "undefined") {
      return "light";
    }
    return document.documentElement.classList.contains("dark") ? "dark" : "light";
  });

  useEffect(() => {
    if (typeof document === "undefined") {
      return;
    }
    const updateTheme = () => {
      setResolvedTheme(
        document.documentElement.classList.contains("dark") ? "dark" : "light"
      );
    };
    updateTheme();

    const observer = new MutationObserver(updateTheme);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });

    const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
    const onMediaChange = () => updateTheme();
    if (typeof mediaQuery.addEventListener === "function") {
      mediaQuery.addEventListener("change", onMediaChange);
    } else {
      mediaQuery.addListener(onMediaChange);
    }

    return () => {
      observer.disconnect();
      if (typeof mediaQuery.removeEventListener === "function") {
        mediaQuery.removeEventListener("change", onMediaChange);
      } else {
        mediaQuery.removeListener(onMediaChange);
      }
    };
  }, []);

  return resolvedTheme;
};

// Giant code blocks (e.g. a tool dumping a large file) are clamped to this many lines by default:
// only the preview is highlighted and mounted, with a toggle to expand the full content on demand.
// Copy always yields the complete source regardless of clamp state.
const MAX_CODE_PREVIEW_LINES = 400;

function CodeBlockCode({
  code,
  language = "text",
  theme = "auto",
  showToolbar = true,
  showLanguage = true,
  showCopyButton = true,
  className,
  ...props
}: CodeBlockCodeProps) {
  const resolvedTheme = useResolvedTheme();
  const [highlightedHtml, setHighlightedHtml] = useState<string | null>(null);
  const [isCopied, setIsCopied] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const codeText = useMemo(() => String(code ?? ""), [code]);
  const displayCodeText = useMemo(
    () => normalizeCodeForDisplay(codeText),
    [codeText]
  );
  const languageText = useMemo(() => String(language || "text"), [language]);
  const copyLabel = isShellLikeLanguage(languageText.trim().toLowerCase())
    ? "Copy command"
    : "Copy code";
  const lineCount = useMemo(
    () => (displayCodeText ? displayCodeText.split("\n").length : 0),
    [displayCodeText]
  );
  const isClampable = lineCount > MAX_CODE_PREVIEW_LINES;
  const isClamped = isClampable && !expanded;
  const sourceForDisplay = useMemo(
    () =>
      isClamped
        ? displayCodeText.split("\n").slice(0, MAX_CODE_PREVIEW_LINES).join("\n")
        : displayCodeText,
    [displayCodeText, isClamped]
  );
  const themeName = useMemo<"github-light" | "github-dark">(() => {
    if (theme === "github-light" || theme === "github-dark") {
      return theme;
    }
    return resolvedTheme === "dark" ? "github-dark" : "github-light";
  }, [resolvedTheme, theme]);

  useEffect(() => {
    let cancelled = false;
    const source = sourceForDisplay;

    const renderHighlight = async () => {
      if (!source) {
        if (!cancelled) {
          setHighlightedHtml("<pre><code></code></pre>");
        }
        return;
      }
      try {
        const { codeToHtml } = await import("@/lib/shiki");
        const html = await codeToHtml({
          code: source,
          lang: languageText,
          theme: themeName,
        });
        if (!cancelled) {
          setHighlightedHtml(html);
        }
        return;
      } catch {
        try {
          const { codeToHtml } = await import("@/lib/shiki");
          const fallback = await codeToHtml({
            code: source,
            lang: "text",
            theme: themeName,
          });
          if (!cancelled) {
            setHighlightedHtml(fallback);
          }
        } catch {
          if (!cancelled) {
            setHighlightedHtml(`<pre><code>${escapeHtml(source)}</code></pre>`);
          }
        }
      }
    };

    void renderHighlight();
    return () => {
      cancelled = true;
    };
  }, [sourceForDisplay, languageText, themeName]);

  const onCopy = async () => {
    const source = normalizeCodeForClipboard(codeText, languageText);
    if (!source) {
      return;
    }
    try {
      await writeClipboardText(source);
      setIsCopied(true);
      window.setTimeout(() => setIsCopied(false), 1500);
    } catch {
      setIsCopied(false);
    }
  };

  const contentClassName = cn("pk-code-render w-full", className);

  return (
    <div className="relative">
      {showToolbar || showCopyButton ? (
        <div className="flex h-(--control) items-center justify-between gap-3 pr-1 pl-4 text-caption text-muted-foreground">
          <span className="min-w-0 truncate">
            {showLanguage ? formatLanguageLabel(languageText) : null}
          </span>
          {showCopyButton ? (
            <Tip label={isCopied ? "Copied" : copyLabel}>
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                className="pointer-coarse:after:-inset-x-1"
                aria-label={isCopied ? "Copied" : copyLabel}
                onClick={onCopy}
              >
                {isCopied ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
              </Button>
            </Tip>
          ) : null}
        </div>
      ) : null}
      {highlightedHtml ? (
        <div
          className={contentClassName}
          dangerouslySetInnerHTML={{ __html: highlightedHtml }}
          {...props}
        />
      ) : (
        <div className={contentClassName} {...props}>
          <pre>
            <code>{sourceForDisplay}</code>
          </pre>
        </div>
      )}
      {isClampable ? (
        <div className="flex justify-center p-1">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-expanded={expanded}
            onClick={() => setExpanded((value) => !value)}
          >
            {expanded ? "Collapse" : `Show all ${lineCount.toLocaleString()} lines`}
          </Button>
        </div>
      ) : null}
    </div>
  );
}

export { CodeBlockCode, CodeBlock };
