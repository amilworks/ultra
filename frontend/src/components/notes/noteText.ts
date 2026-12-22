/* How a note is named, dated and summed up in one line. Shared by the list and the page. */

import type { NoteListItem } from "@/lib/api";

/* The marks go and the words stay. The underscore in a file name, "3 * 4", "~5 cm" and "a > b" are words. */
const withoutMarks = (text: string): string =>
  text
    .replace(/<br\s*\/?>|&#x20;/gi, " ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/==([^=\n]+)==/g, "$1")
    .replace(/~~|`/g, "")
    .replace(/(?<![\p{L}\p{N}\\*])\*+(?=[^\s*])|(?<=[^\s\\*])\*+(?![\p{L}\p{N}*])/gu, "")
    .replace(/(?<![\p{L}\p{N}\\_])(_{1,3})(?=[^\s_])(.*?[^\s\\_])\1(?![\p{L}\p{N}_])/gu, "$2")
    .replace(/\\([!-/:-@[-`{-~])/g, "$1");

export const titleFromBody = (markdown: string): string => {
  const firstLine = markdown
    .split("\n")
    .map((line) => {
      const cleaned = withoutMarks(
        line
          .replace(/^\s*```.*$/, "")
          .replace(/^#{1,6}\s+/, "")
          .replace(/^>\s*/, "")
          .replace(/^[-*+]\s+(?:\[[ xX]\]\s*)?/, "")
          .replace(/^\d+[.)]\s+/, "")
      ).trim();
      return cleaned.replace(/^(?:Observation|Decision|Hypothesis)\s*:\s*/i, "").trim();
    })
    .find(Boolean);
  if (!firstLine) {
    return "";
  }
  return firstLine.length > 64 ? `${firstLine.slice(0, 63).trimEnd()}…` : firstLine;
};

export const relativeTime = (iso: string): string => {
  const then = new Date(iso);
  const now = new Date();
  if (!Number.isFinite(then.getTime())) {
    return "";
  }
  const seconds = Math.round((now.getTime() - then.getTime()) / 1000);
  if (seconds < 45) return "just now";
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  return then.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    // A date without its year reads as this year's.
    ...(then.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
};

export const noteContentUpdatedAt = (
  note: Pick<NoteListItem, "content_updated_at" | "updated_at">
): string => note.content_updated_at || note.updated_at;

export const sortBrowseNotes = (notes: readonly NoteListItem[]): NoteListItem[] =>
  [...notes].sort((left, right) => {
    if (left.pinned !== right.pinned) return left.pinned ? -1 : 1;
    const byContentTime =
      new Date(noteContentUpdatedAt(right)).getTime() -
      new Date(noteContentUpdatedAt(left)).getTime();
    return byContentTime || left.note_id.localeCompare(right.note_id);
  });

const cleanSnippet = (snippet: string): string =>
  withoutMarks(
    snippet
      // Fences, table rules and dividers are drawn in the note; in one line of text they are noise.
      .replace(/^[ \t]*(?:```.*|\|[|: \t-]*|[|: \t-]*-{2,}[|: \t-]*)$/gm, "")
      .replace(/^[ \t]*(?:>[ \t]?)+/gm, "")
      .replace(/^#+\s+/gm, "")
      .replace(/^\s*[-*+]\s+(?:\[[ xX]\]\s*)?/gm, "")
      .replace(/(?<!\\)\|/g, " ")
  )
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 160);

export const listTitle = (item: Pick<NoteListItem, "title" | "snippet">): string =>
  item.title.trim() || titleFromBody(item.snippet) || "Untitled";

export const listSnippet = (item: Pick<NoteListItem, "title" | "snippet">): string => {
  const lines = item.snippet.split("\n");
  const firstMeaningfulLine = lines.findIndex((line) => Boolean(titleFromBody(line)));
  if (item.title.trim()) {
    if (
      firstMeaningfulLine >= 0 &&
      titleFromBody(lines[firstMeaningfulLine]).toLocaleLowerCase() ===
        item.title.trim().toLocaleLowerCase()
    ) {
      return cleanSnippet(lines.slice(firstMeaningfulLine + 1).join("\n"));
    }
    return cleanSnippet(item.snippet) || "Empty note";
  }
  if (firstMeaningfulLine < 0) {
    return "";
  }
  return cleanSnippet(lines.slice(firstMeaningfulLine + 1).join("\n"));
};
