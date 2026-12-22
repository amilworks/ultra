/* What "/" can insert. */

import type { NotesEditorAction } from "@/components/notes/MarkdownNoteEditor";

export type SlashBlock = {
  id: string;
  label: string;
  /** The Markdown a person could type instead, shown at the end of the row. */
  hint?: string;
  /** Other words that find it. */
  keywords?: string;
  insert: string;
  /** What the formatted editor does instead, where the Markdown alone comes out as something else. */
  action?: NotesEditorAction;
  cursorOffset?: number;
};

export const SLASH_BLOCKS: SlashBlock[] = [
  {
    id: "observation",
    label: "Observation",
    keywords: "scientific block",
    // NBSP survives Markdown parsing so the writer's first word never welds
    // itself to the label before the next serialization pass.
    insert: "> **Observation:**\u00a0",
  },
  {
    id: "decision",
    label: "Decision",
    keywords: "scientific block",
    insert: "> **Decision:**\u00a0",
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    keywords: "scientific block",
    insert: "> **Hypothesis:**\u00a0",
  },
  { id: "heading", label: "Heading", hint: "##", insert: "## " },
  { id: "todo", label: "To-do list", hint: "- [ ]", insert: "- [ ] ", action: "task" },
  { id: "bullets", label: "Bulleted list", hint: "-", insert: "- " },
  {
    id: "table",
    label: "Table",
    keywords: "3 columns",
    insert: "| Column | Column | Column |\n| --- | --- | --- |\n|  |  |  |\n",
  },
  {
    id: "code",
    label: "Code",
    hint: "```",
    insert: "```python\n\n```",
    cursorOffset: 10,
  },
  { id: "divider", label: "Divider", hint: "---", insert: "---\n", action: "divider" },
  { id: "quote", label: "Quote", hint: ">", insert: "> " },
  // Sentinels: handled by the page, not by direct insertion.
  { id: "resource", label: "Ultra resource", hint: "@", keywords: "link existing", insert: "" },
  { id: "media", label: "Upload file", keywords: "add to resources", insert: "" },
];

export const matchingSlashBlocks = (query: string): SlashBlock[] => {
  const normalized = query.trim().toLocaleLowerCase();
  if (!normalized) {
    return SLASH_BLOCKS;
  }
  return SLASH_BLOCKS.filter((block) =>
    `${block.label} ${block.hint ?? ""} ${block.keywords ?? ""} ${block.id}`
      .toLocaleLowerCase()
      .includes(normalized)
  );
};
