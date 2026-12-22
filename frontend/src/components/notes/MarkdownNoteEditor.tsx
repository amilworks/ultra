/* Markdown mode — the doc-style editing surface over a plain-markdown note.
 *
 * The contract this component keeps (see the dual-mode design):
 * - body_markdown is the ONLY format. The ProseMirror document is a live
 *   view of it; serialization is remark-stringify pinned to the house
 *   dialect (`-` bullets, `---` rules) plus the ==highlight== handler.
 * - Opening a note never rewrites it: markdown leaves this component only
 *   through reportMarkdown, which knows what opening does to a text. The
 *   listener calls it after a pause in the typing, the page's settle at once.
 * - Typography rides the SAME pk-message-content voice chat answers use —
 *   the editable surface IS the rendered note (no separate preview).
 * - ultra://resource media render through node views resolved against the
 *   Resources download endpoint, exactly like the old preview did.
 *
 * The chunk is heavy (ProseMirror + remark), so NotesPage lazy-loads this
 * file only when a Markdown-mode note is open.
 */

import { useCallback, useEffect, useMemo, useRef } from "react";

import {
  commandsCtx,
  defaultValueCtx,
  editorViewCtx,
  editorViewOptionsCtx,
  parserCtx,
  remarkStringifyOptionsCtx,
  rootCtx,
  serializerCtx,
  Editor,
} from "@milkdown/kit/core";
import type { Ctx } from "@milkdown/kit/ctx";
import {
  bulletListSchema,
  commonmark,
  emphasisSchema,
  headingSchema,
  hrSchema,
  imageSchema,
  inlineCodeSchema,
  linkSchema,
  liftListItemCommand,
  listItemSchema,
  paragraphSchema,
  sinkListItemCommand,
  strongSchema,
  toggleEmphasisCommand,
  toggleInlineCodeCommand,
  toggleLinkCommand,
  toggleStrongCommand,
  turnIntoTextCommand,
  updateLinkCommand,
  wrapInBlockquoteCommand,
  wrapInBulletListCommand,
  wrapInHeadingCommand,
  wrapInOrderedListCommand,
} from "@milkdown/kit/preset/commonmark";
import {
  addColAfterCommand,
  addRowAfterCommand,
  gfm,
  goToNextTableCellCommand,
  goToPrevTableCellCommand,
  insertTableCommand,
  toggleStrikethroughCommand,
  strikethroughSchema,
} from "@milkdown/kit/preset/gfm";
import { clipboard } from "@milkdown/kit/plugin/clipboard";
import { cursor } from "@milkdown/kit/plugin/cursor";
import { history } from "@milkdown/kit/plugin/history";
import { listener, listenerCtx } from "@milkdown/kit/plugin/listener";
import { trailing } from "@milkdown/kit/plugin/trailing";
import { exitCode } from "@milkdown/kit/prose/commands";
import { Fragment, type MarkType, type Node as ProseNode, Slice } from "@milkdown/kit/prose/model";
import {
  type EditorState,
  Plugin,
  PluginKey,
  Selection,
  TextSelection,
} from "@milkdown/kit/prose/state";
import { deleteColumn, deleteRow, deleteTable } from "@milkdown/kit/prose/tables";
import {
  Decoration,
  DecorationSet,
  type EditorView,
  type NodeViewConstructor,
} from "@milkdown/kit/prose/view";
import { $prose, $useKeymap, $view, callCommand } from "@milkdown/kit/utils";
import { Milkdown, MilkdownProvider, useEditor } from "@milkdown/react";

import { parseUltraResourceRef, VIDEO_EXTENSION_PATTERN } from "@/lib/ultraResource";
import { noteTaskItem, withNotesDialect } from "@/components/notes/notesDialect";
import { notesMath } from "@/components/notes/notesMath";
import { sanitizePastedHtml } from "@/components/notes/notesPaste";
// KaTeX styles ride this lazy chunk — the same stylesheet the chat renderer
// loads with its math enhancement.
import "katex/dist/katex.min.css";
import {
  highlightSchema,
  toggleHighlightCommand,
  ultraHighlight,
} from "@/components/notes/notesHighlight";

export type NotesEditorAction =
  | "bold"
  | "italic"
  | "strike"
  | "code"
  | "highlight"
  | "quote"
  | "bullet"
  | "ordered"
  | "h2"
  | "h3"
  | "body"
  | "task"
  | "divider"
  | "table"
  | "rowBelow"
  | "rowDelete"
  | "colRight"
  | "colDelete"
  | "tableDelete";

export type NotesActiveStates = {
  bold: boolean;
  italic: boolean;
  strike: boolean;
  code: boolean;
  highlight: boolean;
  link: boolean;
  linkHref: string | null;
  block: "h2" | "h3" | "body" | "other";
  /** Caret inside a table — the page reveals contextual row/column controls. */
  inTable: boolean;
};

export const IDLE_ACTIVE_STATES: NotesActiveStates = {
  bold: false,
  italic: false,
  strike: false,
  code: false,
  highlight: false,
  link: false,
  linkHref: null,
  block: "body",
  inTable: false,
};

export type NotesEditorHandle = {
  exec: (action: NotesEditorAction) => void;
  applyLink: (href: string) => void;
  removeLink: () => void;
  /** Puts blocks at the caret, and the caret at their end. */
  insertMarkdown: (markdown: string) => void;
  /** Writes over what was typed to open a menu, its "/" or "@" included: with nothing, for the choice that
      takes its place, or with what is now in the menu's own field. */
  replaceMenuText: (text: string) => void;
  /** What Enter does at the caret, when it was pressed in a menu's own field. */
  enter: () => void;
  /** Reports what was typed since the last report. By itself the editor waits for a pause in the typing. */
  settle: () => void;
  /** Where the caret is, or null while the focus is somewhere else. */
  caret: () => number | null;
  /** Without a place, the caret goes back to where it was. */
  focus: (caret?: number) => void;
};

export type NotesEditorAnchor = {
  left: number;
  top: number;
  bottom: number;
};

export type NotesEditorMenuRequest = {
  kind: "blocks" | "resources";
  anchor: NotesEditorAnchor;
};

export type MarkdownNoteEditorProps = {
  defaultMarkdown: string;
  /** Resolves a Resources file id to its download URL (apiClient-bound). */
  resourceUrl: (fileId: string) => string;
  onMarkdownChange: (markdown: string) => void;
  onBlur: (event: FocusEvent) => void;
  onActiveStatesChange: (states: NotesActiveStates) => void;
  onSelectionAnchorChange: (anchor: NotesEditorAnchor | null) => void;
  /** Where the caret is and, inside a table, where that table is. */
  onCaretAnchorChange: (anchor: NotesEditorAnchor | null, table: NotesEditorAnchor | null) => void;
  onMenuRequest: (request: NotesEditorMenuRequest) => void;
  /** What stands in the text from that "/" or "@" to the caret. Null once the caret has left it. */
  onMenuTextChange: (text: string | null) => void;
  /** The page sees a key first: an open menu is walked with it, and Escape, which ProseMirror would claim
      without a use for it, may leave the note. */
  onMenuKeyDown: (event: KeyboardEvent) => boolean;
  /** FilePickerBridge pattern: the page captures the imperative surface. */
  bindApi: (api: NotesEditorHandle | null) => void;
};

/* GDocs-muscle-memory shortcuts on top of the preset defaults (⌘B/⌘I/⌘E and
   ⌘⌥1-6 ship with commonmark). Tab walks table cells and nests list items —
   command chaining returns false elsewhere so focus behaves normally. */
const notesKeymap = $useKeymap("ultraNotesKeymap", {
  StrikeLikeDocs: {
    shortcuts: "Mod-Shift-x",
    command: (ctx) => {
      const commands = ctx.get(commandsCtx);
      return () => commands.call(toggleStrikethroughCommand.key);
    },
  },
  OrderedLikeDocs: {
    shortcuts: "Mod-Shift-7",
    command: (ctx) => {
      const commands = ctx.get(commandsCtx);
      return () => commands.call(wrapInOrderedListCommand.key);
    },
  },
  BulletLikeDocs: {
    shortcuts: "Mod-Shift-8",
    command: (ctx) => {
      const commands = ctx.get(commandsCtx);
      return () => commands.call(wrapInBulletListCommand.key);
    },
  },
  QuoteLikeDocs: {
    shortcuts: "Mod-Shift-9",
    command: (ctx) => {
      const commands = ctx.get(commandsCtx);
      return () => commands.call(wrapInBlockquoteCommand.key);
    },
  },
  TableOrListTab: {
    shortcuts: "Tab",
    command: (ctx) => {
      const commands = ctx.get(commandsCtx);
      return () =>
        commands.call(goToNextTableCellCommand.key) ||
        // Docs/Word basic: Tab in the LAST cell grows the table by a row.
        // addRowAfter succeeds only inside a table, so prose is untouched.
        (commands.call(addRowAfterCommand.key) &&
          commands.call(goToNextTableCellCommand.key)) ||
        commands.call(sinkListItemCommand.key);
    },
  },
  TableOrListShiftTab: {
    shortcuts: "Shift-Tab",
    command: (ctx) => {
      const commands = ctx.get(commandsCtx);
      return () =>
        commands.call(goToPrevTableCellCommand.key) || commands.call(liftListItemCommand.key);
    },
  },
  /* ⌘⏎ steps out of a code block (or any block that eats Enter) into a fresh
     paragraph below — the deliberate exit; ArrowDown works too because the
     trailing plugin keeps a paragraph after every last block. */
  ExitCodeBlock: {
    shortcuts: "Mod-Enter",
    command: (ctx) => {
      return () => {
        const view = ctx.get(editorViewCtx);
        return exitCode(view.state, view.dispatch);
      };
    },
  },
});

const markIsActive = (state: EditorState, type: MarkType | undefined): boolean => {
  if (!type) {
    return false;
  }
  const { empty, from, to, $from } = state.selection;
  if (empty) {
    return Boolean(type.isInSet(state.storedMarks ?? $from.marks()));
  }
  return state.doc.rangeHasMark(from, to, type);
};

/* "/" and "@" at the start of a line open a menu, but they are words in the note all the same, and so is what
   is typed after them: nothing is held back, so there is nothing to lose. This only remembers where they
   start, until the caret goes somewhere else. */
const menuTextKey = new PluginKey<number | null>("notesMenuText");

const menuTextFrom = (start: number, { doc, selection }: EditorState): string | null => {
  const { empty, $head } = selection;
  if (!empty || start < $head.start() || start >= $head.pos) return null;
  const text = doc.textBetween(start, $head.pos);
  return /^[/@]/.test(text) ? text : null;
};

const menuText = (state: EditorState): string | null => {
  const start = menuTextKey.getState(state) ?? null;
  return start === null ? null : menuTextFrom(start, state);
};

/* Puts blocks at the caret and the caret at their end. ProseMirror alone would go on to the paragraph after
   them, or select a last one that has no text. */
const insertBlocks = (view: EditorView, blocks: Fragment): void => {
  const { tr, selection } = view.state;
  const { openStart, openEnd } = selection.content();
  tr.replaceSelection(new Slice(blocks, openStart, openEnd));
  let end = tr.selection.to;
  tr.mapping.maps[tr.mapping.maps.length - 1]?.forEach((_from, _to, _start, insertedTo) => {
    end = insertedTo;
  });
  const $end = tr.doc.resolve(end);
  // Put in front of a line's text, they end where that text begins.
  const beforeText = openEnd === 0 && $end.parent.isTextblock && $end.parentOffset === 0;
  const inside = Selection.findFrom(beforeText ? tr.doc.resolve($end.before()) : $end, -1, true);
  // What is typed next is new text: not more of a link that was just put in.
  view.dispatch((inside ? tr.setSelection(inside) : tr).setStoredMarks([]).scrollIntoView());
};

/* The table's own controls stand over the table, so the row being written stays in sight. */
const tableAnchorAt = (view: EditorView): NotesEditorAnchor | null => {
  const { $from } = view.state.selection;
  for (let depth = $from.depth; depth > 0; depth -= 1) {
    if ($from.node(depth).type.name !== "table") continue;
    const dom = view.nodeDOM($from.before(depth));
    if (!(dom instanceof HTMLElement)) return null;
    const { left, top, bottom } = dom.getBoundingClientRect();
    return { left, top, bottom };
  }
  return null;
};

const readActiveStates = (ctx: Ctx, state: EditorState): NotesActiveStates => {
  const { $from } = state.selection;
  let block: NotesActiveStates["block"] = "body";
  let inTable = false;
  for (let depth = $from.depth; depth >= 0; depth -= 1) {
    const node = $from.node(depth);
    if (node.type.name === "table") {
      inTable = true;
    }
    if (block === "body" && node.type === headingSchema.type(ctx)) {
      const level = Number(node.attrs.level ?? 0);
      block = level === 2 ? "h2" : level === 3 ? "h3" : "other";
    }
  }
  const linkType = linkSchema.type(ctx);
  const linkActive = markIsActive(state, linkType);
  let linkHref: string | null = null;
  if (linkActive) {
    if (state.selection.empty) {
      const mark = linkType.isInSet(state.storedMarks ?? $from.marks());
      linkHref = mark ? String(mark.attrs.href ?? "") : null;
    } else {
      // At a link's left boundary, $from.marks() can describe the preceding
      // plain text. Read the selected content that made the link active.
      state.doc.nodesBetween(state.selection.from, state.selection.to, (node) => {
        const mark = linkType.isInSet(node.marks);
        if (linkHref === null && mark) {
          linkHref = String(mark.attrs.href ?? "");
        }
      });
    }
  }
  return {
    bold: markIsActive(state, strongSchema.type(ctx)),
    italic: markIsActive(state, emphasisSchema.type(ctx)),
    strike: markIsActive(state, strikethroughSchema.type(ctx)),
    code: markIsActive(state, inlineCodeSchema.type(ctx)),
    highlight: markIsActive(state, highlightSchema.type(ctx)),
    link: linkActive,
    linkHref,
    block,
    inTable,
  };
};

/* Clicking a task checkbox toggles it. The box renders in the list gutter —
   OUTSIDE the item's content box — so the click arrives as a position, not
   a node: handleClick (not handleClickOn) is the hook that always fires.
   Any click left of the item's content edge is the checkbox, unambiguously.
   Serialization is just [x] ⇄ [ ]. */
const taskTogglePlugin = $prose(
  () =>
    new Plugin({
      props: {
        decorations: (state) => {
          const decorations: Decoration[] = [];
          state.doc.descendants((node, pos) => {
            if (node.type.name !== "list_item" || node.attrs.checked == null) {
              return;
            }
            decorations.push(
              Decoration.node(pos, pos + node.nodeSize, {
                role: "checkbox",
                "aria-checked": node.attrs.checked ? "true" : "false",
                "aria-label": node.textContent.trim() || "Task",
                tabindex: "0",
              })
            );
          });
          return DecorationSet.create(state.doc, decorations);
        },
        handleKeyDown: (view, event) => {
          if (event.key !== " " && event.key !== "Enter") return false;
          const target = event.target;
          if (!(target instanceof HTMLElement)) return false;
          const taskItem = target.closest<HTMLElement>(
            'li[data-item-type="task"][role="checkbox"]'
          );
          if (!taskItem || !view.dom.contains(taskItem)) return false;
          let insidePos: number;
          try {
            insidePos = view.posAtDOM(taskItem, 0);
          } catch {
            return false;
          }
          // A DOM position at offset zero is normally the first position
          // *inside* the list item. Resolve the enclosing node boundary; using
          // the inside position directly points at its paragraph child.
          const itemPos = [insidePos - 1, insidePos].find((candidate) => {
            if (candidate < 0 || candidate >= view.state.doc.content.size) {
              return false;
            }
            const candidateNode = view.state.doc.nodeAt(candidate);
            return candidateNode?.type.name === "list_item" && candidateNode.attrs.checked != null;
          });
          if (itemPos == null) {
            return false;
          }
          const item = view.state.doc.nodeAt(itemPos);
          if (item?.type.name !== "list_item" || item.attrs.checked == null) {
            return false;
          }
          event.preventDefault();
          view.dispatch(
            view.state.tr.setNodeMarkup(itemPos, undefined, {
              ...item.attrs,
              checked: !item.attrs.checked,
            })
          );
          // The item is drawn anew, and the focus would go with the old one.
          const drawn = view.nodeDOM(itemPos);
          if (drawn instanceof HTMLElement) drawn.focus();
          return true;
        },
        handleClick: (view, pos, event) => {
          const $pos = view.state.doc.resolve(pos);
          let item: ProseNode | null = null;
          let itemPos: number | null = null;
          // Gutter clicks (where the box actually lives) resolve BETWEEN
          // items, at bullet_list depth — the clicked item is nodeAfter. It
          // goes first: around a nested item its parent is an ancestor.
          if ($pos.nodeAfter?.type.name === "list_item" && $pos.nodeAfter.attrs.checked != null) {
            item = $pos.nodeAfter;
            itemPos = pos;
          }
          // Clicks inside the item's text resolve deep — walk the ancestors.
          for (let depth = $pos.depth; depth > 0 && !item; depth -= 1) {
            const node = $pos.node(depth);
            if (node.type.name === "list_item" && node.attrs.checked != null) {
              item = node;
              itemPos = $pos.before(depth);
            }
          }
          if (!item || itemPos == null) {
            return false;
          }
          const dom = view.nodeDOM(itemPos);
          if (
            !(dom instanceof HTMLElement) ||
            event.clientX > dom.getBoundingClientRect().left - 2
          ) {
            return false;
          }
          view.dispatch(
            view.state.tr.setNodeMarkup(itemPos, undefined, {
              ...item.attrs,
              checked: !item.attrs.checked,
            })
          );
          return true;
        },
      },
    })
);

function MarkdownNoteEditorCore({
  defaultMarkdown,
  resourceUrl,
  onMarkdownChange,
  onBlur,
  onActiveStatesChange,
  onSelectionAnchorChange,
  onCaretAnchorChange,
  onMenuRequest,
  onMenuTextChange,
  onMenuKeyDown,
  bindApi,
}: MarkdownNoteEditorProps) {
  /* The editor is created once per mount (the page keys this component by
     note id); callbacks flow through refs so the factory never goes stale. */
  const callbacksRef = useRef({
    onMarkdownChange,
    onBlur,
    onActiveStatesChange,
    onSelectionAnchorChange,
    onCaretAnchorChange,
    onMenuRequest,
    onMenuTextChange,
    onMenuKeyDown,
    resourceUrl,
  });
  useEffect(() => {
    callbacksRef.current = {
      onMarkdownChange,
      onBlur,
      onActiveStatesChange,
      onSelectionAnchorChange,
      onCaretAnchorChange,
      onMenuRequest,
      onMenuTextChange,
      onMenuKeyDown,
      resourceUrl,
    };
  }, [
    onActiveStatesChange,
    onBlur,
    onCaretAnchorChange,
    onMarkdownChange,
    onMenuKeyDown,
    onMenuRequest,
    onMenuTextChange,
    onSelectionAnchorChange,
    resourceUrl,
  ]);
  const initialMarkdownRef = useRef(defaultMarkdown);
  const reportedRef = useRef<{ doc: ProseNode | null; markdown: string } | null>(null);
  const activeFrameRef = useRef<number | null>(null);

  /* ultra://resource media render as real players/images inside the editing
     surface — same resolution the Resources browser uses, nothing stored. */
  const mediaView = useMemo(
    () =>
      $view(imageSchema.node, (): NodeViewConstructor => {
        return (node) => {
          const src = String(node.attrs.src ?? "");
          const alt = String(node.attrs.alt ?? "");
          const ref = parseUltraResourceRef(src);
          const url = ref ? callbacksRef.current.resourceUrl(ref.fileId) : src;
          const name = ref?.name || alt;
          const dom = document.createElement("span");
          dom.className = "notes-md-media";
          // Words instead of the browser's torn picture. The reference in the note is not touched.
          const sayMissing = (what: string) => () => {
            const words = document.createElement("span");
            words.className = "notes-media-missing";
            words.textContent = name ? `${what}: ${name}` : what;
            dom.replaceChildren(words);
          };
          if (VIDEO_EXTENSION_PATTERN.test(name)) {
            const video = document.createElement("video");
            video.className = "notes-media-video";
            video.src = url;
            video.controls = true;
            video.preload = "metadata";
            video.setAttribute("aria-label", alt || name);
            video.addEventListener("error", sayMissing("This video can’t play here"));
            dom.appendChild(video);
          } else {
            const img = document.createElement("img");
            img.className = "notes-media-img";
            img.src = url;
            img.alt = alt || name;
            img.loading = "lazy";
            img.addEventListener("error", sayMissing("This picture is not available"));
            dom.appendChild(img);
          }
          return {
            dom,
            selectNode: () => dom.classList.add("is-selected"),
            deselectNode: () => dom.classList.remove("is-selected"),
            ignoreMutation: () => true,
          };
        };
      }),
    []
  );

  const reportMarkdown = useCallback((markdown: string, doc: ProseNode | null = null) => {
    const prevMarkdown = reportedRef.current?.markdown;
    reportedRef.current = { doc, markdown };
    // The trailing plugin appends an empty paragraph after terminal
    // tables/lists/code so the caret can escape. Its one-newline
    // hydration delta is editor structure, not a durable note edit.
    if (markdown !== prevMarkdown && markdown !== `${prevMarkdown}\n`) {
      callbacksRef.current.onMarkdownChange(markdown);
    }
  }, []);

  const { get, loading } = useEditor(
    (root) => {
      const activeStatesPlugin = $prose(
        (ctx) => new Plugin({
          view: (view) => {
            reportedRef.current = {
              doc: view.state.doc,
              markdown: ctx.get(serializerCtx)(view.state.doc),
            };
            const publish = (state: EditorState) => {
              callbacksRef.current.onActiveStatesChange(readActiveStates(ctx, state));
            };
            publish(view.state);
            return {
              update: (nextView, previousState) => {
                const state = nextView.state;
                if (
                  state.doc !== previousState.doc ||
                  !state.selection.eq(previousState.selection) ||
                  state.storedMarks !== previousState.storedMarks
                ) {
                  // Marks can change without moving the selection. Publish from
                  // the committed view before a following command opens its UI.
                  publish(state);
                }
              },
            };
          },
        })
      );

      const menuTextPlugin = $prose(
        () => new Plugin<number | null>({
          key: menuTextKey,
          state: {
            init: () => null,
            apply: (tr, last, _before, state) => {
              const opened = tr.getMeta(menuTextKey) as number | undefined;
              if (opened === undefined && (last === null || (tr.selectionSet && !tr.docChanged))) return null;
              const start = opened ?? tr.mapping.map(last!, -1);
              return menuTextFrom(start, state) === null ? null : start;
            },
          },
          view: () => ({
            update: (view, previousState) => {
              const text = menuText(view.state);
              if (text !== menuText(previousState)) callbacksRef.current.onMenuTextChange(text);
            },
          }),
        })
      );

      return Editor.make()
        .config((ctx) => {
          ctx.set(rootCtx, root);
          ctx.set(defaultValueCtx, initialMarkdownRef.current);
          ctx.update(editorViewOptionsCtx, (options) => {
            const previousHandleKeyDown = options.handleKeyDown;
            return {
              ...options,
              // Pasted chat answers and Word fragments get rewritten toward
              // plainness (KaTeX → math atoms, code chrome shed, checkbox
              // inputs → task items) before ProseMirror parses them.
              transformPastedHTML: sanitizePastedHtml,
              attributes: {
                // House reading voice on the editable surface itself — the
                // styled note IS the editor. pk-markdown carries the list and
                // measure rules (chat's tables ride React components instead,
                // so the notes table chrome lives in the notes CSS block).
                // Prose defaults stay writer-shaped: autocorrect on, sentence
                // caps (unlike the mono dump surface).
                class: "pk-message-content pk-markdown notes-md-prose",
                spellcheck: "true",
                autocapitalize: "sentences",
                autocorrect: "on",
                "aria-label": "Note body",
              },
              handleDOMEvents: {
                ...options.handleDOMEvents,
                blur: (view, event) => {
                  // A queued selection update must not reopen tools after
                  // focus has moved to the toolbar or another field.
                  if (activeFrameRef.current !== null) {
                    window.clearTimeout(activeFrameRef.current);
                    activeFrameRef.current = null;
                  }
                  callbacksRef.current.onCaretAnchorChange(null, null);
                  callbacksRef.current.onBlur(event);
                  return options.handleDOMEvents?.blur?.(view, event) ?? false;
                },
              },
              handleKeyDown: (view, event) => {
                if (callbacksRef.current.onMenuKeyDown(event)) {
                  event.preventDefault();
                  return true;
                }
                if (
                  (event.key === "/" || event.key === "@") &&
                  !event.metaKey &&
                  !event.ctrlKey &&
                  !event.altKey &&
                  view.state.selection.empty &&
                  view.state.selection.$from.parentOffset === 0
                ) {
                  const { from } = view.state.selection;
                  const { left, top, bottom } = view.coordsAtPos(from);
                  event.preventDefault();
                  view.dispatch(view.state.tr.insertText(event.key).setMeta(menuTextKey, from));
                  callbacksRef.current.onMenuRequest({
                    kind: event.key === "/" ? "blocks" : "resources",
                    anchor: { left, top, bottom },
                  });
                  return true;
                }
                return previousHandleKeyDown?.(view, event) ?? false;
              },
            };
          });
          /* House dialect (shared with the fidelity gate): serialization
             must not restyle untouched notes — see notesDialect.ts. */
          ctx.update(remarkStringifyOptionsCtx, withNotesDialect);
          ctx
            .get(listenerCtx)
            .markdownUpdated((_listenerCtx, markdown) => reportMarkdown(markdown))
            .selectionUpdated((listenerInnerCtx) => {
              if (activeFrameRef.current !== null) {
                return;
              }
              // A short timeout, not requestAnimationFrame: rAF freezes in
              // hidden tabs, which would stall contextual geometry until the next
              // visible frame. A timer coalesces bursts just as well.
              activeFrameRef.current = window.setTimeout(() => {
                activeFrameRef.current = null;
                const view = listenerInnerCtx.get(editorViewCtx);
                if (!view.hasFocus()) {
                  return;
                }
                const selection = view.state.selection;
                const caretCoords = view.coordsAtPos(selection.from);
                const caretAnchor: NotesEditorAnchor = {
                  left: caretCoords.left,
                  top: caretCoords.top,
                  bottom: caretCoords.bottom,
                };
                let anchor: NotesEditorAnchor | null = null;
                if (selection instanceof TextSelection && !selection.empty) {
                  const start = view.coordsAtPos(selection.from);
                  // The near side of the end: at a line's end the far side is already the next line.
                  const end = view.coordsAtPos(selection.to, -1);
                  anchor = {
                    left: (Math.min(start.left, end.left) + Math.max(start.right, end.right)) / 2,
                    top: Math.min(start.top, end.top),
                    bottom: Math.max(start.bottom, end.bottom),
                  };
                }
                callbacksRef.current.onSelectionAnchorChange(anchor);
                callbacksRef.current.onCaretAnchorChange(caretAnchor, tableAnchorAt(view));
              }, 32);
            });
        })
        .use(commonmark)
        .use(gfm)
        .use(noteTaskItem)
        .use(listener)
        .use(history)
        .use(clipboard)
        // Drop/gap cursors + a guaranteed trailing paragraph: there is always
        // a place to arrow-down to after a code block, table, or formula.
        .use(cursor)
        .use(trailing)
        .use(ultraHighlight)
        .use(notesMath)
        .use(notesKeymap)
        .use(taskTogglePlugin)
        .use(activeStatesPlugin)
        .use(menuTextPlugin)
        .use(mediaView);
    },
    []
  );

  useEffect(() => {
    // A non-null handle must be usable immediately, including during a
    // source-to-formatted focus handoff after asynchronous initialization.
    if (loading || !get()) return;
    const api: NotesEditorHandle = {
      exec: (action) => {
        const editor = get();
        if (!editor) {
          return;
        }
        switch (action) {
          case "bold":
            editor.action(callCommand(toggleStrongCommand.key));
            break;
          case "italic":
            editor.action(callCommand(toggleEmphasisCommand.key));
            break;
          case "strike":
            editor.action(callCommand(toggleStrikethroughCommand.key));
            break;
          case "code":
            editor.action(callCommand(toggleInlineCodeCommand.key));
            break;
          case "highlight":
            editor.action(callCommand(toggleHighlightCommand.key));
            break;
          case "quote":
            editor.action(callCommand(wrapInBlockquoteCommand.key));
            break;
          case "bullet":
            editor.action(callCommand(wrapInBulletListCommand.key));
            break;
          case "ordered":
            editor.action(callCommand(wrapInOrderedListCommand.key));
            break;
          case "h2":
            editor.action(callCommand(wrapInHeadingCommand.key, 2));
            break;
          case "h3":
            editor.action(callCommand(wrapInHeadingCommand.key, 3));
            break;
          case "body":
            editor.action(callCommand(turnIntoTextCommand.key));
            break;
          case "task":
            // Markdown has no empty checkbox: "- [ ] " with nothing after it is a bullet and two brackets.
            editor.action((ctx) => {
              const item = listItemSchema.type(ctx).createAndFill({ checked: false });
              insertBlocks(ctx.get(editorViewCtx), Fragment.from(bulletListSchema.type(ctx).create(null, item)));
            });
            break;
          case "divider":
            editor.action((ctx) => {
              const line = [hrSchema.type(ctx).create(), paragraphSchema.type(ctx).create()];
              insertBlocks(ctx.get(editorViewCtx), Fragment.from(line));
            });
            break;
          case "table":
            editor.action(callCommand(insertTableCommand.key, { row: 3, col: 3 }));
            break;
          case "rowBelow":
            editor.action(callCommand(addRowAfterCommand.key));
            break;
          case "colRight":
            editor.action(callCommand(addColAfterCommand.key));
            break;
          case "rowDelete":
            editor.action((ctx) => {
              const view = ctx.get(editorViewCtx);
              deleteRow(view.state, view.dispatch);
            });
            break;
          case "colDelete":
            editor.action((ctx) => {
              const view = ctx.get(editorViewCtx);
              deleteColumn(view.state, view.dispatch);
            });
            break;
          case "tableDelete":
            editor.action((ctx) => {
              const view = ctx.get(editorViewCtx);
              deleteTable(view.state, view.dispatch);
            });
            break;
        }
      },
      applyLink: (href) => {
        const editor = get();
        if (!editor) {
          return;
        }
        const hasLink = editor.action((ctx) =>
          markIsActive(ctx.get(editorViewCtx).state, linkSchema.type(ctx))
        );
        editor.action(
          callCommand(hasLink ? updateLinkCommand.key : toggleLinkCommand.key, { href })
        );
        api.focus();
      },
      removeLink: () => {
        const editor = get();
        if (!editor) {
          return;
        }
        editor.action((ctx) => {
          const view = ctx.get(editorViewCtx);
          const { state } = view;
          const { empty, $from, ranges } = state.selection;
          const linkType = linkSchema.type(ctx);
          const tr = state.tr;
          if (empty) {
            // A mark toggle at a caret only changes future typing. Remove
            // the contiguous document link, including other formatting splits.
            const link = linkType.isInSet($from.marks());
            if (link) {
              const parent = $from.parent;
              let child = parent.childBefore($from.parentOffset);
              if (!child.node || !link.isInSet(child.node.marks)) {
                child = parent.childAfter($from.parentOffset);
              }
              if (child.node && link.isInSet(child.node.marks)) {
                let start = $from.start() + child.offset;
                let end = start + child.node.nodeSize;
                for (let i = child.index - 1; i >= 0; i -= 1) {
                  const sibling = parent.child(i);
                  if (!link.isInSet(sibling.marks)) break;
                  start -= sibling.nodeSize;
                }
                for (let i = child.index + 1; i < parent.childCount; i += 1) {
                  const sibling = parent.child(i);
                  if (!link.isInSet(sibling.marks)) break;
                  end += sibling.nodeSize;
                }
                tr.removeMark(start, end, link);
              }
            }
            tr.setStoredMarks(linkType.removeFromSet(state.storedMarks ?? $from.marks()));
          } else {
            // Table selections have a separate range for each selected cell.
            for (const range of ranges) {
              tr.removeMark(range.$from.pos, range.$to.pos, linkType);
            }
          }
          view.dispatch(tr);
        });
        api.focus();
      },
      insertMarkdown: (markdown) => {
        get()?.action((ctx) => insertBlocks(ctx.get(editorViewCtx), ctx.get(parserCtx)(markdown).content));
      },
      replaceMenuText: (text) => {
        get()?.action((ctx) => {
          const view = ctx.get(editorViewCtx);
          const from = menuTextKey.getState(view.state) ?? null;
          if (from === null) return;
          const to = view.state.selection.head;
          view.dispatch(text ? view.state.tr.insertText(text, from, to) : view.state.tr.delete(from, to));
        });
      },
      enter: () => {
        get()?.action((ctx) => {
          const view = ctx.get(editorViewCtx);
          const event = new KeyboardEvent("keydown", { key: "Enter" });
          view.someProp("handleKeyDown", (handle) => handle(view, event));
        });
      },
      settle: () => {
        get()?.action((ctx) => {
          const { doc } = ctx.get(editorViewCtx).state;
          if (doc !== reportedRef.current?.doc) reportMarkdown(ctx.get(serializerCtx)(doc), doc);
        });
      },
      caret: () => {
        const view = get()?.ctx.get(editorViewCtx);
        return view?.hasFocus() ? view.state.selection.head : null;
      },
      focus: (caret) => {
        get()?.action((ctx) => {
          const view = ctx.get(editorViewCtx);
          view.focus();
          if (caret === undefined) return;
          const { doc, tr } = view.state;
          const $caret = doc.resolve(Math.min(caret, doc.content.size));
          view.dispatch(tr.setSelection(Selection.near($caret)).scrollIntoView());
        });
      },
    };
    bindApi(api);
    if (import.meta.env.DEV) {
      // Test hook for the stress harness: real-typing simulation must go
      // through handleTextInput (the path input rules live on), which
      // synthetic DOM events cannot reach. Dev builds only.
      (window as unknown as { __notesEditorView?: unknown }).__notesEditorView = () =>
        get()?.ctx.get(editorViewCtx);
    }
    return () => {
      bindApi(null);
      if (import.meta.env.DEV) {
        delete (window as unknown as { __notesEditorView?: unknown }).__notesEditorView;
      }
    };
  }, [bindApi, get, loading, reportMarkdown]);

  useEffect(() => {
    return () => {
      if (activeFrameRef.current !== null) {
        window.clearTimeout(activeFrameRef.current);
      }
    };
  }, []);

  return <Milkdown />;
}

export function MarkdownNoteEditor(props: MarkdownNoteEditorProps) {
  return (
    <MilkdownProvider>
      <MarkdownNoteEditorCore {...props} />
    </MilkdownProvider>
  );
}
