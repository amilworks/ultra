# Soft well

The composer is one calm place to write. A softly inset neutral surface contains
the draft, its supporting material, and one row of controls. The fill and caret
identify the writing surface. Focus adds only a faint neutral edge; it does not
lift the surface, change its fill, or expand the editor.

## Anatomy

1. A repair message or running status, when there is something useful to say.
2. Files and notes, as small tonal chips above the draft. The dock grows upward,
   so attaching a file moves neither the text nor the controls.
3. One mounted editor with two lines of breathing room and a 240px scroll limit.
4. Attach and the selected workflow on the left; Intelligence and Send on the right.

Inline `@` references stay in the sentence because their position is meaningful.
They remain atomic to the caret, deletion, and undo. Their resting background is
transparent, with a neutral hover/selection tint and a named remove action. A long
name is cut in the middle, like every file name.
Native uploads, analysis context, and notes use `ComposerAttachment` and
`ComposerAttachmentGroup`. Do not duplicate these as additional chips or counts.
Keep meaningful distinctions such as “Ready to upload” and “Active analysis context”.

Nothing covers the composer and nothing is written under it: no announcement, no
hint. Home puts its one-line notice in the flow, below the composer on a desktop and
under the question on a phone (`components/chat/Welcome.tsx`). The placeholder never
says that something is loading.

## Tokens and shared parts

The composer has no palette, no scale, and no controls of its own. Buttons, menus,
tips, notices, and progress come from `src/components/ui`. The **Soft well** section
in `src/styles.css` holds only the well, the text in it, the inline references, and
the lists that open from the text. Do not style a button or a menu there.

| Role | Rule |
| --- | --- |
| Well | `--bg-sunk`, `--radius-panel`, a transparent edge |
| Editor focus edge | `--line-strong`; compact controls keep the ring, and forced-colors mode uses the system highlight |
| File drop | `--fill-1` inside a dashed `--line-strong` edge, for the well and for the whole chat |
| Writing | `--type-reading`: 16px, regular, on 26px lines |
| Controls | Ghost `Button`s at `--control`: 36px, 44px on phones |
| Control row | `--control-lg` at every width, so it never changes height |
| Chips | `--control-in` high, `--corner-in`, caption text, `MiddleTruncate` |
| Lists | `--bg-raised`, `--radius-card`, `--shadow`; rows at `--control`; the lit row in `--fill-2` |
| Motion | `--motion-color` for color; no lift, sheen, or looping decoration; honor reduced motion |

## Components and states

- Use `ComposerMenuContent` for toolbar dropdowns. It supplies the shared menu, an
  8px offset, and 12px collision padding, and opens without an animation. Slash,
  resource, and mention pickers share `components/chat/ComposerMenuParts.tsx`; their
  result list scrolls independently of headers and actions, and fades at its lower
  edge while there is more below.
- One row is lit at a time, and it is the row Enter takes. A pointer lights a row
  only by moving, never because the list changed or scrolled under it. A check at the
  end of a row marks a choice.
- Resource rows show an icon, filename, and subordinate size/date. Avoid a tile
  inside each row. Long filenames are cut in the middle and keep their full text in
  the accessibility tree.
- While a list loads it shows the shape of its rows, then words after two seconds.
  The last results stay while the next ones load. A failure is a `Problem`.
- Attach has a visible label on desktop and a named icon on phones. Intelligence
  and workflow are ordinary text controls with a small chevron. A long workflow
  label gives space to the fixed Send control.
- Send is the filled ink action. A disabled Send is muted. During a run, keep
  status legible and Stop available. Steer, Queue, and Stop stand in that order, so
  Stop never moves; they retain their existing key semantics. Do not add a second
  activity animation to the writing surface.
- Files are sent with the message. Meanwhile their group shows one `Progress` for all
  of them and offers no cross.
- Repair messages wrap and keep their action. They do not replace the draft. A real
  failure adds the danger icon; its words stay in ink, and decorative status colors
  do not appear.
- Read mode collapses the editor and supporting material while the user reads
  back. Focus, a run, a repair notice, or an open composer menu keeps it available.
  Collapse never unmounts the editor or loses the draft.

## Interaction and accessibility

Preserve draft persistence, IME, token serialization, undo, file/folder inputs,
and Enter / Shift+Enter / queue / steer semantics. The browser's native file
picker must still open in the user's gesture. When a dropdown opens another
picker, release its focus scope before handing focus to the destination; do not
restore focus to the editor in between. A button that goes away with its own press
(Send, Stop, Steer, Queue, a cross, Clear) and a picker that closes give focus back to
the text, except after a tap on a touch screen, where it would raise the keyboard unasked.
Escape closes a picker without sending.
Opening or changing a workflow from the toolbar preserves the draft verbatim;
only a typed slash command uses draft text as its search query. Flush draft text
and reference recovery when the page hides, including reloads and app switching.
The editor loads as its own chunk behind a plain textarea: when it arrives it takes
over the text, the caret, and focus.

Keep visible neutral focus on every action, 44px phone toolbar/menu/attachment
targets, and 16px mobile inputs. Inline token removal remains 24px to preserve
line geometry; keyboard users can select/delete the atomic reference directly.
Notes keeps its consent description and selection limits.

Check light and dark at desktop and phone widths, including a long filename,
multiple attachments, a selected workflow, a repair notice, and a running draft.
Run the composer/editor, picker, and existing layout contracts plus frontend
typecheck, lint, build, and bundle checks when changing this family.
