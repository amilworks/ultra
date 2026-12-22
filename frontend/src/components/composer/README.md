# Soft well

The composer is one calm place to write. A softly inset neutral surface contains
the draft, its supporting material, and one row of controls. The fill and caret
identify the writing surface. Focus adds only a faint neutral edge; it does not
lift the surface, change its fill, or expand the editor.

## Anatomy

1. A repair message or running status, when there is something useful to say.
2. One mounted editor with two lines of breathing room and a 240px scroll limit.
3. Files and notes, shown as unboxed rows beneath the draft.
4. Attach and the selected workflow on the left; Intelligence and Send on the right.

Inline `@` references stay in the sentence because their position is meaningful.
They remain atomic to the caret, deletion, and undo. Their resting background is
transparent, with a neutral hover/selection tint and a named remove action.
Native uploads, analysis context, and notes use `ComposerAttachment` and
`ComposerAttachmentGroup`. Do not duplicate these as additional chips or counts.
Keep meaningful distinctions such as “Ready to upload” and “Active analysis context”.

## Shared tokens

The **Soft well** section in `src/styles.css` owns this system. Its token scope
explicitly includes portaled menus and the Notes picker, which cannot inherit
variables from the composer DOM. All colors derive from Ultra's theme tokens.
The product font is Ultra Sans; code shortcuts alone use Ultra Mono.

| Role | Token / rule |
| --- | --- |
| Writing ground | `--composer-surface`: 5% ink mixed into the canvas |
| Menu ground | `--composer-raised`: opaque house raised surface |
| Text / secondary text | `--composer-ink`, `--composer-muted`; Night secondary ink is slightly strengthened for contrast |
| Focus / hover | `--composer-focus`, `--composer-hover`; always neutral |
| Editor focus edge | `--composer-well-focus`: house hairline; compact controls keep stronger focus indicators, and forced-colors mode uses the system highlight |
| Well / menu / item radius | `--composer-radius` 18px, `--composer-menu-radius` 12px, `--composer-item-radius` 6px at the default root scale |
| Writing | Reading register: 16px, regular, 1.55 line height |
| Controls / details | `--composer-font-control` 13px; `--composer-font-detail` 12px |
| Controls / menu rows | `--composer-control` 36px; `--composer-row` 40px; both 44px on phones |
| Attachment removal | `--composer-remove` 24px desktop, 44px phone |
| Motion | `--composer-duration` 160ms for color; no lift, sheen, or looping decoration; honor reduced motion |

## Components and states

- Use `ComposerMenuContent` for toolbar dropdowns. It supplies the shared surface,
  8px offset, and 12px collision padding. Slash, resource, and mention pickers use
  the same tokens; their result list scrolls independently of headers and actions.
- Resource rows show an icon, filename, and subordinate type/size/date. Avoid a
  tile inside each row. Long filenames truncate visually and keep their full text
  in the accessibility tree; attachments also expose the full name in a tooltip.
- Attach has a visible label on desktop and a named icon on phones. Intelligence
  and workflow are ordinary text controls with a small chevron. A long workflow
  label gives space to the fixed Send control.
- Send is the filled ink action. A disabled Send is muted. During a run, keep
  status legible and Stop available; Steer and Queue retain their existing key
  semantics. Do not add a second activity animation to the writing surface.
- Repair messages wrap and keep their action. They do not replace the draft.
  Real failures may use the house error token; decorative status colors do not.
- Read mode collapses the editor and supporting material while the user reads
  back. Focus, a run, a repair notice, or an open composer menu keeps it available.
  Collapse never unmounts the editor or loses the draft.
- The versioned `OneTimeNotice` is a separate, existing release announcement.
  Its blue signal is not a composer theme, focus state, or Pro selection color;
  its audience and dismissal contract remain unchanged.

## Interaction and accessibility

Preserve draft persistence, IME, token serialization, undo, file/folder inputs,
and Enter / Shift+Enter / queue / steer semantics. The browser's native file
picker must still open in the user's gesture. When a dropdown opens another
picker, release its focus scope before handing focus to the destination; do not
restore focus to the editor in between. Escape closes a picker without sending.
Opening or changing a workflow from the toolbar preserves the draft verbatim;
only a typed slash command uses draft text as its search query. Flush draft text
and reference recovery when the page hides, including reloads and app switching.

Keep visible neutral focus on every action, 44px phone toolbar/menu/attachment
targets, and 16px mobile inputs. Inline token removal remains 24px to preserve
line geometry; keyboard users can select/delete the atomic reference directly.
Notes keeps its consent description and selection limits.

Check light and dark at desktop and phone widths, including a long filename,
multiple attachments, a selected workflow, a repair notice, and a running draft.
Run the composer/editor, picker, and existing layout contracts plus frontend
typecheck, lint, build, and bundle checks when changing this family.
