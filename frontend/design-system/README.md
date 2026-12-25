# Ultra Meridian

This folder is the source of Ultra's design system: its values, its rules, and the count of what still
goes around them. The parts themselves are in [`src/components/ui/`](../src/components/ui) and
[`src/components/layout/ScreenHeader.tsx`](../src/components/layout/ScreenHeader.tsx). What each screen
is made of is in [`screens.md`](screens.md).

| File | What it is |
|---|---|
| `tokens.mjs` | **The source of truth** for every value: colour, type, space, heights, the frame, corners, layers, motion. |
| `build-tokens.mjs` | Writes `src/tokens.css` from `tokens.mjs`. Nobody edits that file by hand. |
| `ladder.mjs` | The contrast solver. `node design-system/ladder.mjs` prints every ink against every ground, in both themes. |
| `budget.json` | How many places still skip a token, per rule. A count may only go down. |

## Changing something

- **A value:** edit `tokens.mjs`, run `pnpm design:tokens`, then `pnpm design:check`. Solve an ink with
  `solveInk(ground, ratio)`; don't pick it by eye.
- **How a control looks:** edit its file in `components/ui`. Never restyle a shared part from a screen.
  `src/styles.css` is unlayered, so a rule there beats the part's own classes everywhere, and the two
  drift apart.
- **A screen:** start from its recipe in `screens.md`. Use Tailwind's names for the tokens
  (`text-title`, `rounded-card`, `bg-(--fill-1)`, `h-(--control)`), and `var(--…)` in CSS.
- **After removing old rules:** `node scripts/design-contract.mjs --write` lowers the budget to today's
  counts. `node scripts/design-contract.mjs --list radius` shows each place that breaks one rule.

---

Ultra Meridian is how Ultra looks and behaves. Ultra is an instrument: people bring images, volumes and tables to it and ask questions. Their material is the only vivid thing on screen. The interface around it is ink on plain ground.

## Six rules

Each rule comes with a test you can run by eye.

1. **Colour belongs to the data.** The interface is ink. `accent-live` means something is running, and `danger` means something needs you. *Test: hide the data. What is left should be grey.*
2. **Quiet means healthy.** Nothing announces that it is fine, or new, or on its way. *Test: every badge, dot and notice names something a person can act on.*
3. **One frame.** The title, the actions and the first line of content sit in the same place on every screen. *Test: switch screens. Only the content moves.*
4. **Nest by four.** 44 holds 36, and 36 holds 28, with `space-4` around each. An inner corner is the outer corner less the gap. *Test: subtract.*
5. **Say it once.** A fact has one home on a screen, and an action has one button. *Test: read the screen aloud. You never repeat yourself.*
6. **One look per state.** Hover, pressed, on, focused and off look the same on everything. *Test: cover the label. You can still tell on from off.*

## Colour

Day is paper and Night is charcoal. Both use the same names, so a component never asks which theme it is in.

**Grounds.** Put a screen on `bg-main`. Put what sits or floats on `bg-raised`, and what you type into on `bg-sunk`. The sidebar has a ground of its own, `sidebar`. A card may hold a field. It never holds another card.

**Ink.** Use `text-main` for what matters, `text-secondary` for second lines and icons, and `text-muted` for hints and metadata. All three hold 4.5:1 on every ground in both themes. `mark` and `mark-faint` are for marks that repeat what the words already say, such as an underline. They are never for words.

**Fills.** `fill-1`, `fill-2` and `fill-3` are the theme’s own ink at 6, 12 and 18%, laid over whatever is underneath. When a row fills, its quiet words step up: `text-muted` becomes `text-secondary` on `fill-1` and `fill-2`, and everything is `text-main` on `fill-3`.

**Meaning.** Four colours speak, and none of them speaks alone. Each sits beside a word or an icon.

| Token | It says | It never says |
| --- | --- | --- |
| `accent-live` | This is running | New, featured, or on brand |
| `danger` | This needs you, or can’t be undone | A number went down |
| `status-warn` | Look when you can | Nothing in particular |
| `status-success` | What you were waiting for is done | Everything is fine |

**Data.**

- Series take `chart-1` to `chart-7` in that order. A series keeps its colour when others are filtered away. `chart-8` is graphite, for “Other” or a baseline.
- Amounts run from `chart-seq-1` to `chart-seq-7`. Zero is `fill-1`, not the first step. Numbers are `text-main` on steps 1 to 3 and `on-ink` on steps 5 to 7. Step 4 carries no number.
- Differences run from `chart-div-1` through `chart-div-mid` to `chart-div-7`.
- Names and numbers stay in ink, next to a line or dot in the series colour. Gridlines are `line`, the axis is `line-strong`, and labels are `caption` in `text-muted`.

**Over an image.** Controls sit on `glass` in `on-glass`, in both themes, because the image under them can be any colour. Fade the controls if you must. Never fade the file’s name or its size.

**Code in a sentence** is `inline-code-ink` on `inline-code-bg`. That violet belongs to code and appears nowhere else.

## Type

Ultra Sans sets the interface and everything you read. Ultra Mono sets code, paths and identifiers. Inter draws the wordmark, and any letter Ultra Sans doesn’t have.

Choose a style by its job, never by its size. If nothing fits, the element probably has the wrong job.

| Job | Style |
| --- | --- |
| The question on Home, and nothing else | `display` |
| The name of a screen, one per screen | `title` |
| A card, a dialog, a section, an empty screen | `heading` |
| An answer or a note | `reading` |
| Something you can press | `action` |
| A second line, a file name, a status | `small` |
| Metadata, group labels, table heads, axis labels | `caption` |
| A headline number | `figure` |
| Code, a path, an identifier | `code` |
| A readout over an image | `micro` |
| Everything else | `body` |

- Weight has five values: 300 once, on Home; 400 to read; 430 for the interface; 500 to press and for figures; 600 to name things.
- Write in sentence case. Don’t set labels in capitals and don’t space them out.
- Numbers that line up in a column, or that change while you watch, use tabular figures. All others are proportional.
- Cut a file name in the middle, `review…0007.jpg`, because files differ at the end. Cut everything else at the end.
- Keep a line of reading under `frame-reading`.

## Frame and space

Every screen except Chat and Home opens on these lines.

| Line | Desktop | Phone |
| --- | --- | --- |
| Sidebar | `frame-sidebar`, 260 | A drawer with the same rows |
| Header | `frame-header`, 72. The title starts on the gutter | `frame-phone-header`, 56. The title is centred, with one action |
| Sides | `frame-gutter`, 32 | `frame-phone-gutter`, 16 |
| Under the header | A toolbar, 36, or tabs, 40 | A toolbar, 44, or tabs, 44 |
| Down to the content | `space-20` | `space-12` |

Chat and Home use one centred column, `frame-chat`. A list beside its content is `frame-list` wide.

- Space comes from nine steps and nothing between them: 2, 4, 8, 12, 16, 20, 24, 32, 48.
- Controls come in three heights. Use `control-md` on a desktop, `control-lg` on a phone, and `control-sm` inside a track or a line of text.
- Below 720 the phone form applies. From 1080 a screen may add a second pane. For anything finer, use a container query on the component.
- The phone form is a few values set in one place: controls go from 36 to 44, what sits inside them from 28 to 36, corners from 10 to 12 and from 6 to 8, and text in a field from 14 to 16.

## Shape and elevation

Corners are named for where they go: `radius-mark`, `radius-inset`, `radius-row`, `radius-control`, `radius-card`, `radius-panel`, `radius-dialog`, and `radius-pill` for things that are round.

A surface does one of three things.

| It | Ground | Edge | Shadow | Examples |
| --- | --- | --- | --- | --- |
| Sits | `bg-raised` | `raised-edge` | None | Card, tile, stat strip |
| Sinks | `bg-sunk` | None | None | Field, composer, your message |
| Floats | `bg-raised` | `raised-edge` | `shadow` | Menu, dialog, tooltip, toast |

Behind a dialog, a sheet or the phone’s drawer, `scrim` covers the screen. A menu, a tooltip and a toast leave the screen as it is.

Nothing lifts, grows or glows under the pointer. There are no gradients, no textures, and no coloured stripes down the side of a box.

## States

A state is an amount of ink. The numbers are the steps `fill-1`, `fill-2` and `fill-3`.

| Control | Rest | Hover | Pressed | On or open |
| --- | --- | --- | --- | --- |
| Ghost button, icon button | None | 1 | 2 | 2 |
| Tonal button | 1 | 2 | 3 | 3 |
| Sidebar row, list row | None | 1 | 2 | 2 |
| Menu row | None | 2 | 2 | A check at its end |
| Filter chip | An outline | 1 | 2 | 2 and a check |
| Segment | None | Full ink | Full ink | `segment-on`, lighter than its track |
| Tab | None | Full ink | Full ink | An underline |

- **On is never only a shade.** It also has a check, an underline, a lighter ground or an icon, and it is announced with `aria-pressed`, `aria-checked`, `aria-selected` or `aria-current`.
- **Off** is the whole control at `disabled`. Say why nearby if it isn’t obvious.
- **Hover hides nothing.** What the pointer reveals, the keyboard reveals too, and on a touch screen it is simply there.

**Focus** is one outline: 2px, `ring`, 2px away from the control. Inside a list that would clip it, it sits 2px inside.

- It follows the keyboard. A click never lights a control, and typing never lights a field. Browsers
  match `:focus-visible` on every focus of a text field, a click included, so
  [`src/lib/focusSource.ts`](../src/lib/focusSource.ts) writes `data-focus-source` on `<html>` and
  fields ring only when it says `keyboard`.
- A field with something in it, such as a search with its icon and its clear button, is one control.
  Mark the shell `data-field-shell` and it rings as a whole.
- A menu needs no ring. Its highlighted row is the focused one.
- The composer and a note carry no ring either. The caret says where you are.
- Draw it with `outline`, never with `box-shadow`, so nothing can erase it by accident. In Tailwind v4
  `focus-visible:outline-2` only sets the width, so pair it with `focus-visible:outline-solid`.

## Motion

One curve, `cubic-bezier(0.16, 1, 0.3, 1)`, and a time for each kind of change.

| Change | Time |
| --- | --- |
| A press answers | 40 ms |
| Hover arrives | 60 ms |
| Anything leaves | 120 ms |
| Colour changes, hover leaves, a tooltip arrives | 160 ms |
| A menu or a dialog settles | 200 ms |
| Size or position changes | 220 ms |
| A sheet slides in | 240 ms |
| The sidebar opens or closes | 280 ms |

- Floats settle 4px into place from the side they open on. Dialogs settle 6. Everything leaves by fading.
- Animate opacity, position and flat colour. Never animate a shadow or a blur, and never transition
  `all`. A `backdrop-filter` under a nearly opaque fill cannot be seen and still costs a repaint.
- Two marks keep moving, and both mean Ultra is working: the brass point, which breathes every 2.8 seconds, and the constellation beside an answer in progress. Nothing else does. There are no spinners, and words and loading shapes stand still.
- Two things move for pleasure. The folder and the notebook in the sidebar stir when you point at them, and Home’s drawing resolves once.
- When someone asks for less motion, things appear in place.

## Icons

Icons are Lucide, at `icon-size` and `icon-stroke`, in `text-secondary` beside a label and `text-main` under the pointer. Resources and Notes use Ultra’s own drawings of Lucide’s folder and notebook, because those two move. One icon is filled, the square that stops Ultra. There are no emoji.

An icon stands beside its word. It stands alone only when there is no room and the meaning is common, and then it has a label for screen readers and a tooltip.

Every meaning has one icon, and every icon one meaning.

| Meaning | Lucide |
| --- | --- |
| Add, new | `plus` |
| Search | `search` |
| Filter | `sliders-horizontal` |
| Refresh | `refresh-cw` |
| Fit to view | `maximize`, the corners |
| Full screen | `maximize-2`, the arrows |
| Opens a list | `chevron-down` |
| Folds and unfolds | `chevron-right` |
| Chosen | `check` |
| Close | `x` |
| Send | `arrow-up` |
| Problem | `circle-alert` |
| Steer, queue, stop | `zap`, `arrow-up`, `square` with its word |
| Training, Admin, Lens | `database`, `shield`, `layers` |

## Words

The product calls itself Ultra and calls the reader you. It is plain, exact and short, the way a good lab notebook is.

- **Start a button with a verb.** “Add frames”, “Try again”, “Keep note”. One or two words, no full stop.
- **Say what happened, then what to do.** “Ultra couldn’t finish this answer. The model stopped responding before it wrote anything.” Then a button: “Try again”.
- **Say what will happen before it can’t be undone.** “It leaves your account and this device. You can’t undo this.”
- **Don’t explain the interface.** If a control needs a sentence, change the control.
- **Fold away the technical part.** It waits under Details, in `code`.
- **Never apologise, cheer or shout.** No “Oops”, no “Successfully”, no exclamation marks.

| Instead of | Write |
| --- | --- |
| 7 of 7 resources | 7 items |
| This response couldn’t be completed. | Ultra couldn’t finish this answer |
| Retry | Try again |
| Admin Console | Admin |

Numbers keep their units: `90.2 KB`, `512 × 512 px`. Use pixels for a picture, voxels for a volume, and micrometres when the file is calibrated. A middle dot separates metadata, as in “Image · 90.2 KB · Nov 13”. Dates read “Nov 28”, with the year only when it isn’t this one.

## Stacking

Five layers, and nothing between them: `layer-sticky` 10, `layer-nav` 20, `layer-dialog` 30,
`layer-menu` 40, `layer-toast` 50. A menu is above a dialog because a dialog can hold one.

## Decisions

- **2026-10-25.** After a review of Ultra Matte, Meridian took its charcoal Night, its state fills, its
  settling floats and its outline focus, and kept its own Day. Matte's Day palette, its film grain and
  its artboard generator were turned down.
- **2026-12-22.** Ultra Meridian: one frame for every screen, one look per control, and every value from
  `tokens.mjs`. Interface text went from 15 to 14 px, Lens follows the theme, and New chat lost its
  sidebar fill, because a fill there means "you are here". The answers' headings are 26, 20 and 16 px.
  The words "Thinking" stand still.

## What holds it

| Check | Holds |
|---|---|
| `pnpm design:check` | `src/tokens.css` matches `tokens.mjs`, and no count in `budget.json` went up. |
| `src/features/design-system-sync.test.ts` | One shadow, no lifts, settling floats, outline focus, calm pointer focus, and parts free of zoom, shadow and ring classes. |
| `src/features/design-system-contrast.test.ts` | Every contrast floor above, computed from `tokens.mjs`. |
| `src/features/light-theme-ink.test.ts`, `meridian-identity.test.ts` | The ladder, the brass reservation and the retired colours. |
| `src/components/ui/*.test.tsx` | How the parts behave: names, roles, states. |
| `scripts/check-typography-contract.mjs` | The faces, the reading sizes and the wordmark. |
