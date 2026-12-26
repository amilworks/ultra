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
  A rule in `src/styles.css` beats the part's own classes everywhere, except in its `@layer base`, and the
  two drift apart.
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

**Grounds.** Put a screen on `bg-main`. Put what sits or floats on `bg-raised`, and what you type or have typed on `bg-sunk`. The sidebar has a ground of its own, `sidebar`. A card may hold a field. It never holds another card.

**Ink.** Use `text-main` for what matters, `text-secondary` for second lines and icons, and `text-muted` for hints and metadata. All three hold 4.5:1 on every ground in both themes. `mark` and `mark-faint` are for marks that repeat what the words already say, such as an underline. They are never for words. `mark-faint` is also the ground of selected text.

**Fills.** `fill-1`, `fill-2` and `fill-3` are the theme’s own ink at 6, 12 and 18%, laid over whatever is underneath. When a row, a button or a fold fills, its quiet words step up: `text-muted` becomes `text-secondary`. A tonal button is filled from the start. One rule in `src/styles.css` does it for all of them, so no part and no screen does it again.

**Meaning.** Four colours speak, and none of them speaks alone. Each sits beside a word or an icon.

| Token | It says | It never says |
| --- | --- | --- |
| `accent-live` | This is running | New or featured |
| `danger` | This needs you, or can’t be undone | A number went down |
| `status-warn` | Look when you can | Nothing in particular |
| `status-success` | What you were waiting for is done | Everything is fine |

One drawing borrows `accent-live`: the still point in the grid on Home.

**Data.**

- Series take `chart-1` to `chart-7` in that order. A series keeps its colour when others are filtered away. `chart-8` is graphite, for “Other” or a baseline.
- Amounts run from `chart-seq-1` to `chart-seq-7`. Zero is `fill-1`, not the first step. Numbers are `text-main` on steps 1 to 3 and `on-ink` on steps 5 to 7. Step 4 carries no number.
- Names and numbers stay in ink, next to a line or dot in the series colour. Gridlines are `line`, the axis is `line-strong`, and labels are `caption` in `text-muted`.

**Over an image.** Controls sit on `glass` in `on-glass`, in both themes, because the image under them can be any colour. The checkbox on a tile is the exception: it brings its own ground. Fade the controls if you must. Never fade the file’s name or its size.

**Code in a sentence** is `inline-code-ink` on `inline-code-bg`. That violet belongs to code and appears nowhere else.

## Type

Ultra Sans sets the interface and everything you read. Ultra Mono sets code, paths and identifiers. Inter draws the wordmark, and any letter Ultra Sans doesn’t have.

Choose a style by its job, never by its size. If nothing fits, the element probably has the wrong job.

| Job | Style |
| --- | --- |
| The question on Home, and the line on the picture you sign in at | `display` |
| The name of a screen, one per screen. An answer’s second heading | `title` |
| A card, a dialog, a section, an empty screen, and on a phone the name of the screen. An answer’s other headings | `heading` |
| An answer or a note | `reading` |
| Something you can press, and the name of a field or a setting | `action` |
| A second line, a file name, a status | `small` |
| Metadata, group labels, table heads, axis labels | `caption` |
| A headline number, the name of a note, an answer’s first heading | `figure` |
| Code, a path, an identifier | `code` |
| A readout over an image, a key’s name, the start of a file on its tile | `micro` |
| Everything else | `body` |

- Weight has five values: 300 for `display`; 400 to read; 430 for the interface; 500 to press, for figures and for readouts; 600 to name things.
- Write in sentence case. Don’t set labels in capitals and don’t space them out.
- Numbers that line up in a column, or that change while you watch, use tabular figures. All others are proportional.
- Cut a file name in the middle, `review…0007.jpg`, because files differ at the end. `MiddleTruncate` does it, and keeps the whole name in the page for search, for copying and for a screen reader. Cut everything else at the end.
- Keep a line of reading under `frame-reading`.

## Frame and space

Every screen except Chat and Home opens on these lines. Lens has no row under the header from 1080: its controls stand beside the name, and the picture starts at once.

| Line | Desktop | Phone |
| --- | --- | --- |
| Sidebar | `frame-sidebar`, 260. In a window lower than 480 and narrower than 1080, such as a phone held sideways, it starts folded to its icons | A drawer with the same rows |
| Header | `frame-header`, 72. The title starts on the gutter | `frame-phone-header`, 56. The title is centred, with a control at the left and, where the screen has one, its own at the right |
| Sides | `frame-gutter`, 32 | `frame-phone-gutter`, 16 |
| Under the header | A toolbar, as high as a control, 36, or tabs, `frame-tabs`, 40 | A toolbar, 44, or tabs, `frame-phone-tabs`, 44 |
| Down to the content | `space-20` | `space-12` |

Chat and Home use one centred column, `frame-chat`. A list beside its content is `frame-list` wide.

- The space between things comes from nine steps: 2, 4, 8, 12, 16, 20, 24, 32, 48. Inside a part a padding may be what its height, its icon and its words leave over, such as the 10 at each side of a small button.
- Controls come in three heights. A part reads `control` and `control-in`, which are `control-md` and `control-sm` with a mouse, and `control-lg` and `control-md` on a phone or under a finger.
- Below 720 the phone form applies. From 1080 a screen may add a second pane. For anything finer, use a container query on the component.
- The two widths are in px, in `md:`, `lg:` and every media query. A rem there grows with the browser’s own letter, and the sidebar and the phone’s bar would no longer change places at one width.
- The phone form is a few values set in one place: controls go from 36 to 44, what sits inside them from 28 to 36, corners from 10 to 12 and from 6 to 8, tabs from 40 to 44, a checkbox from 16 to 20, and text in a field from 14 to 16. A touch screen gets those at any width. The header, the sides and the space above the content follow the width alone.
- A finger has to be able to hit 44 by 44. A shared control drawn smaller reaches past its edges by `touch-inset`, which is worked out from its own size, so leave room: put controls that stand side by side far enough apart that no two reach over each other.
- On a phone the top bar belongs to the app. A screen puts its one action there with `PhoneBarAction`, and its way back with `PhoneBarLeading`, which takes the place of the button that opens the sidebar. `ScreenHeader` does both from `phoneAction` and `phoneLeading`.

## Shape and elevation

Corners are named for where they go: `radius-mark`, `radius-inset`, `radius-row`, `radius-control`, `radius-card`, `radius-panel`, `radius-dialog`, and `radius-pill` for things that are round.

A surface does one of three things.

| It | Ground | Edge | Shadow | Examples |
| --- | --- | --- | --- | --- |
| Sits | `bg-raised` | `raised-edge` | None | Card, tile, stat strip |
| Sinks | `bg-sunk` | `field-edge` on a field | None | Field, composer, your message |
| Floats | `bg-raised` | `raised-edge` | `shadow` | Menu, dialog, tooltip, toast |

Behind a dialog, a sheet or the phone’s drawer, `scrim` covers the screen. A menu, a tooltip and a toast leave the screen as it is.

`field-edge` is clear. It is there for people who ask for more contrast: then it, `line`, `line-strong` and `raised-edge` all become `control-edge`, which is at least 3:1, so fields, chips, cards and lines have an edge you can see.

Nothing lifts, grows or glows under the pointer. There are no textures, and no coloured stripes down the side of a box. Three things fade, each for a reason: the picture on the sign-in screen darkens so its words can be read, a list over the composer thins out at its foot while there is more below, and so does the text of a file where its tile cuts it off.

## States

A state is an amount of ink. The numbers are the steps `fill-1`, `fill-2` and `fill-3`.

| Control | Rest | Hover | Pressed | On or open |
| --- | --- | --- | --- | --- |
| Ghost button, icon button | None | 1 | 2 | 2 |
| Tonal button | 1 | 2 | 3 | 3 |
| Sidebar row, list row | None | 1 | 2 | 2 |
| Menu row | None | 2 | 2 | A check at its end |
| Filter chip | An outline | 1 | 2 | 2 and a check |
| Segment | None | No change | No change | `segment-on`, lighter than its track |
| Tab | None | Full ink | Full ink | An underline |

- **On is a second sign as well as a shade**: a check, an underline, or the one light piece in a track. The row you are on, in the sidebar or a list, and an icon button that is on, such as Pin, have their fill alone. Every one of them is announced, with `aria-pressed`, `aria-checked`, `aria-selected` or `aria-current`.
- **One choice of a few** in a `ToggleGroup` is a radio group: the arrows choose as they go. When several can be on, each is a button.
- **Under forced colours** the system takes the grounds away. What is chosen, on or current is then drawn in its `Highlight`, from one block in `src/styles.css`.
- **Off** is the whole control at `disabled`. Say why nearby if it isn’t obvious.
- **Hover hides nothing.** What the pointer reveals, the keyboard reveals too, and on a touch screen it is simply there.

**Focus** is one outline: 2px, `ring`, 2px away from the control. Inside a list that would clip it, it sits 2px inside. A few differ: an underlined tab has it 6px inside, clear of its line, a slider’s handle 1px away, and a frame in Training and the days in Usage 4px away. It is `on-glass` over a picture, and `danger` on a button that deletes or a field that is wrong.

- It follows the keyboard. Clicking a control does not light it, and typing never lights a field. Browsers
  match `:focus-visible` on every focus of a text field, a click included, so
  [`src/lib/focusSource.ts`](../src/lib/focusSource.ts) writes `data-focus-source` on `<html>` and
  fields ring only when it says `keyboard`.
- A field with something in it, such as a search with its icon and its clear button, is one control.
  Mark the shell `data-field-shell` and it rings as a whole. The search at the head of a picker runs from
  edge to edge, so it is marked `data-field-shell="inset"` and rings 2px inside.
- A menu needs no ring. Its highlighted row is the focused one.
- The composer and a note carry no ring either. The caret says where you are.
- Draw it with `outline`, never with `box-shadow`, so nothing can erase it by accident. In Tailwind v4
  `focus-visible:outline-2` only sets the width, so pair it with `focus-visible:outline-solid`.
- **When a dialog or a sheet closes, focus goes back to what opened it**, or to the button or the tile of
  the menu it was chosen from. `DialogContent`, `AlertDialogContent` and `SheetContent` do this by
  themselves. A screen that knows a better place, because what opened the dialog is gone, says so in
  `onCloseAutoFocus`: it prevents the event and focuses that.

## Parts to know

The shared parts are in `src/components/ui`, and a part that needs explaining says so at the top of its file. These are the ones people miss.

- **`ConfirmDialog`**, in `src/components/ConfirmDialog.tsx`, asks before something is done that matters. Its title is the question, one line says what happens, and the button repeats the verb. `destructive` is only for what is gone afterwards.
- **`Tabs`** has three looks. `line` is the pages of a screen, `segment` a few views of the same thing, and `rows` a list of pages beside what they show, drawn as sidebar rows.
- **`DropdownMenuSegment`** is a small choice inside a menu, such as the theme. Choosing leaves the menu open, so you see what you chose.
- **A tooltip** (`Tip`) gives a control without words its name. The pointer waits for it, the keyboard gets it at once, and a click never brings it. A press on it is for what lies under it.
- **A toast** says that something happened out of sight. It is at the bottom right on a desktop. On a phone it is at the top, under the bar, so it never covers the composer or a sheet.
- **`Problem`** says a failure once, in one place, with a way forward. The server’s own words are in Details.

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
| A sheet slides in 24px | 240 ms |
| The sidebar opens or closes, and its icons go from one pose to the other | 280 ms |

- Floats settle 4px into place from the side they open on. Dialogs settle 6. They leave by fading. A sheet leaves at once. On a phone a dialog is a sheet: it slides in like one, and leaves by fading.
- Animate opacity, position and flat colour. Never animate a shadow, and never transition `all`. One blur
  is animated: the words of an answer come into focus as they arrive. A `backdrop-filter` under a nearly
  opaque fill cannot be seen and still costs a repaint.
- Two marks keep moving, and both mean Ultra is working: the brass point, which breathes every 2.8 seconds, and the constellation beside an answer in progress. Nothing else does. There are no spinners, and words and loading shapes stand still.
- Two things move for pleasure. The icons in the sidebar stir when you point at them or reach them with the keyboard, and Home’s drawing resolves once.
- When someone asks for less motion, things appear in place.

## Icons

Icons are Lucide, 16px (`size-4`) with Lucide’s own stroke. They are 20 in the phone’s top bar (`icon-size-phone-header`), 20 or 24 where a picture is missing, and 12 in a checkbox and for the pin in a note’s row. In the sidebar, a menu or a list an icon is `text-secondary` beside its label. In a button it takes the ink of the words. An icon button is `text-secondary` and turns `text-main` under the pointer. One of them is filled, the square that stops Ultra. There are no emoji.

The places in the sidebar have icons of Ultra’s own, in `src/components/icons/MeridianIcons.tsx`. They use Lucide’s grid of 24 and its stroke, with corners of 2.5, so the two stand side by side. Each has two poses. At rest it is whole. While you point at it, one part does what the place does, and it goes home when you leave, from wherever it had got to.

| Place | At rest | Pointed at |
| --- | --- | --- |
| New chat, here and in the phone’s top bar | A message with a plus | The plus turns a quarter |
| Resources | A folder | A sheet rises out of it |
| Notes, here and in the composer | A bound notebook with one line | Two more lines are written |
| Training | A loss curve and its last point | It runs on and settles |
| Admin | A shield | Someone steps up |
| Lens | Three slices | They part |
| Go to BisQue | BisQue’s mark | Its wave rises |
| Link BisQue | Two halves of a link | They close on each other |
| BisQue’s images, datasets, tables | Two pictures, a drum, a grid | One comes out, a layer and a column divide |
| Recents, in the folded sidebar | A message | Its line runs to the end |
| Fold and unfold the sidebar | A page with its edge | The edge leans the way it will go |
| Settings | A gear | It turns by one tooth |

- One part moves, or a pair that mirror each other, by less than a quarter of the icon.
- The move says what the place is for. It never says how things are: a tick in Admin’s shield would read as all well.
- It is a transition between the two poses, never an animation that runs by itself, and never in colour. Brass is for Ultra at work.
- A new one is a drawing in that file, with `moves`, `writes` or `arrives` on the part that moves. The CSS is there already.

An icon stands beside its word. It stands alone only when there is no room and the meaning is common, and then it has a label for screen readers and a tooltip.

Give a meaning one icon, and keep an icon to one meaning. It bends where the word beside the icon settles it: `database` is BisQue’s page in Settings, `check` and `x` are also yes and no in Training, and a chevron at the side of a picture goes to the next one.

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
| Delete | `trash-2` |
| Zoom | `zoom-in`, `zoom-out` |
| Send | `arrow-up` |
| Problem | `circle-alert` |
| Play, pause | `play`, `pause` |
| Video | `film` |
| Steer, queue, stop | `zap`, `arrow-up`, `square` with its word |

## Words

The product calls itself Ultra and calls the reader you. It is plain, exact and short, the way a good lab notebook is.

- **Start a button with a verb.** “Add frames”, “Try again”, “Keep note”. One or two words, no full stop.
- **Say what happened, then what to do.** “Ultra couldn’t finish this answer. It stopped before it wrote anything. Try again, or change the question first.” Then a button: “Try again”.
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

Numbers keep their units: `90.2 KB`, `512 × 512 px`. Use pixels for a picture, voxels for a volume, and micrometres when the file is calibrated. A middle dot separates metadata, as in “Image · 90.2 KB · Nov 13”. Write a date as “Nov 28”, and give the year only when it isn’t this one.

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
| `pnpm design:check` | `src/tokens.css` matches `tokens.mjs`, and no count in `budget.json` went up. One of the counts is tokens that nothing reads. |
| `src/features/design-contract.test.ts` | That the counts can go up: it breaks the rules on purpose. |
| `src/features/design-system-sync.test.ts` | One shadow, no lifts, settling floats, nothing moving for someone who asked for less motion, quiet words that step up on a fill, the more-contrast edges, forced colours, outline focus, calm pointer focus, and parts free of zoom, shadow and ring classes. |
| `src/features/design-system-contrast.test.ts` | Every contrast floor above, computed from `tokens.mjs`. |
| `src/features/light-theme-ink.test.ts`, `meridian-identity.test.ts` | The ladder, the brass reservation and the retired colours. |
| `src/components/ui/*.test.tsx`, `src/hooks/use-return-focus.test.tsx` | How the parts behave: names, roles, states, reach under a finger, and where focus goes. |
| `scripts/mobile-smoke.mjs` | In a browser: the faces, and the size of a screen’s title on a desktop and on a phone. |
| `scripts/check-typography-contract.mjs` | The faces, the reading sizes and the wordmark. |
