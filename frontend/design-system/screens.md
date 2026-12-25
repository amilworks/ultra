# Screens

Every screen is the frame from the [README](README.md) with parts from `src/components` set into it. Start from its recipe before you invent a layout. The recipes give the desktop first, then what changes on a phone.

## Home

One centred column, `frame-chat` wide, with nothing at its edges.

- The drawing of the grid, then a line of `body` in `text-muted`, then the question in `display`.
- The Composer, already focused, so people can start typing.
- Under it, in this order: a Notice if there is one, a tonal Button that continues the last conversation, and a ghost Button that opens the starting points.

**On a phone** the drawing goes, the question sits in the upper half, and the Composer stays at the bottom. The top bar shows the Wordmark.

## Chat

One centred column, `frame-chat` wide, with the Composer pinned under it. There is no header, because the sidebar already shows which conversation is open.

- Questions and answers are set as Message shows. While Ultra works, Thinking stands where the answer will be.
- An answer that failed is a Problem in that same place. The question above it stays as it was.
- A chart, a figure or a table Ultra made is part of the answer, not a card beside it.

**On a phone** the top bar carries the conversation’s name, and New chat is its one action.

## Resources

- **Header:** “Resources”, then the count as context. New at the right opens a Menu.
- **Toolbar:** a search Field that takes the spare width, Filters, Refresh.
- **Content:** ResourceTile in `u-tiles`, or a Table. The choice is in Filters.
- **Filters** open as a sheet from the right, 400 wide. Each group is a row of FilterChip under a `caption` label. Reset and Done are at the foot.
- **While files are selected**, their count and what you can do with them take the toolbar’s place. The search returns when nothing is selected.

**On a phone** Filters becomes an icon and its sheet comes up from the bottom. Tiles are two across.

## Notes

- **The list** is `frame-list` wide. The title sits at its top, on the gutter, then a search Field, then ListRow. Where notes are kept is one line of `caption` at its foot.
- **The note** fills the rest, in `reading`, at most `frame-reading` wide. Its first line is its name.
- **New note** is in the header once there are notes. While there are none it is in the EmptyState, and only there.

**On a phone** the list is the screen. Opening a note replaces it, and the top bar gets a way back.

## Training

- **Header:** “Training”, then the model and what it looks for as context. Tabs take the toolbar’s place: Review, Training & versions.
- **Above the picture:** how far you are, in ink because the progress is yours, then Add frames, Refresh, and a SegmentedControl for one frame or all.
- **The picture** sits on `viewer-bg`. Boxes are drawn in the series colour of their class, and the name of the class is beside its dot below.
- **The question** is at the right in `heading`, with one line of help. The answer that agrees is the primary Button and the other is tonal, both 44 high. Fixing it and skipping it are ghost. Each shows its key.

**On a phone** the question comes under the picture, and the two main answers share a row.

## Admin

- **Header:** “Admin”, with the period as a Select and Refresh at the right. Tabs: Platform value, Operations, Users.
- **Content:** Cards 16 apart. The chart that matters most is first and takes the full width, then Stats, then the HeatTable, then pairs of cards from 1080.
- A chart’s card has a `heading` that says what is plotted and one line that says how it is counted.

**On a phone** everything is one column, and the period takes the full width under the tabs. Tables scroll inside their cards. The page never scrolls sideways.

## Lens

- **Header:** the file’s name is the title, cut in the middle. Its type and size are the context. A SegmentedControl changes the view, and Full screen is beside it.
- **Content:** the stage, on `viewer-bg`, fills the rest of the screen. Controls over the picture are Readouts: zoom at the top right, the scale at the bottom left.
- **Controls for the data**, such as channels, slices and contrast, sit beside the stage in a panel `frame-list` wide. They use Slider, Switch and Select, never glass.

**On a phone** the stage runs edge to edge. The view control and Full screen share one row under the top bar.

## Settings

A Dialog, 880 by 560, that opens over whatever you were doing.

- **At the left**, a list of pages 224 wide on `sidebar`, drawn as SidebarRow.
- **At the right**, the page’s name in `heading`, then one row for each setting: its name in `action`, one line under it in `small` if it needs one, and its control at the end.
- Settings apply at once. A page has a Save only when you type into it.

**On a phone** it is a sheet that covers all but the top edge, with Tabs across the top.

## Before you call a screen done

1. The title starts on the gutter, and it is level with the wordmark.
2. There is one `title`, and no group has two primary buttons.
3. Press Tab from the top. You can see where you are at every stop.
4. Look at it in Night.
5. Look at it 390 wide. Nothing scrolls sideways and every target is 44.
6. Ask for reduced motion. Nothing is missing.
7. Look at it empty, loading, broken, and with a very long name.
8. Read it aloud. Nothing is said twice.
