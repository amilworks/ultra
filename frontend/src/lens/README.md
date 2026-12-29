# Lens

Lens shows image data: slices, volumes, channels and time. This folder is its interface.
The pictures come from the Lens engine, which is written in Rust (`engine/` at the top of
the repository) and runs in workers (`engine/` in this folder).

How things look is decided by the design system: `frontend/design-system/README.md` and
the recipe for Lens in `screens.md`. This file says what the screen does, which words it
uses, and how the code is cut.

## 1. Five rules

1. **The picture comes first.** Nothing lies over the data that does not explain it.
2. **Nothing changes that nobody touched.** Another slice, time point, channel, view or
   window size never changes the contrast, the place, the zoom or the angle. The exceptions are
   what a first look puts right, which is the contrast of a channel in which it has found nothing and
   a picture in which there is nothing to see, and the contrast that all wells of a plate have in
   common (section 7).
3. **Numbers are the file's numbers.** A value on screen is the stored sample, scaled as
   the file says. It has a unit only if the file names one.
4. **What is missing is said once, in words, where it is missing.** What is complete is
   not mentioned.
5. **A control that cannot act is not there.** Every file gets the same panel in the same
   order, less what does not apply to it.

## 2. The screen

The frame is the one every viewer has: the file's name with its size, the views, Full screen and the
menu beside them, the stage, and the panel. From 1080 wide the panel stands beside the stage. Below
that it stands under the stage and scrolls by itself. The stage keeps three fifths of the height, so
the picture stays in sight while something is set, and a finger always finds the panel. In a window
that is lower than 480 and at least one and a half times as wide as high, such as a phone held
sideways, the panel stands beside the stage, which is never narrower than 128. A window with a mouse
that is lower than 360 and narrower than 720, such as a page that is enlarged to 300 %, has room for
neither. There everything from the row of files to the panel is one column that scrolls like any
other page. The stage is 32 lower than all that can be seen, so that a strip of what comes before or
after it always shows, and a wheel over it scrolls on, to the panel and back. In full screen the
wheel goes through the slices as everywhere. When the sidebar of the app starts folded is said in
the design system. On a phone the stage runs from edge to edge.

| View | Shows | Offered |
|---|---|---|
| **2D** | One slice. For data with depth, across any of the three axes | Always. Every file opens here |
| **Slices** | Three slices through one point, and the volume beside them where there is room | With at least 2 samples along every axis |
| **Volume** | The data as a body | As Slices |
| **Data** | What else is in the file, such as its tables | If it holds more than pictures, as an HDF5 file does |
| **Metadata** | What the file says about itself | Always |

The views share the point, the time, the channels and the contrast. All slices share one
place and one zoom, in 2D as in Slices. The volume has a camera of its own. Both cameras
stay when the view or the direction changes.

**Tiles.** In Slices the tiles stand two by two with gaps of `space-12`: Axial, Coronal,
Sagittal, or else XY, XZ, YZ, and the volume as the fourth. Only where the stage is lower
than 480 and more than one and a half times as wide as high do the three slices stand in one
row, without the volume.
Each tile has its own ground and rounded corners, like a stage.

**Ground.** Slices float on `viewer-bg`, which follows the theme. A volume stands on
`viewer-volume`, dark in both themes. This holds for its tile in Slices too, so a volume
looks the same in both places. A part of the data that has not arrived, or for which the
file has no value, is a flat grey that is neither the ground nor black.

**Metadata** covers the stage and the panel. It is written from the description that Lens
opens, never from `/viewer`, and it holds the notes about the file (section 6). A spacing that
the file does not give is a `?` there, and not what the picture is drawn with. The levels are
called "Levels for viewing", because the server makes them for a file that has none.

**Data** covers both as well. The workspace fills it, and Lens gives it the place (`data` in
`LensViewer.tsx`). For an HDF5 file it is the list of its datasets with a preview of each, and the
charts of one from materials science, with the parts of the previous viewer. The maps of such a
file have no section there, because they are its pictures. Nothing of it is loaded before it is
opened for the first time. After that it stays as it was left while the pictures are seen.

**Full screen** keeps the toolbar with the file's name, the stage and the panel. A button in the
toolbar, "Hide panel", gives the panel's room to the stage. It is not there while Data or Metadata
covers the panel. On a phone there is neither the name nor the panel: the picture is alone with the
views. With a mouse the zoom control fades after a while; on a touch screen it stays.

**Before the first file** it is not known whether there will be a panel. Its place is kept, so that
the words of section 6 do not move when it comes. So that no edge jumps where there is none, the
stage has no ground until there are such words.

## 3. The panel

Sliders follow a finger once it has gone 10 px sideways, or go to where it is lifted. Up and
down, a finger scrolls the panel and changes nothing. After a key, a step button or a typed
number a screen reader says the new place.

Groups in this order: Picture (in a plate Well), Position, Volume, Cutaway, Channels, Contrast, More,
Measure. What belongs to the view comes first, then what all views share. A group appears
when it has something to act on. One that is closed at first comes into sight with what is in
it when it is opened. A photo, which is one colour picture of 8 bits, is shown as it is: it has
no panel, and the stage takes its width.

The three channels of a colour picture count as one. Many files say that they are one. Three
channels of 8 bits in one plane also are, if nothing speaks against it: the file gives them no
other colours, nobody has set their contrast in ImageJ, and their names are missing, one for all
three that is no colour, only numbers, or those of red, green and blue. With more bits, in a
stack or over time, colours are measured and may be dark. So they have a contrast, one for all
three. Of labels one channel is shown at a time. They have a single look: no contrast, no
projections to choose from.

### Picture
A `Select` with the pictures of a store that holds several. Choosing one opens it like a
file of its own. If that one cannot be shown, or is not there any more, the picture from before
comes back as it was, and a line says so (section 6). If that is gone as well, the first one does.

### Well
In a plate, in the place of Picture. It can be used while the next picture is on its way, too, and
goes on from the one that was asked for last.

- **The name** of the open well stands in the heading, as a field. `B3`, `b 3` and `B03` are the
  same there, and a name that no well with a picture has brings the old one back. Two buttons
  beside it open the well before and the next one, and repeat while they are held.
- **The map** shows the wells as they lie on the plate. The open one is filled, and its row and its
  column stand out at the edges. The others that hold a picture can be pressed, and those without
  one are a dot. The one under the pointer is named in the heading: `C5`, or `H12, no picture`. A
  well is as large as the panel allows, but at most 28. Where the names at an edge do not all have
  room, only every second, third and so on is there. With more than 98 rows or columns a well would
  be smaller than 3, and there is no map.
- **Acquisition,** a `Select`, if the open well was taken several times. One that has no name in the
  file is `Acquisition 2`.
- **Field,** a slider like those under Position, if this acquisition has several in the well.

### Position
| Control | When |
|---|---|
| Direction of the slice: XY, XZ, YZ. For patients: Axial, Coronal, Sagittal | 2D, data with depth |
| One slider for each axis that can be stepped along: the axis across the slice in 2D, all three in Slices | More than one sample along it |
| Time | More than one time point |
| A button at the left end of each line that plays it, and pauses | With each slider |
| Speed, beside the heading: 2, 5, 10, 20, 30 per second, Real time | While something plays. Real time if the file says so, see below |

In 2D the slider is called Slice. In Slices the sliders have the names and the order of
the tiles, or else Z, Y, X.

A slider shows `43/96`, counted from 1. Quietly before it stands, for time, how long after
the first point that is, if the file has a step: `8.8 s  12/300`. If the picture is made of
several slices, because it is thick or drawn from a coarser level, they stand there:
`41–48  43/96`. In a video the time is written as players write it: `1:08.80  2065/2400`. If its
pictures are not equally far apart in time, it is the moment of this one.

The number is a field and looks like one from the start, as high as its line. Enter takes
what was typed, and so does leaving the field. A number past the end becomes the last slice,
and Esc brings the old one back. Beside it stand two buttons, one slice back and one on,
which repeat while they are held.

**Playing.** It goes on from where the slider stands, and after the last step comes the first.
One thing plays at a time. Every step is seen: the next one comes when the time of the one before
is over and that one is on screen. So a slow line makes it slower and leaves nothing out, and a
step that cannot be loaded is seen as what it is and does not end it. The one before stays until
the next one has no holes, and for up to half a second until that is sharp. If this is not enough,
the steps come without their details until one has them in time. Another slice that somebody takes
while time plays does not wait for them. Slices play although the volume beside them may have
nothing to show yet.

A step of a volume is hundreds of slices. If the line cannot bring them, or the memory has no room
for the next ones, the volume is shown coarser while it plays, and the line at the bottom of the
picture says so. A step may take twice its time, at most 0.4 s, if it is finer for that. Once all
steps are there it gets finer from round to round. When it stops, it is as fine as ever, and a video
is always made of the finest.

At first it goes as fast as the pictures were taken, `Real time`, if the file says that these are 5
to 30 in a second, and in a video up to 60. A picture of a video stays as long as the file says of that
one. A video never gets coarser while it plays: if its decoder is too slow, it goes slower. Else it is `10 per second`, or slower if so few steps would be over in less than
two seconds. A speed that somebody chooses holds for everything that plays in this file.

It stops at the step that is on screen when the button is pressed again, and when somebody
measures, saves a picture or a video, or copies a picture. It stops, too, when anything else moves
the same slider, when somebody holds its handle or presses a key at its end, when a point is put
while slices play, when the view has no such slider, and when Metadata covers the picture. Zoom,
contrast, channels, turning a volume and the reading go on meanwhile. While the page is in the
background or nobody can be reached, it waits.

### Volume
In the volume view.

| Control | When |
|---|---|
| View from: four buttons, Tilted, Front, Top, Side. The one in use is marked until the volume is turned by hand | Always |
| Projection: Maximum, Average, Solid, Surface | Not for labels, and not if only masks are shown. Colour pictures have Average and Solid |
| Density, Hide below | Solid, not for labels |
| Surface at | Surface, not for masks |
| Light | Solid, Surface, labels, masks |

The largest red, green and blue on a line of sight lie in different places and together are the
colour of nothing, and a surface has the colour of one channel. So colour pictures have neither.
A volume of which only masks are shown is their surface. Beside other channels a mask is one, too:
every sample of it is as dark or as bright as it can be.

Density is relative to where it starts, `×2`. Hide below and Surface at are values of the
file while one channel or a colour picture is shown, `300`, and parts of the brightness with
several, `40%`.
Their lines reach from the darkest to the brightest value of the window. Until somebody sets
them they lie at 8% and 50% of the window and move along with it. After that they stay when
the contrast changes, as far as the window reaches: beyond it all values look the same, so there
they lie at its end until it reaches them again. A surface at the darkest value of the window
begins just above it, because everything darker looks like it, too. And what is as bright as the
other end is never hidden.

### Cutaway
In the volume view, closed at first. One line with two handles for each axis, with the
names and the numbers of the sliders under Position, and "Reset" beside the name once
something is cut. While the group is closed, a line under its name says what is cut:
`Axial 1–90`. A cut shows its slice.

### Channels
For data with more than one channel. One line for each: its colour, its name or else
`Channel 3`, and a check while it is part of the picture. If nothing of it can be loaded, the
line says so before the check: "Not loaded". At most 8 are shown together; then the other lines
are off, and one line says why: "8 at most". The last channel in the picture cannot be switched
off.

Above 8 channels the panel lists those that are or were in the picture, in the order of
the file. Over them stands a button "Choose channels" with `3 of 44` in it, which opens a
list with a search field. The search finds names, and a channel without one by its number.
Under the stage the list is not as wide as the panel, so that the picture stays in sight. On a
phone it lies over the picture. A channel that is switched off keeps its line, without the
check, until that list is opened: comparing by switching off and on is what people do with
channels all day.

The colour opens a small menu: nine colours, any other one, and a way back to the colour of
the file, which is there from the start so that nothing moves when a colour is chosen. A name
such as Red says a colour, too.
Everything that was set for a channel stays while it is not in the picture.

### Contrast
For one channel at a time. If several are shown, a `Select` in the heading says which one.
A channel that is switched on for the first time becomes the one; if the one is switched
off, the first in the picture takes its place.

- **The line.** The histogram of the samples in which Auto was found, with the
  window as two handles on it. It changes only with the window, not with the slice or the
  time. The line shows the window and half its width on either side, as far as there are
  samples, so both handles can always be taken hold of; it takes its new scale when a handle
  is let go. The bars are logarithms of the counts, and an empty bin has none. A mask has one
  handle, its threshold, and what lies above it is marked on the line. That of a video comes from
  three of its pictures, and it is counted only while nothing plays, because the decoder has enough to
  do.
- **Two fields** under it, each with its name beside it: Darkest and Brightest. If one is
  moved past the other, the other goes along. Where the windows of CT are offered they are
  Level and Width instead. They share a line only if the longest number of the channel can be
  seen whole there: a number that is cut off reads as another one. In what is typed, a comma
  before three digits separates thousands, and any other one decimals. A mask has one field,
  Threshold, and beside it the button Otsu, for the threshold that divides the samples of the
  present time point best. It is marked while the mask has that one.
- **Named windows,** of which the one in use is marked, and of two that are the same the one
  that was pressed, else the first: "Auto", which a first look at the samples gives; "Full",
  from the smallest to the largest sample seen so far, those on screen included, which is another
  window once a larger one was seen; "In view", which the samples on screen give; "As in the
  file", the window that the file has, or for colours of 8 bits without one from 0 to 255, as
  other programs show them; and those of CT for patient data whose lowest sample is air,
  from −3100 to −900: Brain, Subdural, Stroke, Soft tissue, Posterior fossa, Bone, Lung. While
  nothing of the channel can be loaded, there is neither an Auto nor a Full nor an "In view" to
  press. In a plate "All wells" comes before them (section 7).
- **In view** is found like Auto, but in what is on screen when it is pressed: in 2D in the part of
  the slice that can be seen, in Slices in that of all three, in Volume in what the cutaway has
  left. It does not follow another slice or another zoom (section 1). It is marked only while the
  same samples are on screen, so that it can be pressed again anywhere else. If all of them have one
  value, it cannot be pressed. CT does not have it, because its own windows say the same for every
  scan.
- **Mask,** the last of them, though it is no window: only what lies above a threshold is seen, all
  of it as bright as it can be. A sample belongs to it if its stored number is larger than the
  threshold. The first time that is Otsu's, and later the one from before. The button is marked at
  once, and the picture changes when the threshold has been found. If that takes more than 2 s,
  "Looking for a threshold" stands below. If there is none, because the file is in parts that are
  too large to look into, it is the middle of the window. Pressed again, or with a window in its
  place, all values are back as they were. Labels, colour pictures and channels whose values fall
  while the stored numbers rise have no masks.
- **What is saved with the file,** in one line under them, and only for a mask, so that everybody
  sees the same one. The table is below.
- **Labels on offer,** in the same place: "These may be object numbers", and a button "Show as
  labels". The line is there if the samples look like the numbers of objects and the file does not
  open as labels by itself (section 7). Whoever has set anything in this group, or has gone back
  from labels to numbers, does not see it.
- **Same for all files,** a switch that is off at first, if several files that may be pictures are
  open together. In a store with several pictures, and no other file beside it, it is called "Same
  for all pictures". What this group sets then holds for all of them, so that what is brighter in
  one looks brighter. When it is switched on, nothing on screen changes: the contrast in sight is
  the one that the others get. From then on a change in any of them holds for all, and Auto, Full
  and In view take the samples of the file in which they are pressed. Channels belong together if
  they have the same name, or none and the same place among those without one, and the same unit, or
  without one the same type, and if 0 is white in both or in neither. If no other file so far had
  the like of the channel, a line says so: "No other file so far has this channel", or "No other
  file so far is like this one" for a colour picture, which goes with colour pictures only. Files
  that were open before it was switched on count as well, and where the switch speaks of pictures,
  so does the line. The colours of a single channel go along. Those of several stay with each file,
  because they tell its channels apart. A mask goes along with its threshold. What is saved with a
  file is saved with that one only. When it is switched off, nothing on screen changes either, and
  every other file has its own contrast back.
- **More contrast,** closed at first: Gamma, Negative, "Mark values outside", and for a file with a
  single channel its colours, Gray and the colour maps. For whole numbers one of them is Labels: a
  colour for each number, never smoothed, never averaged. A file that opens as labels (section 7)
  starts with it, and then this choice is all that is left of the group: it is the way back to
  numbers, and leaves the group open. Colours repeat, so the number in the reading decides. A single
  channel that has a colour of its own in the file starts with that one. A mask has a colour, too,
  but neither Gamma nor Negative.
- **Mark values outside** shows in 2D and Slices what the window cuts off. Samples below it are
  light blue and samples above it pink, whatever colour the channel has, and a line under the switch
  says so: "Blue is too low, pink is too high". While the group is closed, that line stands under
  its name. The marks are about the channel of this group, or about all three colours of a picture,
  for which the switch stands in this group itself. They are part of a saved picture. There is no
  such switch in Volume, where a pixel stands for a whole line of samples, nor for a mask or
  a window without width, because nothing is outside of a threshold.

| Mask | Line |
|---|---|
| Nothing is saved, and the file is one's own | A button: Save with the file |
| It has the threshold that is saved | Saved with the file · Remove |
| Another one is saved | Saved: 1310 · Use it · Replace it |
| Somebody else's file, or Otsu's threshold cannot be found | Saved with the file, or: Saved: 1310 · Use it. Nothing if nothing is saved |
| It is being done | Saving…, or Removing…, in place of the button that was pressed |
| Somebody else was faster | Below it: Somebody else has changed it meanwhile. Their threshold is the saved one now, and the mask keeps its own |
| It went wrong otherwise | Below it: The threshold couldn’t be saved |
| It went wrong, and another channel, view or file is in sight by then, or no panel | A message: Couldn’t save the threshold of cells.tif. Try again |

What stands below it goes with the next change of the threshold. Otsu's threshold of the present
time point belongs to what is saved. If somebody leaves the file while that is still being looked
for, nothing is saved, and the message says so.

The mask stays when what is saved is removed, so that it can be saved again. The button to save and
the one to remove stand in the same place, so a press within half a second after the last one does
not count: a double click saves, and does not take away again. "Saved with the file" and "Removed
from the file" are said to screen readers. "Use it" is gone once it has been pressed, and the focus
is on the words "Saved with the file" then. A threshold is saved for the present time point and for
all others that have one.

### More
In every view, closed at first. While it is closed, a line under its name says what is not
as usual, such as `10 slices, Maximum`, and for patients which side is left.

| Control | When |
|---|---|
| Smooth | 2D and Slices, not for labels, and not while a mask is shown: no sample is half inside |
| Crosshair | Slices. On at first |
| Overlap: Add, Brightest | More than one channel |
| Left and right: Neurological, Radiological, As stored | 2D and Slices, patients |
| Perspective, with an angle of 30° from the lower to the upper edge | Volume |
| Full detail | Volume, if the file has coarser levels. On a phone also Slices, if they are shown coarser to load less. It is one switch for both |
| Thickness, with Maximum, Average or Minimum once it is more than one slice | 2D and Slices, data with depth, not for labels. Colour pictures are averaged, without a choice |

Thickness is one slice or a length that is the same in all directions: `5 mm`. If the file does
not give the spacing of every axis, it counts slices, in Slices those of the direction where they
are closest. It stands last, because its choice appears below it while the hand is on the slider.

### Measure
In 2D and Slices, where there is a panel, and always in the menu: one switch without a
heading. There is one distance at a time. It belongs to the slice and the time where it
was drawn, and shows only there. A new line replaces the old one, and switching off takes
it away.

## 4. On the picture

Everything written over a picture stands on the dark glass and in one place:

| Place | What |
|---|---|
| Top right | Zoom: `Fit` or `73%`, out, in, fit. The number needs a tile that is 300 wide. Turning a volume does not end `Fit`. Out and in keep the point where it is, else the middle. Not in Slices on a phone: two fingers zoom there. Nor in a slice lower than 112 or a volume lower than 132, where it would lie on the middle or on the axes |
| Bottom left | The scale. If the slices stand two by two and are narrower than 300, it is below the name of its tile, because a flat slice lies in the middle and has to stay free. There it waits while there are words, if there is little room below it |
| Bottom left, above the scale | What is missing (section 6) |
| Bottom right of the slice under the pointer | The reading: position and values there |
| Top left of a tile | Which slice it is: `Axial`, `XY`. Where the panel is hidden, and in a video, with its number and in 2D too: `Axial 43/96`. There the first tile also says, in every view, which picture of a plate it is and the time: `A3, field 2`, `Time 4/20 · 2.4 s` |
| Middle of the right and of the lower edge | R, L, A, P, S, I, only for patients |
| Bottom right of a volume | Three short axes that turn with it, each with its letter: R, A, S for patients, else X, Y, Z. One that points at the eye is a dot without a letter |
| At the end of a measured line | Its length: `12.3 mm`. "Unknown length" if it leads to other planes and the file does not say how far apart they are |

In Slices the zoom, the scale and the words belong to the stage and not to a tile: there is one of
each, in its outer corners. Nothing lies over something else. In a tile narrower or lower than 170
there is room for one of them: the words, else the reading, else the scale. In a wide one it stands
in the left half, beside the zoom. Where the name of the tile or the zoom leaves no room for the
reading or for that scale, it waits. A name that has no room beside the zoom stands below it. A tile
that is narrower than 280 and lower than 96 has neither the letters of a patient nor the axes of a
volume.

**100 %** is one pixel of the screen for each sample, along the side where samples are
closest.

**The scale.** `50 µm`. A spacing without a unit: `100 units`. Without a spacing it counts
samples: `200 px`, or `200 voxels` in data with depth. In perspective there is none,
because a length is right at one depth only.

**The point.** Slices all pass through it. It is always a whole sample. In 2D a click puts
it: a small cross with a free middle, which a click on it or Esc takes away. In Slices it is
where the lines of the crosshair meet, a light colour with a dark edge that leaves the
middle free. It can be dragged as far as all slices keep it in sight. The volume shows the
three slices as thin outlines in the same colour. The cross in 2D is not part of a saved picture
or video.

**The reading.** It is taken under the pointer, and at the point while no pointer is over
the data. It belongs to the slice and the time on screen, and position and value belong to
the same sample.

- The position. Calibrated: `128.4, 75.0 µm`. Patients: `L 12.3  P 45.1  S 20.0 mm`.
  Otherwise the sample: `512, 300 px`. Positions start at 0 in the middle of the first
  sample, as in Python, unless the file says otherwise. Only sliders, channels and the numbers
  of slices count from 1. A position has as many digits as tell two neighbouring samples
  apart. Along an axis whose spacing the file does not give, the slice stands in place of a
  length: `85.2, 65.0 µm, Z 3`.
- The value of every shown channel with its colour: `37`, or `37 HU` if the file names a
  unit, or `Label 17`, or `No data`. A value that is not whole has six digits, and none that
  only come from calculating.
- Over a thick slice it is the largest, the average or the smallest of the file's samples
  there, and the first and the last say where: `310, slice 46`. Of more than 256 slices nothing
  is read, and `–` stands there.

It is always read from the file at full resolution, never from the screen. The position
follows the pointer at once. Each value is there as soon as it has been read. Until then there is
`…`, also while the server has trouble, and `–` if it cannot be read. If no other could be read
either, a line says why (section 6). One place at a time is asked for, always the newest, and the
words may be a moment behind (80 ms). While a picture is dragged, the reading stays on what the
hand holds. While a video plays there is none, because its decoder would have to go back for each
value. Each part of it keeps room for its widest words, so that nothing moves. The reading is
at most half as wide as its slice and breaks into lines. Below 720 or lower than 480, and where a
slice is narrower than 300, it stands at the bottom left with the words about what is missing.

## 5. Pointer, touch and keys

| Input | 2D | Slices | Volume |
|---|---|---|---|
| Drag | Move the picture | Move the picture; on the crosshair's middle, move the point | Turn it |
| One finger | At Fit, with depth: up and down through the slices, one every 8 px. Else move the picture | The same, in that tile | Turn it |
| Shift + drag, two fingers | Move the picture | Move the picture | Move it |
| Wheel, two fingers on a trackpad | Next slice. Without depth: zoom | Next slice of that tile | Zoom |
| Pinch, Ctrl or ⌘ + wheel | Zoom where the pointer is | The same. The other slices zoom around the point | Zoom |
| Click, tap | Put the point there | Put the point there. Another slice moves only if the point would be out of sight | – |
| Double click | At Fit: closer there, to 100% or twice as large, whichever is more. Else Fit | Open the slice in 2D | Fit. The angle stays |
| Hold C and drag | Contrast: right is wider, up is brighter, in the steps of the handles. Of a mask, up lowers the threshold | The same | The same |
| Right click, long press, menu key | The menu | The menu | The menu |

A double click takes back what its first click did. In Slices a double click on the volume
opens it as the view.

**The wheel.** What scrolls a page down goes to the next slice. A notch of a wheel is one
slice, and so is every 30 px on a trackpad; one event is never more than one slice, and
the last slice is the end. Sideways the wheel does nothing, and neither does it while a
button is held. Over the stage it never scrolls the page, unless that is one column (section 2).

**Measuring.** Two clicks, or Enter twice, set the ends; a drag does both at once. A long
press then opens no menu. The length is measured between two places in the file's unit, so
unequal samples count as what they are.

**The menu:** Fit image to view · Measure · Copy position and value · Copy picture · Save
picture · Save video · Download original · Show as channels · Full screen · Keys · Use the previous
viewer. "Save video" is there if this browser can make one and something in the view can move.
"Keys" opens the list that `?` opens; it is not there on a touch screen. For a store, which is a
folder, "Download original" is "Download as zip". "Show as channels" is there for a colour picture, and
"Show as a color picture" for three channels, unless they are a stack with more than 8 bits: those
are stains. The menu stands where it was asked for,
also if it was open in another place, and under a finger always inside the window.

A button with three dots at the end of the toolbar, "More actions", opens it as well, for everybody
who does not think of a right click. "Copy position and value" is not there then, because nobody has
pressed a place. The button is not there while Metadata covers the picture, nor in a window that is
narrower than any phone, such as a page that is enlarged to 400 %.

- "Copy position and value" writes one line with all digits, and with the samples counted
  from 0: `x 512, y 300, z 42, t 11 (from 0) · 128.0, 75.0, 42.0 µm · GFP (c 1) 412`. In a plate
  it begins with the well: `A3, field 2 · x 512, …`.
- Nobody sees a clipboard, so a toast says what is in it: "Position copied", "Picture copied".
- A picture is copied and saved as it is on the stage, with its scale, letters, names,
  words and the measured line, as soon as it is at rest, and after 5 seconds at the latest.
  If it was not complete by then, the toast says so. A complete one is without words that wait for
  something else, such as "Preparing this file". The name of a saved one says which slice
  and time it is: `cells-xy-13-time-4.png`, also for a file with two extensions such as
  `cells.ome.tif`. In a file that holds several pictures it says
  first which of them it is: `slides-picture-2.png`, or `screen-a3-field-2.png` in a plate.
- "Save video" asks what moves, from where to where and how fast: the slices, time, or one turn of a
  volume. At first it is what Space plays, and for a volume without time the turn. A video shows
  what a saved picture shows, and the numbers of slice and time, because no panel stands beside it.
  Each step is one picture of it, which is taken when it is at rest, however long that takes. The
  stage goes through the steps meanwhile, and the dialog says how far it is: `Picture 44 of 96`.
  Afterwards everything is where it was. All pictures have one size and one contrast: if the window
  gets another size meanwhile, or if the contrast is found only then or has to grow, it begins again.
  A turn has 240 pictures and lasts 8 seconds, and after its last one comes the first.
  The file is an MP4 with H.264, or with VP9 where a browser has no H.264, and at most 4096 × 2304
  pixels large, or 2304 × 4096. Its name says what it goes through: `cells-xy-1-96-time-4.mp4`,
  `head-volume-turn.mp4`. It goes on while the page is in the background, except on a phone. If it
  cannot be made, the dialog says `The video couldn’t be made` and offers Try again, with everything
  that was chosen.

| Key | Does |
|---|---|
| ↑ ↓, Page Up, Page Down | One slice, ten slices. Up is the higher number, as on a slider. In Volume: turn it |
| ← → | Time; without time, one slice. In Volume: turn it |
| Home, End | First and last slice |
| Shift + arrows | Move the picture |
| + or =, −, 0 | Zoom in, out, fit |
| 1 to 9 | The channel in that line of the panel, on or off |
| Enter | What a click does, in the middle of the slice that has the focus |
| Space | Play and pause: what plays, else time; without time, the slices that have the focus |
| N, P | The next and the previous well that holds a picture, row by row, with the same field. In another file that holds several pictures, the next and the previous of these |
| Shift + N, Shift + P | The next and the previous field of the well |
| M | Measure |
| F | Full screen |
| Esc | Ends one thing at a time: the measuring, the point in 2D, Full screen, the sheet around the viewer |
| ? | This list |

**Focus.** Every tile is a stop for the Tab key, with a name such as `Axial, slice 43 of
96`, and takes the focus when it is pressed. Keys that move a slice move the one that has
the focus. When the focus came by keyboard, a small cross stands in the middle of the
tile: the reading is the one there, and Enter does there what a click does.

The stage has the focus when the viewer opens, and after a view was chosen with the pointer. A
click beside the controls gives it back to the picture. Keys act while the focus is in the
viewer. While a picture is on its way they act without it, too, because the browser takes it from
what is hidden or switched off. A key that the focused control uses itself is its own, such as the
arrows, Home, End and Page Down on a slider or on the views, and Enter and Space on a button. On a
line with two handles Home and End move the one that has the focus, at most to the other one. A
field, a `Select`, an open menu and an open dialog keep every key. In a field Esc takes back what
was typed; once more, it leads back to the picture. With ⌘, Ctrl or Alt a key belongs to the
browser. The next file leaves the focus on its control. Among the views it goes to the one
that this file is shown in. If the choice of a speed has it when that goes away, it goes back to
the picture.

**N and P** stop at the first and at the last picture, and pass what could not be opened. They can be
used while the next one is on its way. Held, they wait for each, so that all of them are seen. So do
the arrows on the map.

**The map** of a plate is one stop for the Tab key, on the open well. The arrows open the next one in
their direction that holds a picture, and Home and End the first and the last one in the row. Whoever
has pressed a well goes on from there with the arrows, so the map keeps the focus after a press.

**Screen readers.** A tile is an `application`, so that its keys arrive. After a key the
new place is said, `Slice 44 of 96`, and while a key is held only the first and the last one.
What else a key does is said too: `GFP off`, `200%`, `Full screen`, `Well B7`, `Field 2 of 4`. So
are a reading at the point, a distance and the words of section 6, and `Loaded` once what they said
was missing has arrived. The reading under a moving pointer is not. While something plays, its steps
are not said, nor the values at the point: its slider says `Playing` then, and its tile is called
`Axial, playing`. The key and the button say `Playing`, and `Paused. Slice 44 of 96`. Then the values
are said again. While a video is made, they are not said either.

## 6. Words for what is missing

The stage waits without words. They appear only if something takes long or goes wrong, and
one line at a time: the first that applies.

Before the first file they stand in the middle of the empty stage. The workspace says them while
it asks what the file is and loads this viewer, and then this viewer does. That is one wait, so
they come once and stay (`hooks/use-long-wait`).

| State | Words |
|---|---|
| A file is not open after 2 s | Opening this file |
| One of several pictures cannot be opened, and the one from before is back. This stands for 8 s, before everything below | Picture “1” couldn’t be opened. With the reason, if it is known: Picture “1” couldn’t be opened. Its data type isn’t supported. In a plate: Well A2 couldn’t be opened. It is damaged. In the open well: A3, field 2 couldn’t be opened. If there is none: Well A2 couldn’t be opened. It has no picture |
| The server shows the file in another way by now, or not in this viewer any more | This view is out of date · Open again |
| The session has ended | Your session has ended · Sign in again |
| The file is no longer shared, or was deleted | You no longer have access to this file |
| The connection is gone | You’re offline. Parts that were loaded stay visible |
| There is a connection, but no answer, or a proxy says that it does not reach the server | The server doesn’t answer. Parts that were loaded stay visible |
| Something in the file cannot be read | Some parts of this file are damaged, or: Some parts of GFP are damaged |
| The file is being unpacked on the server. A series is open meanwhile, as soon as its first time points are there | Preparing this file · 42%. Without the number while it is not known |
| Something could not be loaded after several tries | Some parts couldn’t be loaded · Try again. If it is not in every channel: Some parts of GFP couldn’t be loaded |
| A part or a channel in sight is still empty after 2 s | Loading |
| Coarser data is shown for more than 2 s, and nothing plays | Loading detail |
| Not all of it fits into memory, and the file has nothing coarser | Only the middle is shown. The rest doesn’t fit into memory |
| A volume is empty, because nothing in it is above Surface at or Hide below | Nothing here is above 4012. Lower “Surface at”. Of a mask: Nothing here is above 3900. Lower “Threshold”. Of several: Nothing here is above its threshold. Lower “Threshold”. With several channels: Nothing here is brighter than 12%. Of coarser data, which may miss what is small: Nothing at this detail is above 4012. If the contrast begins above all of it: Nothing here is above 4012. Change the contrast |
| On a phone, the slices beside each other would need more of the file than its GPU memory (160 MiB, after an accident less) | Shown at 1/2 detail to save data · Full detail |
| A volume that plays is coarser than otherwise, so that every step comes in time (section 3, Position) | Shown at 1/4 detail while it plays |
| The finest fitting level does not fit into memory | Shown at 1/4 detail. If only the pixels are fewer than the screen has: Shown at less than full detail |
| A largest or smallest value is taken from averages, or a mask is made of them | Small spots may be missing · Full detail |
| The file has no data for anything in sight | The file has no data here. Of coarser data: The file has no data at this detail · Full detail |
| Some samples in a slice have no value, such as NaN, in none of the channels. It is flat grey there (section 2) | Flat gray areas have no data. Of coarser data: Flat gray areas have no data at this detail |
| Everything in sight has arrived and has one value | Every sample here is 0. If samples that differ a little can look the same with the 32 bits of the picture: Every sample here is about 100000.5. Of coarser data: Everything at this detail is 0 · Full detail. Nothing is said of a label that the engine may hold under another number: one of 32 bits below 0, or one of 64 bits other than 0 |

That a session has ended, or that the file has changed or is no longer shared, is also said if only
a value, the histogram or Auto needs the server, while everything in sight has arrived. What was
loaded before can still be read, so the line stays until another try of the same ends in any other
way. As long as nobody can be reached, that try goes on.

The two lines about the connection come once a second try has failed, about a second after the
first, and only while something in sight is missing. The engine asks again by itself, at the latest
every five seconds.

While the server unpacks a series that is open, the number is asked for every second and changes in
its place. A screen reader hears "Preparing this file" once, and "Loaded" when all of it is there. A
time point that is not there yet arrives by itself. Whether a packed file is damaged is only known at
its end. If it is, nothing of it stays on the screen, and what follows is the same as for every other
damaged file.

Of coarser data it is only said what is so "at this detail". Averages and the most frequent labels
may all be 0 where a mask has a thousand small cells, and an average has no value where most of its
samples have none.

"1/4 detail" is the number of file samples along one side of a shown one. "Full detail" is
offered where it is a control (section 3). In Slices the small volume does not count:
it nearly always shows less than the file has, and the words would lie on a slice, which misses
nothing. Only if parts of it are missing for lack of memory, and nothing else is to be said, there
is a line: Only the middle of the volume is shown. The rest doesn’t fit into memory.

"Sign in again" opens a new tab, so nothing that was set is lost; the rest loads, and what could
not be read is read again, when the person comes back.

These replace the stage, with `Problem`:

| State | Title | Offers |
|---|---|---|
| The server does not answer | This file couldn’t be opened | Try again |
| The session has ended | Your session has ended | Sign in again |
| Unknown or not shared | This file is not here, or not shared with you | – |
| The viewer's own files cannot be loaded | The viewer couldn’t be loaded | Try again |
| The graphics stopped several times, or the browser has taken them away while a picture was shown | The picture stopped working | Try again · Use the previous viewer |
| The viewer itself breaks | The picture stopped working. The rest of the app stays | Try again · Use the previous viewer |
| Another viewer breaks | The viewer stopped working. The rest of the app stays | Try again |

Files of this viewer that an update has taken away come only with a new page. If its code is
missing, "Try again" loads the page. If it is a file of the engine, the connection may have been the
reason: "Try again" starts the engine again, and if the same happens, the next one loads the page,
but only if the server answers, and not twice within 30 seconds. What was set is lost with the page.

A file that is broken or of another kind opens in the previous viewer, which shows what it
can. So does every file in a browser that has no graphics from the start. Above a file whose
content is broken one line says: This file is damaged and may not be shown correctly.

Notes about a file, such as an assumed position of coarser levels, are in Metadata under
"Notes", in sentences. Codes and their sentences are in `model/words.ts`.

## 7. The first look at a file

1. **View:** 2D, the middle slice, the first time point, unless the file says otherwise.
   The slice is XY. For patients it lies across the direction with the thickest slices, or
   is Axial if they are about equal. If there is nothing in this slice, but something in others,
   the one in the middle of those takes its place as soon as they are known.
2. **Left and right:** Neurological, the patient's left on the left of the screen. The
   choice belongs to the reader and not to the file: it is remembered in this browser and
   holds for every patient. The small pictures in Resources follow it.
3. **Channels:** those the file marks as visible, else the first three. Light that went through
   the sample, such as a bright field, is white and hides the others, so it is left out where
   there is anything else. Of several channels, one without a colour has that of its name, such as
   Red, or the next of eight that is not like the colour of another. If there is nothing in any
   slice of the channels that are shown, the next one of the file joins them and is the one to be
   set, and so on until there is something.
4. **Contrast:** the window in the file. Else Brain, but only for what is surely CT:
   patient data, the lowest sample air, the highest from 300 to 32,000. In broken numbers, which
   functional MR has too, the automatic window has to begin in air as well.
   This guess chooses the first window and nothing else. Else the automatic window of the
   engine, which looks at samples from the whole file. Three channels of 8 bits that look like a
   colour picture, though the file neither says so nor gives them colours, have 0 to 255, as in
   a photo. So has a video. A stack or series that the file calls a colour picture has one automatic window for
   its colours, which begins at 0.
   A channel appears once it has a window and can be shown without holes. The window comes from
   a glance at three places, which is asked for with the first picture. If the server has yet to
   compute the coarser levels of a stack, these are places of the slice across z on screen, which is
   there before. For most pictures with one slice the glance is all there is to look at. For the
   others, the full look begins when the slices on screen have arrived, or after 1 s, and corrects
   the window once. If the glance took less than 50 ms, the picture waits up to 100 ms for the full
   look, so that its contrast does not change right after it has appeared. It does not wait if the
   server has to compute what that look is for.
   If there is no window after 1 s, the slice is shown from its smallest to its largest value
   until there is one. After the full look the window stays, if that has found a difference. While
   the server has trouble, that look is asked for again, as the picture is. If it fails for good,
   the window is the one from the glance, or the range in sight. While the server still unpacks a
   series, the glance is content with the time points that are there, and the full look waits for all
   of them.
   The look can miss every cell of a large mask. If it has found no difference, the window is the
   whole range of the type, and from the first difference in sight on the range that was seen so
   far. It grows with everything brighter or darker that comes into sight, until somebody sets a
   window.
5. **Masks:** a channel opens as a mask if a threshold is saved for it with the file. Each holds
   until the next time point that has one, and the first one for those before it, too, until
   somebody sets another threshold. Which channels are shown does not depend on it. A file with
   only two numbers is black and white as it is, and is no mask until somebody presses the button.
6. **Labels:** a file opens as labels if it says that it holds some. If it says nothing, it has to
   look so and to be called so. Its samples look so if they are like the numbers of objects
   (`engine/docs/picture.md`, "Numbers of objects"). It is called so if a word such as label, mask,
   seg, parcellation, instances or objects stands by itself in one of its names: that of the file,
   or that of the picture in it. `model/labels.ts` has all of them. The name alone does not say it,
   because CellMask is a dye, and neither do the samples, because a map can be drawn in flat grays.
   If only the samples say it, the group Contrast offers it (section 3).
   A file that is called so is looked at before anything of it is seen, so that no grays flash up:
   at a glance, and in full if that leaves it open. If the server has yet to compute the coarser
   levels, the glance is at the slice that the file opens with. The full look is not waited for
   while the server still unpacks a series, nor if the glance has seen nothing but black and white,
   because most masks hold a single thing. Both looks together have 3 seconds. Then the file opens
   in grays, and they go on beside it, so that labels may still be offered. It also opens in grays
   if it cannot be looked at, or if its labels cannot be had. So does one whose slices have more
   than 4096 × 4096 samples if its coarser levels are averages: labels cannot use those, so only its
   middle might be seen. And no file opens as labels by itself if somebody has seen it in grays
   before, if a threshold is saved with it, or if all files have one contrast and somebody has gone
   back to grays in one of them. One that has opened as labels is from then on as if somebody had
   chosen them.
7. **Smooth:** on for patients. Off otherwise: a sample becomes a square when it is larger
   than a pixel, and smaller ones are averaged. A volume is always smooth, except labels and
   masks.
8. **Volume:** Solid for patients and colour pictures, Maximum otherwise. But where half of the
   samples at the outer faces of the data are in the brightest quarter of the window, as around
   stained tissue on white, they would hide what is within. Such a volume starts with Average.

Another slice, another channel and Average only take the place of what nobody has chosen, in a file
that is open for the first time. The slice and the channel come before somebody has chosen another
slice, time, direction or channel, and before something has been in sight in 2D, or not at all.
Average comes when the volume is first in sight, unless somebody has chosen a projection.

What was set for a file is kept while the page is open, also when another file of the row is chosen
in between, and counts for more than what is saved with it. It is forgotten when somebody else signs
in. Files and pictures of the same size and spacing share the view, the point, the time, the
direction, the cutaway, the zoom and the angle, so that a segmentation can be judged against its
picture. If all files have one contrast (section 3), the next one is seen in it from its first
picture on. That is kept while the page is open, for the files that were open together when it was
switched on and for every file that is opened beside one of them. Another row of files begins
without it, and can have one of its own.

**A plate** has one look for all of its wells, so that they can be compared. Another well keeps the
place and the zoom, the view, the channels with their colours, and whatever else was set, also the
threshold of a mask, but not the measured line. What is saved with the file is saved for all wells,
and so everybody sees the same mask in each of them. What somebody says that the numbers are holds
for the whole plate, too, and if the first well opens as labels by itself, so do the others.
Pictures with other channels, such as those of the next staining, have a look of their own, and what
is saved for a channel holds only where the channel at its place has the same name.

It also has one contrast, or an empty well would look as bright as a full one. This is the smallest
window that holds those which the wells that have been open would have by themselves. It grows with
them until somebody chooses another one, and that holds for all wells. "All wells" goes back to the
common one. A channel in which there is no difference adds nothing to it. The next well waits for up
to 100 ms for its own window, so that nothing is too bright for a moment. A plate opens in the middle
and not at its edge, which is often empty: noise that is seen first looks bright until a well with
something in it has been open. If all files of the row have one contrast, the wells have that one too,
and it does not grow.

## 8. Which viewer opens a file

This one, if the answer of `GET /v2/uploads/{id}/viewer` has `lens.supported`, the browser
can draw with WebGPU or WebGL2, and nobody chose the previous viewer, or that one cannot show
the file. If the server or the engine cannot read the file after all, or there is no GPU, the
previous viewer opens without a message, except that a damaged file is called so. Of a store with
several pictures, or a plate of them, only the first one decides that.

"Use the previous viewer" is remembered in this browser. For files that both can show, a
line above the picture then offers "Use the new viewer". In Resources, the small picture of a scan
lies as in the viewer in which it would open. A threshold that was saved in one of them
is there in the other one. The previous viewer knows masks only of the first picture in a TIFF with
depth, and shows a saved one only at its own time point.

For a video the other viewer is the browser's player, and the words are "Use the player". It plays what
this one does not read: more than 8 bits, HDR, and what this browser gives nobody the pictures of. A
video with sound begins there, because this viewer is silent, and "Step through frames" above it opens it
here. Which of the two somebody has chosen holds for this video as long as the workspace is open, and
says nothing about pictures.

## 9. How it is built

```
LensViewer.tsx  What the workspace mounts: the frame, the views, the keys
shell/          The parts of the screen
  context.ts      What every part may use: the open file, where menus open, how to speak
  Toolbar.tsx     The views, "Hide panel", Full screen, the button for the menu
  stage/          The pictures: tiles, pointer, what is written over them
  panel/          The controls for the data
  video/          Saves a video of the stage: the dialog, how it is made, the encoder, the file
  Offers.tsx      What the menu offers
  Menu.tsx        The menu where the picture is pressed
  MenuButton.tsx  The same under its button
  KeysDialog.tsx  The list of keys
  Metadata.tsx    What the file says about itself, and its notes
  StageProblem.tsx  The words in place of the stage
  Spoken.tsx      What a screen reader is told
  keys.ts         One listener for all keys
  focus.ts        How the stage gets the focus, and when it may
  fullscreen.ts   Full screen, also where the browser has none
  picture.ts      The picture that is saved or copied
lens.css        The frame. What the stage and the panel need of their own is beside them
session/        One open file. No React
  controller.ts   Opens files one after the other and says how that goes
  session.ts      The state of the open file; sends it to the engine and takes its reports
  commands.ts     What a person can do. Keys, buttons, the menu and the pointer all come here
  beginning.ts    Puts right how a file is first seen, where that shows nothing
  player.ts       Plays the slices or time, and leaves nothing out
  windows.ts      Finds the windows of the channels and the lines of their histograms
  masks.ts        Finds the thresholds of masks and saves them with the file
  readings.ts     Asks for the values under the pointer
  patience.ts     Asks again while the server has trouble
  notices.ts      What is missing now, once it has been missing for long enough, or what happened
  surface.ts      Follows the size of the stage, the pixels of the screen and the theme
  park.ts         Keeps the engine for the next file
  memory.ts       What the workspace remembers about its files
model/          What the screen knows. Pure functions, no React, no browser
  source.ts       The open file: its size, axes, units, and what they are called
  plate.ts        The wells of a plate and their fields: their names, and who is beside whom
  pictures.ts     Which picture of a store the keys N and P open
  state.ts        LensState and everything that changes it
  first.ts        The first look: a description → a LensState
  labels.ts       Labels that do not say so: their names, and who is offered them
  view.ts         LensState → the engine's View
  layout.ts       The size of the stage → tiles → the engine's Stage
  overlay.ts      Between samples and the screen; what is hit by the pointer
  inSight.ts      Which samples of the file are on screen
  input.ts        Wheel and keys → what they mean
  contrast.ts     Windows, presets, fields, the line of the histogram, thresholds
  mask.ts         The threshold of a mask, and how it is drawn
  savedMasks.ts   What is saved with a file about its masks, in the format of both viewers
  tone.ts         What the group Contrast sets, and which channels of several files belong together
  lines.ts        How the lines of the panel lie on values: the sliders and the histogram
  colors.ts       The colours on offer for a channel, and the colour maps
  position.ts     Slices, time, thickness, directions, and what they are called
  course.ts       What can be gone through step by step, and how fast
  turn.ts         One turn of a volume
  video.ts        What a saved video can show, how long it lasts, and what it is called
  reading.ts      Values and positions as text
  numbers.ts      How numbers are written, read and rounded
  summary.ts      What closed groups of the panel say about themselves
  words.ts        Every sentence of section 6, and the notes
store.ts        Holds a value; parts of the screen render only when what they read changes
preferences.ts  What this browser remembers: left and right, which viewer
engine/         The host of the Rust engine. `film.ts` has the decoder for videos
examples.ts, testing.tsx  For tests: files as the engine describes them, and a screen for them
```

**One truth.** `LensState` holds everything a person has set for a file, for every
channel, in the picture or not. It is plain data. The engine's `View` is worked out from
it and not stored. Only what is gone through step by step is not part of it: the player says that,
or whoever makes a video, so that the engine loads the next steps ahead.
Every input becomes a function `LensState → LensState`, or a `Gesture`:
the engine moves its cameras itself, and its report says where they are. They are not part
of the state. When a file returns, `place` gives the engine its cameras back.

**Speed.** Input changes the state at once. The session sends the newest state and stage
to the engine once per frame: the stage first, then the view, then the gestures in their
order. Only a new size of the stage is sent at once, because the browser squeezes the picture
into it until the engine has drawn another. A part of the screen renders again only if what it
reads has changed: a report must not render the panel, and a drag must not render the toolbar.
Sliders, wheel and keys stay responsive while the engine loads, because the engine and the
readers run in workers.

**Opening.** What a file needs is asked for side by side. The code that reads the answer of
`/viewer` comes with the answer. The engine's modules (`engine/modules.ts`) come with the code
of this viewer, and are compiled once per page. The render worker loads its part of the program
before the module is there. `lib/promptPart` mounts the viewer. A `Suspense` would do the same,
but React leaves its fallback on screen for at least 300 ms, which is longer than many files
take. Each part of an object that a data worker reads has an address of its own, with the range
as its query: the browser sends requests for one address one after the other. A file that turns out
to hold labels is asked for again, because they have other coarser levels. The samples that were
looked at have the same address, so they come from the cache of the browser. If the file holds no
labels, the session takes over the looks that have begun, also those that are not over yet, and does
not ask again.

**The canvas** belongs to the engine, which replaces it when the GPU was lost. React
renders an empty box for it and never touches it. Overlays are elements above it that
take their place from `layout.ts` and the newest report. Which slices are on it, and which time
point, is `shown` in the report. The view may be ahead of that, while others load or are drawn.

**The engine** belongs to the stage, not to a file: starting one takes seconds. It opens
one file after the other, and `session/park.ts` keeps it for a minute after its box has left
the page, because the next file often follows. When another file is chosen, the stage is
emptied at once and fills with the first report about that file: until then the canvas is hidden,
because a busy engine has not cleared it yet. The renderer hears of a file only with the first view
of it. Left alone it would show one of its own, while the samples may still have to say whether the
file holds labels. Between two pictures of one file the canvas keeps the first until there is
something to see of the second in every tile, but no longer than a quarter of a second, and the
controls change together with it. A busy engine lets it go later, so then the canvas is hidden until
the report says that it has. A picture that is asked for in the meantime waits.
As soon as a file is open, the viewer makes room for
its panel, or takes it back, and the stage is measured, before React draws the panel. So the
engine never draws a file for a stage of another size. The box stays while Metadata covers it, and
a stage without a size is not sent.

**A video that is saved** is made from pictures that are taken as "Save picture" takes one. Each is drawn on a
canvas of its own: when the GPU process of Chromium ends, the canvases that are there are emptied
some time later, and nothing says so when they are read. They are packed by the processor and not by
the graphics card. That is as fast as the pictures come, is the same on every machine, and goes on
when the GPU process ends. `video/mp4.ts` writes the file, because no browser does. The engine is told
what a video goes through, but not that time plays if there is a volume: that would be shown no finer
than its size allows, and coarser than in a saved picture.

**Parts.** `components/viewer/ViewerFrame`, `ViewerPanel`, `ViewerZoomToolbar` and
`ViewerMetadata` are shared with the other viewers. A control that is missing there and
useful to others is added there or in `components/ui`, not here. `ViewerBoundary` stands around
whichever viewer is open: if that breaks, the row of files, the title and the app stay.

## 10. Tests

- `model/` has unit tests for every rule in this file, named after the rule.
- The files in these tests are described by the engine itself, so that they fail if it shows a
  file in another way than the interface expects.
- `session/` is tested with an engine that only records what it is told.
- Components are tested through roles and names, as a screen reader finds them.
- `pnpm verify:lens --only pictures,life` drives the engine without the interface in real
  browsers: every case of the engine's test kit against its reference picture, on a Mac in Safari's
  engine too, which also has to pack a video, and accidents such as workers that crash or hang, a
  lost GPU, a server that refuses, odd sizes and a page in the background. Videos whose every pixel
  can be computed are gone through there, forwards and backwards.
- `engine/film.test.ts` has a stand-in for the decoder of the browser, and the real module for videos.
- `pnpm verify:lens --only interface` opens the production build of the whole app in a browser,
  with the engine behind it, and uses mouse, keys and fingers. Every picture and number has to be
  that of the file, and so do the pictures of a video. It is where a rule belongs that needs a
  layout, pixels or a focus ring.
  Without `--only`, both are done.
