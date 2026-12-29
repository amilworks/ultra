# What a pixel shows

This is the definition of a correct picture. `lens-cpu` implements it directly, in
`f64`, without shortcuts. `lens-gpu` implements it fast. The two are written
separately from this text and compared pixel by pixel, so a change here is a change
to both and to the tests.

A picture is either **exact** or a **preview**. Everything below describes exact
pictures. A preview may use fewer pixels, larger steps, only some of the slices of a slab,
and the GPU's own filter. It is only shown while something moves or loads. Exact says how a
picture was made from the samples of the level it names. It does not say that this level is
the finest one, or that all of its data has arrived: the engine reports both separately.

## Shared rules

**Positions.** An index coordinate `i` is the centre of sample `i`, which covers
`[i - ½, i + ½)`. The *base* grid is level 0. Level `L` places its samples at
`base = scale · index + offset`. Pixel `x` covers `[x, x + 1)`; it is evaluated at its
centre, `x + ½`.

**Size.** With a pixel ratio of `r`, a viewport that begins at `x` and is `width` wide
reaches from device pixel `round(x · r)` to `round((x + width) · r)`, and the same down. So
viewports that touch have no gap between them.

**Edges.** At whole zooms and in straight views, whole rows of pixels lie exactly on the
edge between two samples. Rounding must not decide there. So `ε = 0.0019` of a sample is
added to a position before it is compared with an edge. A position on an edge belongs to
the upper sample. The *nearest sample* of `q` is `floor(q + ½ + ε)`. `ε` is not a fraction
of a power of two on purpose: positions often are, and must not end up on the moved edge.

- `ε` counts in samples of the grid in whose coordinates the position is given.
- A ray is moved by `ε` on the two axes across its main axis, and not along it, when it is
  compared with the sides of the visible box or with the walls between labels. Values are
  read at the position that was not moved.
- Something takes part only if its overlap is longer than `ε`: a slice in a slab, a sample
  in the box, a plane of a ray. Overlaps are measured in samples of the level that is read.
  Weights and lengths are the exact ones.
- The same number, as a part of the way from black to white, keeps rounding from deciding
  between brightnesses: at the threshold of a surface, for the channel that is lit, for the
  matter whose light goes on, and in the output.

**Codes.** Interpolation and projection act on stored codes. The display window comes
after them. Only a threshold in a slice comes first.

**Missing samples.** A sample is missing if it is not a finite number, if its size is
3.4e38 or more (rounded to 32 bits), or if it equals the source's no-data code. For floats
that code is first rounded to the type of the file. A code that a whole-number type cannot
hold exactly is the code of no sample. Whole numbers of 64 bits are compared with it as `f64`.
Samples outside the grid do not exist. When samples are averaged with weights:

1. samples that do not exist are left out;
2. if less than half of the remaining weight is on samples with a value, the result is
   missing. "Half" is 0.499 here, so that rounding does not decide the frequent case of
   exactly one half;
3. otherwise the result is the weighted average of the samples with a value.

**Tone.** `n = clamp((code - zero) / (one - zero), 0, 1)`, then `n^(1/gamma)`, then
`1 - n` if inverted. `zero` and `one` are the window's ends converted to codes, so a
negative slope needs no special case. Both are limited to ±4·10³⁷, so that `1 / (one - zero)` is
a normal 32-bit number. A window whose low end is above its high end is put
in order first, and the channel counts as inverted (or, if it was inverted, no longer). So
gamma always acts from the low end of the window. See `lens_core::tone`.

**Thresholds.** A window without width divides the values in two: `n = 1` for those above it and 0
for all others. In a slice every sample is compared with it before anything else, and what is
averaged, interpolated and projected are the answers, 1 and 0, in a window from 0 to 1. So a pixel
that covers several samples shows which part of them lies above. The average of their codes would
lie on one of the two sides and hide what is on the other. In a volume it is the value at a position
that is compared, as in every other window.

**Colour.** A channel with a colour of its own shows `n` times that colour, which is not
rounded. A channel with a colour map looks `n` up in the map's table of 256 entries, linear
between them. Colours are sRGB code values.

**Mixing.** *Add*: the sum over channels, each component limited to 1. *Maximum*: the
largest of each component. Missing channels take no part. If every channel is missing, a slice
shows the `pending` colour, so that nobody takes the place for a dark sample or for the end of
the data, and a volume shows the background.

**Marks.** In a slice a channel can ask for marks where its window cuts something off. Let `v` be
the value that a pixel shows of it, after averaging, interpolation and projection, and
`p = (v - zero) / (one - zero)`, not limited. Where `p < -10⁻⁵` the pixel is light blue,
`#55bbff`, and where `p > 1 + 10⁻⁵` it is pink, `#ff4488`, whatever the channels together would
show. If several channels ask, one that is above counts before one that is below. A mark tells
where a value lies and not how bright it is: gamma, inversion and the order of the window's ends
change nothing. A value that equals an end is inside. So 255 has no mark in a window that ends
there: the file does not say what its detector could measure. With a threshold nothing is outside. A
colour picture is marked where one of its colours is outside. Labels and volumes have no marks, and
missing samples keep the colours they have.

**Output.** `floor(255 · v + ½ + ε)` for each component, written as exactly `k / 255`.

**Extremes.** The largest or smallest value of a projection is the largest or smallest
**physical** value. If the channel's slope is negative, that is the smallest or largest
code.

**Labels.** A label image is always read at the nearest sample, and never from a level that holds
averages, because the average of labels 2 and 4 is not label 3. Only its first visible channel is
shown. Label 0 is black, and a missing one is like a missing channel. Label `l` has
the colour number `(l - 1) mod 511 + 1` of a table of 511
(`lens_core::color::label_color`). They were chosen so that each can be seen on black, that no two
of them look alike, and that those of numbers up to 8 apart are easily told from each other. There
are no more, because then some would look alike. A negative label counts as the number that has the
same 32 bits. Of a label with 64 bits, the upper and the lower half are combined by exclusive or: one
below 2^32 stays as it is, and what would become 0 counts as label 1. Whether a label is missing is
decided before that, by the number in the file. Window, gamma, colour maps, mixing and slabs do not
apply.

**RGB.** The three channels of an RGB source belong together. It is drawn as three
channels in pure red, green and blue, mixed with *Add*, and a fourth channel is ignored. For a
*photograph*, which has 8 bits, one slice and one time point, the window is the full range. For
all others it can be chosen, because stacks, series and cameras with more bits hold
measurements, and these seldom fill the range. A [video](#videos) was made for a screen, so it
has the full range at first, until somebody chooses another window. The three share the smallest
window that holds those given for them, since with one for each, grey would not stay grey. If no
channel is given, it is the full range of the type (0 to 1 for floats). No other setting for
channels applies.

Slabs of it offer only *Mean*, and volumes *Mean* and *Composite*, in which matter has the colour
of the sample itself. The largest red, green and blue along a ray come from different places and
together are not the colour of anything, and a surface has the pure colour of one channel. So
any other mode is drawn as *Mean*. What is bright is dense, and so is a white background: of a
stack of stained sections *Composite* shows the outside, and *Mean* also what is within.

**Channels without a window.** A channel whose window is not known yet is loaded and takes no
part in the picture.

**Interpolation** is a setting of the slices and another one of the volume.

**Settings.** A setting outside its range is limited to it, and one that is not a number
is the lower end: density 0 to 1000, floor 0 to 0.999, surface, lighting and the ends of the
clip box 0 to 1. Gamma goes from 0.05 to 8, and is 1 if it is not a number. The time and the
focus are limited to the data. A camera whose place, direction or scale is not a finite
number, or whose scale is not above 0, sees nothing: the picture is the background.

**Automatic window.** A channel whose file states no window gets one from its samples, once,
for all its slices, time points and zooms. What decides is in how many places something is, and
not how many samples it has: a hundred cells may have as many as one speck of dust.

1. **Overview.** The reader looks at the coarsest level that has at least 65,536 samples at one
   time point, or at level 0 if none has: at 16 MiB of plain data or nine chunks, whichever is
   more, but at most 64 MiB and 24 chunks. They come from three time points at equal distances,
   the first and the last among them, or from more if so many can be seen as a whole. They are
   spread evenly, are other ones at every time point, and one of them is the chunk in the
   middle. If these are all chunks of the level, it looks at 24 time points in them, or at all
   if there are fewer. In a video there are never more than three, because a decoder has to go
   to each of them. Of more than 524,288 samples, every n-th is taken, and n is odd.
2. **Places.** Each chunk is halved along its longest side until a part has no more than a
   1,024th of all samples that were taken, or 64 if that is more. Such a place is as dark and as
   bright as its samples once a hundredth of them was left out at each end, and at least one,
   because a pixel may be broken. Places touch if they are in the same chunk and share a side, an
   edge or a corner.
3. **No measurements.** The smallest and the largest code of all may stand for a margin that
   somebody filled, or for what was too bright for the camera. One of them does if at least a
   thousandth of the samples have it, if no more others have a code nearby, and if it is far from
   everything else. "Everything else" is the window of the places that show a difference and
   neither have such a code nor touch one that has, without a 64th of them at each end. It also
   holds the codes of all other samples, without a twentieth of them at each end: of a mask only
   those places show a difference where two things touch, and nothing may vanish in its
   background. "Far" is more than twice the width of that window, and "nearby" is at most half of
   that distance. Samples with such a code do not count, nor do the places that have one. If
   fewer than a 32nd of the places are left for the window, they are too few to say that a code
   which more than a twentieth of the samples have is no measurement.

   If none is left, the code may be in single samples everywhere: broken pixels, or holes that were
   filled with one number. It is if every place with a value has it or touches one that has it, if
   fewer than a twentieth of all samples have it, if the codes of the others differ, and if it is far
   from their window with no others nearby, as above. Then only these samples are left out, and the
   places keep the rest. Otherwise every code is a measurement.
4. **The middle** is the median of the other samples. If more than half of them share one code,
   that is a mask or an empty background, and the rest decide.
5. **Things.** Let `w` be how far the darkest and the brightest sample of a place are apart in
   the quietest tenth of the places that show a difference, at most. What is no more than `1.5 w`
   from the middle is noise. There is a thing where a place is farther away than that, and none
   that touches it is farther. Of several that are equally far and touch, the first is the thing.
6. **What is usual.** Glass, tissue or all nuclei together are large areas. Their noise and their
   texture make things, too, often more than there are cells. On each side of the middle, the
   area ends where a twentieth of the samples of the overview lie beyond. Let `a` be how far the
   farther one of these two ends is. Only things that are more than twice as far as the end of
   the area on their side say what is usual: `d` is their median distance, dark or bright, the
   lower one of two, but at least `a`, and `a` if there are none. A window for them darkens the
   areas, though, and a few specks are not worth that. 25 of them are always enough. If there are
   fewer, `d` becomes `a` if they are also fewer than the other things that stand out, or, where
   `a` is more than noise, fewer than `d / 2a`. A thing stands out if a place that touches it is
   less than half as far. The same dust may be in several slices and at every time point. So both
   are counted for each time point among the places that begin in the same slice, and the largest
   number counts.
7. **The ends.** Nothing is too rare up to `r`, the larger one of `2 d` and `2.5 a`. A window for
   more shows the usual things or the areas darker, so it takes more places: one at `r + k d` is
   too rare to count if fewer than `2 k` per cent of the places at the same time point are about
   as far on that side, which is at least four fifths. The window ends on each side at the
   farthest place that is not too rare and touches none that is. Noise is never too rare.
8. **Closer.** Averages hide what is small. So the reader then looks at level 0, in the chunk
   that holds the end that is farther from the middle, unless the overview was at level 0 already
   or that chunk is larger than 16 MiB. If the overview shows no difference at all, it looks at
   two chunks. The middle and the areas stay those of the overview, and noise is what it is at
   level 0, if there is any. The reader has gone to where something is farthest, so the things
   there say what is usual only if the overview has none. The window holds the middle and the ends
   of both looks.

   A code is no measurement at level 0 only if it is far from the other codes of the overview,
   too. The smallest code is on the dark side and the largest on the bright one, also if it is
   the middle itself. The averages of the overview do not say that they were made from such
   samples. If more than one place at level 0, and more than 2 per cent of those with a value,
   have the code and touch no earlier one that has it, it is in so many spots that it may be
   everywhere, like broken pixels. The same is true if the overview has it in single samples
   everywhere, as in step 3: the samples beside these are averages of both. Then nothing of the
   overview counts on the side of the code, and the area there ends in the middle unless the code
   fills places of the overview as well.

   A few spots have only made what lies over them, by the places that the file states for its
   levels. A place of the overview does not count on the side of the code if its end there is a
   sample that covers a part of a place with the code at level 0. If the farthest of these ends
   is at least as far as step 7 alone would end the window of the overview there, others may
   have been made in the same way where nobody has looked closer. Then no place counts that is
   at least four fifths as far. A place of the overview whose smallest or largest sample has the
   code does not count on that side either, nor does any that touches one of all these: it may
   show their light. The others still count.

   An average does not say either that single samples of it were broken. If level 0 has a code in
   single samples everywhere, as in step 3, which the overview does not have in the same way,
   nothing of the overview counts, and the window is that of level 0. This takes more than 27 places
   with a value at level 0. One sample may touch so many, and a small cell has no more.

   If places of the overview are left out because of a few spots, it no longer tells how many
   things say what is usual. Then step 6 counts them at level 0 as well, and takes the larger
   number. What else stands out, and how far things usually are, is still what the overview says,
   if it has any of them.
9. **What many samples have** is not rare, however far it is: a cell may fill half of a picture
   and be a hundred times as far from the background as its noise. So at most a twentieth of
   the samples of the overview lie beyond an end of the window. If there are more, it moves
   out until there are not. Samples that are no measurements do not count here either.

**At a glance.** Nothing can be shown without a window, and on a slow line all of this takes a
second or more. So the reader also answers sooner: it takes the same steps with three chunks in
the overview, and does not look closer at a chunk above 2 MiB. If the server has yet to compute
the overview, which may take it many seconds, a slice across z is on screen long before. Then the
three chunks are some of what is in sight of that slice in level 0, and no others are looked at.
Such a window is shown until the full look is over, which begins when the slices on screen have
arrived. If a full look would need no more chunks, the glance is one, and nothing changes
afterwards. That is so for most pictures with one slice. While the server still unpacks a series,
the glance is content with the time points that are there already. The full look waits for the
others, so the window it finds is the same as always.

Samples without a value do not count. If both ends are the same, the range of all codes takes
their place. In an RGB source the window begins at 0, even if nothing is that dark. There is no
window for labels, for photographs and for data without any difference. A colour that is not black
everywhere has one all the same: it ends at its largest value.

**For what is in sight.** Somebody can ask for a window for what one viewport shows. It takes the
same steps with other samples: those of one time point that cover a part of a box of level 0, from
the level that is drawn and coarser ones. The overview is at the coarsest of these that has at least
65,536 samples in the box, or at the finest if none has, and its chunks are spread over those that
hold a part of it. The closer look is at the level that is drawn. The window is asked for once and
does not follow the picture, or the same sample would have another brightness after every step.

**Where something is.** A look that is final also says it, for the interface, which leaves a slice in
which there is nothing. These are the slices across x, y and z in the middle of all in which two
samples of the overview differ, at the time point that is shown first, or at the nearest one that was
looked at. Where a sample of the overview stands for several slices, it is the one in the middle of
them. And it says what is outside: the median of the samples of the overview at the outer faces of the
data. Those without a value do not count, and if most have none, it says nothing. Where the outside is
bright, a volume hides what is in it. A glance that has found labels names slices as well, because
nobody looks at labels again. They are from what it has seen of level 0.

**Numbers of objects.** A file may hold labels and not say so: the cells that a program has found,
or the parts of a brain. So a look also says whether the samples look like labels, if there is a
single channel. That changes nothing in the picture. The interface decides what follows from it,
because labels have other coarser levels, and the document has to be asked for with them.

Only samples of level 0 count, in whole chunks, and each slice by itself: the average of two numbers
is that of a third object. Where two samples beside each other differ, there is a *border*. The
*ground* is the number that most samples have. The samples look like labels if all of this holds:

1. They are whole numbers, and none is below zero.
2. For each border there are at most 0.04 samples that differ from all four beside them. An object
   is many samples with one number, and a picture has noise.
3. At least half of the borders lie between numbers that have another one between them, which was
   seen as well. Where an object ends any other one may begin, while brightness rises and falls step
   by step. A border between the ground and the number next to it does not count: some object has
   that number, and it may be the largest one.
4. In a slice, a number has at most 8 parts on average, without the ground. Samples with one number
   that touch are one part, also at a corner. A number stands for one object, while each level of a
   picture that has only a few of them is in many places.
5. At most 0.3 of the borders have another one in the same line, eight samples before. If there are
   100 upright ones, or 100 that lie, it is also enough if at most 0.2 of these do. Objects are
   bent, but where all of them lie along an axis, such as bacteria in a channel, only their ends
   are. What a program has drawn has straight edges, and so has a picture with noise that was
   enlarged by repeating its samples.

Fewer than 100 borders that count do not say anything. So a file with two numbers never looks like
labels: it is black and white. If a few small cells lie in a large field, one chunk may show too
little. A glance then leaves it open. The full look goes on to as many as six chunks of level 0 in
which most begins or ends, none of them above 2 MiB: at first to one, which is enough for nearly
every picture, and then to the others. In a volume, a place of the overview may be many slices deep
and such a chunk only a few, so it is the one with the brightest sample of the place. If all of them
are not enough either, the answer is no.

The limits lie between what was measured in 3,700 tiles of 512 × 512 samples from pictures, some of
them reduced to a few levels, and in masks of cells and organs. Each condition keeps out pictures
that all the others would let pass, and those are in the last column:

| | Limit | Masks | Pictures |
|---|---|---|---|
| 2. Samples that are alone, for each border | at most 0.04 | mostly up to 0.024 | 0.062 or more |
| 3. Borders between numbers with another one between them | at least 0.5 | 0.70 or more, and 0.56 where they are numbered row by row | up to 0.06, and stripes 0.33 |
| 4. Parts of a number | at most 8 | up to 5.5 | 20 or more, and stripes 10.5 |
| 5. Borders in a straight line | at most 0.3 | up to 0.21, and 0.28 where they were enlarged four times | 0.34 or more |
| 5. The same in the direction that has fewer | at most 0.2 | up to 0.14 where all lie along an axis | 0.32 or more, and less than 0.1 in flat layers |

When in doubt the answer is no. These masks are not found:

- A number stands for a kind of thing that is in many places, such as the nuclei of all cells.
- Each number lies only within the one before it, such as a tumour in an organ, or a few objects lie
  side by side in the order of their numbers, such as two chambers of a heart with the wall between
  them in the middle.
- The parts are a thin ribbon in coarse samples, such as those of the cortex with samples of 3 mm.
  Then 0.05 to 0.07 of them are alone.
- The objects are boxes, or cells with straight walls in rows, such as those of a root.
- Fibres cross each other in many places.
- Often those that were enlarged four times or more.

The other way round, nothing in the samples tells flat areas, each with a grey of its own, from a
mask: those of a map, of a drawing, or of layers without any noise. 27 of the tiles were taken for
masks, 20 of them from a single picture that was reduced to a few greys. The same happens to a
picture of single bright samples that was enlarged by repeating them, and to some pictures with
noise that were enlarged like this and then turned. So the interface does not rely on the samples
alone. The name of the file has to say it as well, or somebody has to.

**Histogram.** It counts the samples of the full overview, in equal bins of physical values. A
value on the edge between two bins belongs to the upper one, and the largest to the last.

**Data that is not there.** Where a brick of the level has not arrived, or cannot, the
next coarser level that is there takes its place. Where there is none, a slice shows the
`pending` colour and a ray passes through as if every sample were missing. The colours of an
RGB source are there or missing together: sharp red over coarse green and blue would be colours
that the file does not have.

In a slice, and in a volume drawn as matter or as a surface, a hole in one channel hides the others.
So there a channel takes part from the moment in which it can be drawn without one, not counting
bricks that are themselves broken. Then it stays, even if a movement uncovers a hole, until nothing
of it in sight is there at any level. Each viewport goes by what it has itself, and does not wait for a
channel that it has nothing of once something has failed. The channel keeps its share of the memory, so
that the level of the others does not change when it comes and goes. If no channel takes part, all of
them are drawn with their holes, and that stays so once there is a place where none of them has one. In
a maximum or a mean every channel is looked at by itself. A hole hides nothing there, so all of them
take part from their first brick on. A picture that lacks any of this is never reported as complete.

## A slice

Let `p` be the base position under the pixel centre. The two in-plane axes are treated
separately and in the same way; the third is the *normal*. Where a pixel is a whole number of
samples wide, or a sample a whole number of pixels, the picture is moved by at most half a
pixel, or half a sample, so that their edges meet (`PlaneCamera::frame`). At 100 % every
pixel then shows exactly one sample.

1. **Outside.** If `p + ε` is outside `[-½, N - ½)` on an in-plane axis, the pixel is the
   background. `N` is the size of level 0.

2. **Slices.** The *focus slice* is the base slice nearest to the view's focus. How many slices
   are shown as one is a setting for each of the three directions.
   - One slice: the sample of level `L` that covers the centre of the focus slice. The outer
     edge of the last sample belongs to it.
   - A slab of `s > 1` slices starts at `first = focus - floor((s - 1) / 2)` and covers
     the base interval `[first - ½, first + s - ½)`, cut to the grid. It consists of every
     sample of level `L` whose own interval overlaps this one by more than `ε`.

3. **In-plane filter.** Let `q` be `p` in level `L` coordinates, limited to the extent
   `[-½, N_L - ½]` of that level's samples, and `w` the width of a pixel in samples of
   level `L`, for one axis.
   - *Nearest* interpolation and `w ≤ 1 + ε`, and labels at any `w`: the nearest sample of
     `q`, limited to the grid.
   - Otherwise: the average over the box `[q - W/2, q + W/2)` with `W = max(w, 1)`. The
     weight of a sample is the length of its interval inside the box.

   With `W = 1` this is linear interpolation. With `W > 1` it is the exact area average.
   The two meet at 100 % without a jump. The weight of a sample in the plane is the
   product of its weights on the two axes.

4. **Projection.** Step 3 gives one value per slice of the slab. *Maximum* and *Minimum*
   take the extreme, *Mean* averages with the overlap lengths from step 2 as weights.
   Slices without a value are left out; if none has one, the result is missing.

5. Tone, colour, mixing, marks, output.

Values are never interpolated between slices. A slice view shows slices that exist.

**Level.** A level is fine enough if on both in-plane axes its samples are at most one device
pixel wide, or as fine as those of level 0. The engine shows the coarsest one of these that
keeps every slice, as long as a pixel is at most four of its samples wide on both axes.
Otherwise it shows the coarsest one that is fine enough. A level that has no sample at the focus
slice, or at one of the slices of a slab, as in a cropped pyramid, is not used for it. Lengths that
differ by up to 1 % count as equal here, because factors of levels are often not exact.

If the server would have to compute this level from a stack, and there is less of level 0 to load,
the engine shows level 0, here too as long as a pixel is at most four of its samples wide. What
there is to load is counted for the size of the viewport, on average over all places, so that the
level stays the same while somebody drags the slice. But the server computes boxes that hold many
slices. So the engine does show that level if it is there already and level 0 is not, and to
somebody who goes from slice to slice before level 0 can be there. Both are fine enough, and only
their averages differ.

If a channel is compared with a threshold, the engine shows the finest level of which a pixel is at
most four samples wide on both axes: the samples of the others are averages, which lie on one side
of the threshold although their parts are on both. Only what does not fit into its memory comes from
a coarser one.

On a phone, slices beside other pictures may be coarser than all of this. Together they then need no
more of the file than pictures may take in GPU memory (160 MiB, after an accident less), as far as
it has coarser levels. The report says so (`saving`), and with `sliceDetail: "full"` in the view
they are not. A single slice never is.

## A volume

Let `q(t) = o + t · d` be a ray in coordinates of level `L`, `A` the matrix that carries
index differences of level `L` to world coordinates, and `Δs₀` the finest sample distance
of level 0 in world units.

1. **Box.** The clip box from `c₀` to `c₁` is rounded to whole base slices, at least one per
   axis: from `first = min(floor(c₀ N + ½), N - 1)` to `last = max(floor(c₁ N + ½) - 1,
   first)`, which is the interval `[first - ½, last + ½)`. The *samples in the box* are, on
   each axis, those of level `L` whose interval overlaps it by more than `ε`, and at least the
   nearest one. **No other sample is ever read.** An index beyond them is replaced by the
   nearest one in the box. So nothing that was cut away shines through, and the outermost
   samples go on to the edge of the data.

2. **Segment.** The visible part of the ray is inside the box and, in a perspective view,
   in front of the eye (`t ≥ 0`). It enters the box through the side that it crosses last. If
   it crosses two at once, x comes before y and y before z. A ray whose eye is inside the box
   enters through none.

3. **Planes.** The *main axis* `a` is x; y takes its place if `|d_y| > 1.001 · |d_x|`, and
   then z takes the place of that one if `|d_z|` is more than 1.001 times as large. The ray
   is evaluated where it crosses the planes `q_a = k · h` for integers `k`, with `h = ½`,
   and `h = 1` for *Mean*. That is every layer of samples, and the middle between layers.

   A plane stands for the cell `[k·h - h/2, k·h + h/2]` along `a`. It counts if this cell
   overlaps the visible segment by more than `ε`. Its *length* `ℓ` is that overlap in world
   units, `overlap · |A d| / |d_a|`. The position on the plane is used even if it lies just
   outside the segment. A ray on which no plane counts is background, also at a cut.

   The positions belong to the data. They do not depend on where the ray enters, on bricks
   or on what was skipped. The lengths add up to the length of the segment, so uniform
   matter has the same opacity at every level and step.

4. **Value.** *Linear*: the trilinear average of the 8 samples around the position.
   *Nearest*: the nearest sample. On axis `a` the coordinate is exactly `k · h`.

5. **Mode.** `n_c` is the brightness of channel `c` (tone applied to the value).
   The *slice colour* of a position is what a slice view shows there: tone, colour and
   mixing of all visible channels.

   - **Maximum.** Per channel the largest value on the rays of the pixel, then tone, colour
     and mixing. An inverted projection is therefore the inverted picture of the same maximum.
     Unlit.

   - **Mean.** Per channel the average code on the rays of the pixel, weighted with `ℓ`, then
     tone, colour and mixing. Positions without a value are left out. Unlit. Looking straight
     along an axis it is the exact average of the samples.

   - **Composite.** From front to back. At each position let `n` be the largest `n_c`. A
     position where every channel is missing is transparent.
     The extinction is `τ = density · clamp((n - floor) / (1 - floor), 0, 1)` and the
     opacity `α = 1 - exp(-τ · ℓ / Δs₀)`. The colour is the slice colour times the light.
     It is added as `C += (1 - A) α · colour`, `A += (1 - A) α`. The ray ends when
     `A > 0.995`. The result is `C + (1 - A) · background`.

   - **Surface.** The first plane at which any `n_c` reaches the threshold, which is when
     `n_c ≥ threshold - ε`.
     - If that is the first plane of the ray, the ray starts inside the object, at a
       cut or at the edge of the data. The result is the slice colour, unlit.
     - Otherwise the crossing is refined by five bisections between it and the plane
       before; it is the end that reaches the threshold. The result is `table_c(1)` times
       the light of that channel. If several channels cross in the same step, the nearest
       refined crossing wins, then the first channel in the list.
     - A ray without a crossing is background.

6. **Cut faces.** If `cut_faces` is on, the mode is Composite and the ray enters the
   visible box through a clip plane that lies inside the data, the result is the slice
   colour of the entry point, unlit and opaque. The entry point is first moved along the
   clip axis to the centre of a sample, so that the face shows a slice that exists: of the
   samples in the box, the one nearest to the first base slice inside the cut. If no channel
   has a value there, the ray goes on as if there were no face.

7. **Light.** `1 - 0.7 · s · w · (1 - |g · v|)`, with `s` the lighting strength, `v` the
   direction of the ray and `g` the direction of the gradient, both of length 1 in world
   space.

   - The gradient is that of the channel with the largest `n_c`. A later channel in the list
     has to be brighter by more than `ε` to take the place of an earlier one.
   - It uses central differences: half the difference of the values, as in step 4, one sample
     of level `L` to each side of the position on each axis. The step is not shortened at the
     edge of the data, where the outermost samples go on. A neighbour without a value counts as
     the code of brightness 0, as if nothing were there. The inverse transpose of `A` carries
     the gradient to world space.
   - `w = m² / (m² + 0.01²)`, with `m` the length of the world gradient times the window's
     gain times `Δs₀`: the change of brightness over the finest sample distance. Where the
     data is flat the light is therefore 1, instead of the direction of its noise.
   - Light changes no faster than the samples do, and it takes more time than everything else.
     So in Composite, a plane in the middle between two layers has the light of the plane
     before it, if that one counts and is clearly above the floor (`n > floor + ε`). Otherwise
     it has its own.

   It applies to Composite and Surface only.

8. **Several rays.** With one ray per pixel, objects between two rays disappear. Let `w` be
   the width of a pixel (in a perspective view: at the centre of the view), divided by the
   finest sample distance of level `L`. A pixel has `n × n` rays, `n` the smallest whole
   number not below `w - ε`, from 1 to 8. They start at `((i + ½)/n, (j + ½)/n)` in the
   pixel. *Maximum* takes the largest value over all of them, *Mean* the average over all
   their planes, and only then come tone and colour. So a bright speck keeps its brightness
   however small the picture is. For Composite and Surface the pixel is the average of the
   rays' results, background included.

**Labels in a volume.** A label volume is made of solid boxes. One ray per pixel, through its
centre. The pixel shows the first sample with a non-zero label whose box the ray passes
through inside the visible box, found by walking from box to box, so that nothing is
stepped over. A box counts if the ray, moved as described under *Edges*, stays in it for
more than `ε/2` along the main axis. It has the label's own colour. If the ray starts in that box, the pixel is
unlit. A ray starts in the first box that counts. Otherwise the pixel has the light of the
trilinearly interpolated indicator "has this label", with a gain of 1, at the point where the
ray enters the box. The outermost samples in the visible box stand for everything beyond
them. The volume mode, window and density do not apply.

**Level.** One level per picture: the coarsest that is fine enough on all three axes, in the
sense of a slice, or with *full detail* the finest; and in both cases the finest that fits
into memory if that one does not. A coarser level holds averages in most files, and the largest average
is smaller than the largest sample. So the engine reports the level, how it was made and
whether memory was the limit, and the interface says so next to the picture.

A brick with a single value takes no memory. If most of them are like that, a finer level fits than
the size of the volume says. The engine finds out with what it knows of the coarser level and with
a few blocks of the finer one, as long as the finer one has at most eight times as many bricks as
there is room for, and at most 8,192 in all channels. It shows that one if three quarters of the
memory are enough for what it expects, and goes back only if all of it is not enough for what has
arrived. It is still one level, and all of it is loaded: what looks empty from afar may hold
something small. While time plays, a volume stays at the level that its size allows.

If the levels of a file are more than a factor of 2 apart, the coarser one cannot tell that a volume
is full. Then these few blocks are loaded for nothing.

## Around the pictures

A viewport has its own background, which also fills it while there is no picture. Between
viewports the stage has another one. Lines lie over the pictures and never change them: in a
slice where the other slices on the stage are, with a gap around the point that they share,
and in a volume the outline of each slice. A scale bar has a round length and takes at most
160 logical pixels and a fifth of the viewport. In a perspective view there is none, because no
length is right.

## Videos

A decoder gives a brightness `Y` for each pixel and two differences of colour, `Cb` and `Cr`, mostly
for every other pixel only. What the browser would draw of them differs from one browser and one
graphics card to the next, by up to a few of 255. So the engine takes the samples of the decoder,
and computes the colours by this rule. `r` and `b` are how much red and
blue are of the brightness ([`wire.md`](wire.md), `ultra.video`), and `g = 1 - r - b`.

- **Between samples.** Where two pixels in a row share a colour, it lies on the first of them, and the
  second has the average of its own and the next one. Where two rows share one, it lies in the middle
  between them, so either has 3/4 of its own and 1/4 of the nearest other one. Beyond the edge the last
  one goes on. MPEG-2, H.264 and HEVC mean this if a file says nothing, and nearly all say nothing.
- **Range.** With `full` brightness goes from 0 to 255, else from 16 to 235, and a colour from 16 to
  240. No colour is 128 in both cases. What lies outside is cut off at the end only. Some decoders
  change the range while they decode, and say so of every picture: what the decoder says counts, and
  `full` only if it says nothing. Such samples were rounded once more, which moves a colour by a few of
  255. All others are the same everywhere.
- **Colours.** With `y`, `u` and `v` on a scale where white is 1 and a colour goes from -½ to ½:
  `R = y + 2(1-r)·v`, `B = y + 2(1-b)·u`, `G = y - 2b(1-b)/g·u - 2r(1-r)/g·v`.
- **Coarser levels** are averages over blocks, as below, but of the colours as this rule gives them,
  before anything is rounded or cut off. The reader averages brightness and colour first and computes
  one colour for each block, which is the same and takes a tenth of the time. It differs from an average
  of the samples of level 0 only where a colour lies outside of what can be shown.
- **Rounding.** Once, at the end, `floor(x + ½)`, with factors of 16 binary places.
- A picture is turned after its colours were computed and before it is averaged.

The numbers of a pixel are what this rule makes, and not what the camera has measured: a video keeps
only an approximation of that.

## Coarser levels that we write

Levels in a file are used as they are. When the server computes levels ([`wire.md`](wire.md),
section 3):

- From one level to the next, an axis is halved if its sample distance is at most 1.5 times
  the finest one of the level. Thick-slice CT thus keeps all its slices until x and y have
  caught up. A size is halved upwards, so 5 samples become 3.
- Every sample is computed from **level 0**, over the block of base samples it covers, with
  the rule for missing samples above. A block at the end of an axis averages the samples it
  has. Integers are rounded once, `floor(x + ½)`. Those of 64 bits are averaged as
  floating-point numbers of 64 bits, so above 2^53 an average is right in its first 15 digits
  only.
- A label is the most frequent one in the block, the smallest of them on a tie. Missing ones
  do not count, and if less than half of the block has a label, the result is missing.

## Tolerances

| Comparison | Allowed difference |
|---|---|
| Label slices, and nearest sampling in a window 255 codes wide | none |
| Slices, any other setting | 1 of 255 |
| Volume, Maximum and Mean | 1 of 255 for 99.9 % of the pixels |
| Volume, Composite, Surface and labels | 2 of 255 for 99.9 % of the pixels |

The mean difference over the whole picture stays below 0.05 of 255 in every row.

The remaining 0.1 % are rays that graze an edge of the data, a cell or a surface within
rounding error, where one side samples once more than the other. A share of pixels cannot
tell such a ray from a mistake. So the tests of `lens-gpu` allow a larger difference only
where the reference itself makes it when its camera moves by 1/1024 of a sample.
