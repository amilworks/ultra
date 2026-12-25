package tiff

// Notes tell a user what the numbers alone do not.
const (
	// noteMetadata: the description of the file contradicts its pages. All of it was ignored,
	// or the part that is wrong.
	noteMetadata = "metadata:ignored"
	// noteElsewhere: some planes of the picture are in other files.
	noteElsewhere = "planes:elsewhere"
	// noteMissing: the description does not say where some planes are.
	noteMissing = "planes:missing"
	// NotePages: some pages cannot be read, cannot be shown, or are only masks of others, and were
	// left out.
	NotePages = "pages:ignored"
	// noteChannels: an axis of unknown meaning is shown as channels.
	noteChannels = "axis:as-channels"
	// NoteDepth: what the file calls channels is shown as depth. There are more of them than anybody
	// looks at together, and the file says how far they lie apart.
	NoteDepth = "axis:as-depth"
	// notePalette: the numbers are shown, not the colours that a palette gives them, because
	// the picture has several channels, or planes with palettes of their own or without one.
	// Shades of a single colour are the colour of a channel.
	notePalette = "photometric:palette-ignored"
	// noteScale: the file says what its samples stand for, but in a way that is not read, such as
	// a curve or square roots. The samples are shown as they are stored.
	noteScale = "values:calibration-ignored"
	// noteAlpha: the last sample of each pixel, which is its opacity, is left out.
	noteAlpha = "channel:alpha-ignored"
	// NoteDistances: the file gives distances that are not read: on a map, in a unit that is not known,
	// or those of a print.
	NoteDistances = "space:ignored"
	// noteTurned: the picture is meant to be mirrored or turned, and is shown as it is stored.
	noteTurned = "orientation:ignored"
)
