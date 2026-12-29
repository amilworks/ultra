package microscope

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// A CZI file consists of segments. Each begins with its name and with how many bytes it has. One of
// them, the directory, lists all pieces: which part of which plane they are, and where. Only what is
// in front of the samples of a piece says where exactly these begin.
const (
	cziFile      = "ZISRAWFILE"
	cziDirectory = "ZISRAWDIRECTORY"
	cziPiece     = "ZISRAWSUBBLOCK"
	cziMetadata  = "ZISRAWMETADATA"

	segmentBytes = 32 // the name, then how many bytes are reserved, and how many are used
	entryBytes   = 32 // of a piece in the directory, without its axes
	axisBytes    = 20 // of each axis of a piece
	maxAxes      = 32 // There are 26 letters, and no file has more than a dozen.
)

// cziKind is what a pixel consists of.
type cziKind struct {
	number   samples.Number
	channels int64 // three are blue, green and red
}

// cziKinds are the kinds that are read, by their number in the file.
var cziKinds = map[int32]cziKind{
	0: {samples.Uint8, 1}, 1: {samples.Uint16, 1}, 2: {samples.Float32, 1},
	3: {samples.Uint8, 3}, 4: {samples.Uint16, 3}, 8: {samples.Float32, 3},
}

// cziPackings are the ways to pack a piece that are read, by their number in the file.
var cziPackings = map[int32]packing{0: asItIs, 5: zstandard, 6: zstandardBehindHeader}

// cziOtherPackings are the names of those that are not read.
var cziOtherPackings = map[int32]string{1: "JPEG", 2: "LZW", 4: "JPEG XR"}

// cziApart are the axes along which a file has pictures of their own, by the letters that it has for
// them, and what a part of them is called.
var cziApart = [...]struct {
	letter byte
	name   string
}{{'S', "Scene"}, {'V', "View"}, {'R', "Rotation"}, {'I', "Illumination"}, {'H', "Phase"}, {'B', "Block"}}

// cziGroup says to which picture a piece belongs: its place along each of these axes.
type cziGroup [len(cziApart)]int32

// cziEntry is a piece as the directory describes it.
type cziEntry struct {
	at                 int64
	pixel, compression int32
	// area is what the piece covers, in samples of the finest level. It is counted from any point.
	area          area
	width, height int64    // that are stored. In a coarser level there are fewer than the piece covers
	index         [3]int32 // t, c and z
	group         cziGroup
	// order says which of several pieces lies on top. That is the one with the highest number. If it is
	// the same, the one that comes later in the directory does.
	order, listed int32
}

func (entry *cziEntry) isFinest() bool {
	return entry.width == entry.area.width && entry.height == entry.area.height
}

func (parser *parser) czi() ([]*Picture, error) {
	header, err := parser.bytes(0, segmentBytes+80)
	if err != nil {
		return nil, err
	}
	header = header[segmentBytes:]
	if little.Uint32(header[48:]) != 0 {
		return nil, unsupported("a picture in several files")
	}
	entries, err := parser.cziEntries(int64(little.Uint64(header[52:])))
	if err != nil {
		return nil, err
	}
	description, err := parser.cziDescription(int64(little.Uint64(header[60:])))
	if err != nil {
		return nil, err
	}
	// The pieces of a picture stand together, then those of a plane, and those on top come last.
	slices.SortFunc(entries, func(a, b cziEntry) int {
		return cmp.Or(
			slices.Compare(a.group[:], b.group[:]), slices.Compare(a.index[:], b.index[:]),
			cmp.Compare(a.order, b.order), cmp.Compare(a.listed, b.listed),
		)
	})
	var groups [][]cziEntry
	for len(entries) > 0 {
		end := 1
		for end < len(entries) && entries[end].group == entries[0].group {
			end++
		}
		if len(groups) == maxPictures {
			return nil, errPictures
		}
		groups = append(groups, entries[:end])
		entries = entries[end:]
	}
	names := description.names(groups)
	pictures := make([]*Picture, len(groups))
	for i, entries := range groups {
		if pictures[i], err = parser.cziPicture(entries, description); err != nil {
			return nil, err
		}
		pictures[i].Name = names[i]
	}
	return pictures, nil
}

// segment returns where the content of a segment begins, which has to have a name, and how long it is.
func (parser *parser) segment(at int64, name string) (content, bytes int64, err error) {
	header, err := parser.bytes(at, segmentBytes)
	if err != nil {
		return 0, 0, err
	}
	if string(header[:len(name)]) != name {
		return 0, 0, damaged("a part is not where it should be")
	}
	content, bytes = at+segmentBytes, int64(little.Uint64(header[24:]))
	if bytes < 0 || bytes > parser.size-content {
		return 0, 0, damaged("it ends too early")
	}
	return content, bytes, nil
}

// cziEntries reads the directory.
func (parser *parser) cziEntries(at int64) ([]cziEntry, error) {
	if at == 0 {
		return nil, damaged("it was never finished") // The directory is written last.
	}
	at, length, err := parser.segment(at, cziDirectory)
	if err != nil {
		return nil, err
	}
	const inFront = 128
	header, err := parser.bytes(at, min(length, inFront))
	if err != nil {
		return nil, err
	}
	if length <= inFront {
		return nil, damaged("the list of its pieces is too short")
	}
	count := int64(little.Uint32(header))
	if count > maxPieces {
		return nil, errPlanes
	}
	rest, err := parser.bytes(at+inFront, min(length-inFront, count*(entryBytes+maxAxes*axisBytes)))
	if err != nil {
		return nil, err
	}
	if count == 0 || count > int64(len(rest))/entryBytes {
		return nil, damaged("the list of its pieces has a wrong length")
	}
	entries := make([]cziEntry, count)
	for i := range entries {
		if rest, err = entries[i].read(rest); err != nil {
			return nil, err
		}
		entries[i].listed = int32(i)
	}
	return entries, nil
}

// read reads an entry of the directory, and returns what comes behind it.
func (entry *cziEntry) read(raw []byte) (rest []byte, err error) {
	if len(raw) < entryBytes || string(raw[:2]) != "DV" {
		return nil, damaged("a piece is described in an unknown way")
	}
	axes := int64(little.Uint32(raw[28:]))
	if axes > maxAxes || axes > int64(len(raw)-entryBytes)/axisBytes {
		return nil, damaged("the list of its pieces is too short")
	}
	if little.Uint32(raw[14:]) != 0 {
		return nil, unsupported("a picture in several files")
	}
	entry.pixel = int32(little.Uint32(raw[2:]))
	entry.at = int64(little.Uint64(raw[6:]))
	entry.compression = int32(little.Uint32(raw[18:]))
	raw = raw[entryBytes:]
	for range axes {
		if err := entry.readAxis(raw[:axisBytes]); err != nil {
			return nil, err
		}
		raw = raw[axisBytes:]
	}
	if entry.width < 1 || entry.height < 1 || entry.area.width < entry.width || entry.area.height < entry.height {
		return nil, damaged("a piece has a wrong size")
	}
	return raw, nil
}

// readAxis reads where a piece lies along an axis: the letter of the axis, the first sample, how many
// samples of the finest level it covers, and how many are stored.
func (entry *cziEntry) readAxis(raw []byte) error {
	letter, first := raw[0], int32(little.Uint32(raw[4:]))
	size, stored := int64(int32(little.Uint32(raw[8:]))), int64(int32(little.Uint32(raw[16:])))
	if stored == 0 {
		stored = size
	}
	switch letter {
	case 'X':
		entry.area.x, entry.area.width, entry.width = int64(first), size, stored
		return nil
	case 'Y':
		entry.area.y, entry.area.height, entry.height = int64(first), size, stored
		return nil
	case 'M':
		entry.order = first
		return nil
	}
	if size > 1 {
		return unsupported("pieces of several planes")
	}
	for axis, known := range [...]byte{'T', 'C', 'Z'} {
		if letter == known {
			entry.index[axis] = first
			return nil
		}
	}
	for axis, apart := range cziApart {
		if letter == apart.letter {
			entry.group[axis] = first
			return nil
		}
	}
	if first != 0 {
		return unsupported("an axis that nobody knows")
	}
	return nil
}

// cziFrame is what the pieces of a picture have in common.
type cziFrame struct {
	pixel int32
	kind  cziKind
	area  area // that the pieces of the finest level cover together
	// first are the lowest t, c and z of the file, and size how many there are of each. The colours of a
	// pixel do not count.
	first, size [3]int64
}

func (parser *parser) cziPicture(entries []cziEntry, description *cziDescription) (*Picture, error) {
	finest := make([]*cziEntry, 0, len(entries))
	var coarser []*cziEntry
	for i := range entries {
		if entry := &entries[i]; entry.isFinest() {
			finest = append(finest, entry)
		} else {
			coarser = append(coarser, entry)
		}
	}
	if len(finest) == 0 {
		return nil, unsupported("a picture without its finest level")
	}
	frame, err := newCZIFrame(finest)
	if err != nil {
		return nil, err
	}
	colors := frame.kind.channels
	size := [3]int64{frame.size[0], frame.size[1] * colors, frame.size[2]}
	if _, err := parser.count(size, int64(len(entries))*colors); err != nil {
		return nil, err
	}
	level, err := frame.level(finest, 1)
	if err != nil {
		return nil, err
	}
	picture := &Picture{Picture: tiff.Picture{
		Size:    [5]int64{size[0], size[1], size[2], level.height, level.width},
		Number:  frame.kind.number,
		IsColor: colors == 3 && frame.size[1] == 1,
	}, locate: locateInCZI}
	description.describe(&picture.Picture, frame)
	picture.addLevel(level)
	return picture, frame.addCoarser(picture, finest, coarser)
}

// newCZIFrame looks at all pieces of the finest level.
func newCZIFrame(entries []*cziEntry) (*cziFrame, error) {
	kind, isKnown := cziKinds[entries[0].pixel]
	if !isKnown {
		return nil, ErrNumbers
	}
	frame := &cziFrame{pixel: entries[0].pixel, kind: kind, area: entries[0].area}
	first, last := entries[0].index, entries[0].index
	for _, entry := range entries {
		if entry.pixel != frame.pixel {
			return nil, ErrNumbers
		}
		frame.area = frame.area.around(entry.area)
		for axis, index := range entry.index {
			first[axis], last[axis] = min(first[axis], index), max(last[axis], index)
		}
	}
	for axis := range first {
		frame.first[axis] = int64(first[axis])
		frame.size[axis] = int64(last[axis]) - int64(first[axis]) + 1
	}
	return frame, nil
}

// level makes a level of pieces whose samples each stand for several of the finest level. The pieces
// have to stand in the order of their planes.
func (frame *cziFrame) level(entries []*cziEntry, factor int64) (level, error) {
	made := level{width: ceilDivide(frame.area.width, factor), height: ceilDivide(frame.area.height, factor)}
	made.pieces = make([]piece, 0, int64(len(entries))*frame.kind.channels)
	made.ends = make([]int32, 0, frame.size[0]*frame.size[1]*frame.kind.channels*frame.size[2])
	for t := range frame.size[0] {
		for c := range frame.size[1] {
			together := 0 // that are of this time point and channel
			for together < len(entries) && frame.isAt(entries[together], t, c) {
				together++
			}
			for color := range frame.kind.channels {
				rest := entries[:together]
				for z := range frame.size[2] {
					for ; len(rest) > 0 && int64(rest[0].index[2]) == frame.first[2]+z; rest = rest[1:] {
						piece, err := frame.piece(rest[0], factor, color)
						if err != nil {
							return level{}, err
						}
						made.pieces = append(made.pieces, piece)
					}
					made.endPlane()
				}
			}
			entries = entries[together:]
		}
	}
	return made, nil
}

func (frame *cziFrame) isAt(entry *cziEntry, t, c int64) bool {
	return int64(entry.index[0]) == frame.first[0]+t && int64(entry.index[1]) == frame.first[1]+c
}

// piece makes a piece of a level. Its samples are those of one colour, of which red is the last.
func (frame *cziFrame) piece(entry *cziEntry, factor, color int64) (piece, error) {
	packing, isKnown := cziPackings[entry.compression]
	if !isKnown {
		other := fmt.Sprintf("number %d", entry.compression)
		return piece{}, unsupported("packing " + cmp.Or(cziOtherPackings[entry.compression], other))
	}
	sample := frame.kind.number.Bytes()
	pixel := frame.kind.channels * sample
	if !fits(entry.width, entry.height, pixel) {
		return piece{}, unsupported("size")
	}
	return piece{
		area: area{
			x:     floorDivide(entry.area.x-frame.area.x, factor),
			y:     floorDivide(entry.area.y-frame.area.y, factor),
			width: entry.width, height: entry.height,
		},
		at: entry.at, first: (frame.kind.channels - 1 - color) * sample, pixel: pixel, row: entry.width * pixel,
		packing: packing,
	}, nil
}

// locateInCZI finds the samples of a piece. In front of them are a part of a fixed length and metadata
// of any length.
func locateInCZI(source until, piece *piece) (at, bytes int64, err error) {
	const fixed = 256
	header := make([]byte, segmentBytes+16+entryBytes)
	if err := source.readFull(header, piece.at); err != nil {
		return 0, 0, err
	}
	if string(header[:len(cziPiece)]) != cziPiece {
		return 0, 0, damaged("a piece is not where it should be")
	}
	header = header[segmentBytes:]
	metadata, bytes := int64(little.Uint32(header)), int64(little.Uint64(header[8:]))
	axes := int64(little.Uint32(header[16+28:]))
	return piece.at + segmentBytes + max(fixed, 16+entryBytes+axes*axisBytes) + metadata, bytes, nil
}

// floorDivide and ceilDivide divide by a positive number and round down and up.
func floorDivide(number, by int64) int64 {
	if number < 0 {
		return -ceilDivide(-number, by)
	}
	return number / by
}

func ceilDivide(number, by int64) int64 { return (number + by - 1) / by }
