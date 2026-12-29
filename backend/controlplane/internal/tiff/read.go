package tiff

import (
	"context"
	"errors"
	"io"
)

// errBox means that the caller asked for something that does not exist.
var errBox = errors.New("the box is not in the picture, or the buffer has another size")

// Blocks keeps strips and tiles that have been unpacked, so that the next box need not unpack
// them again.
type Blocks interface {
	// Get returns the block with a key. If it is not kept, decode makes it, which may be
	// called by any goroutine. It has size bytes, and nobody changes them afterwards. As decode
	// reads from the reader of the picture, that has to stay open until decode has returned.
	Get(ctx context.Context, key BlockKey, size int64, decode func(context.Context) ([]byte, error)) ([]byte, error)
}

// BlockKey names a strip or a tile within its file. It is the same each time the file is
// opened.
type BlockKey struct {
	directory int64 // the place of the page in the file
	index     int64 // in the tables of the page
	// isColored means that a palette has been replaced by its colours. Two pages can share a coarser one,
	// and show its numbers in one of them, and its colours in the other.
	isColored bool
}

// Read fills into with a box of samples, in the order t c z y x, little-endian and without
// gaps. The box is given in samples of the level.
//
// If the file does not contain some planes of the box, the error is ErrAbsent. Then the samples
// of these planes are 0, and those of the others have been read.
func (picture *Picture) Read(
	ctx context.Context, level int, first, size [5]int64, into []byte, blocks Blocks,
) error {
	if picture.file.isOnlyDescribed {
		return unsupported("it was only described")
	}
	if !picture.hasBox(level, first, size, int64(len(into))) {
		return errBox
	}
	reader := reader{parser: newParser(ctx, picture.file, picture.source), blocks: blocks}
	bytes := picture.Number.Bytes()
	row := size[4] * bytes
	plane := size[3] * row
	isAbsent := false
	for t := range size[0] {
		for z := range size[2] {
			for c := int64(0); c < size[1]; {
				group, channel := (first[1]+c)/picture.perPage, (first[1]+c)%picture.perPage
				target := target{
					area:     area{x: first[4], y: first[3], width: size[4], height: size[3]},
					samples:  into[((t*size[1]+c)*size[2]+z)*plane:],
					bytes:    bytes,
					row:      row,
					plane:    size[2] * plane,
					first:    channel,
					channels: min(picture.perPage-channel, size[1]-c),
				}
				c += target.channels
				place, ok := picture.planes.find(first[0]+t, group, first[2]+z)
				if !ok {
					isAbsent = true
					target.fill(target.area, nil)
				} else if err := reader.plane(ctx, &picture.levels[level], place, &target); err != nil {
					return err
				}
			}
		}
	}
	if isAbsent {
		return ErrAbsent
	}
	return nil
}

func (picture *Picture) hasBox(level int, first, size [5]int64, bytes int64) bool {
	if level < 0 || level >= len(picture.levels) {
		return false
	}
	shape := picture.Size
	shape[3], shape[4] = picture.levels[level].shape.height, picture.levels[level].shape.width
	needed := picture.Number.Bytes()
	for axis, length := range shape {
		if first[axis] < 0 || size[axis] < 1 || size[axis] > length-first[axis] {
			return false
		}
		needed *= size[axis]
	}
	return needed == bytes
}

// reader reads the planes of a box. It belongs to one goroutine.
type reader struct {
	parser *parser
	blocks Blocks
	// raw has rows as they are in the file. A box may take a few samples of each row of many
	// planes, so it is used again and again.
	raw []byte
}

// plane reads a part of a plane, which has a place among those that the file contains.
func (reader *reader) plane(ctx context.Context, level *levelPages, place int64, target *target) error {
	source := samplesOf{page: level.pages[0], behind: place * level.behind}
	if level.behind == 0 {
		source.page = level.pages[place]
	}
	if level.child > 0 {
		child, err := reader.parser.child(source.page, level.child-1)
		if err != nil {
			return err
		}
		if child.layout.isMask && !source.page.layout.isMask {
			return damaged("a mask is where the others have this resolution")
		}
		source.page = &child
	}
	layout := source.page.layout
	if err := layout.trouble.err(); err != nil {
		return err
	}
	if layout.shape() != level.shape {
		return damaged("a plane has another size than the others at this resolution")
	}
	if !layout.isPlanar {
		return reader.samples(ctx, source, 0, target)
	}
	for i := range target.channels {
		if err := reader.samples(ctx, source, target.first+i, target.channel(i)); err != nil {
			return err
		}
	}
	return nil
}

// From returns the picture as another reader of the same file gives it. A File can be kept this
// way while the file on the disk is closed and opened again.
func (picture *Picture) From(source io.ReaderAt) *Picture {
	again := *picture
	again.source = source
	return &again
}
