package microscope

import (
	"context"
	"encoding/binary"
	"errors"
)

const (
	// maxRead is how much of a file is read at once.
	maxRead = 1 << 20
	// maxGap is how much is read that nobody wants, if that saves a call.
	maxGap = 16 << 10
)

// errBox means that the caller asked for something that does not exist.
var errBox = errors.New("the box is not in the picture, or the buffer has another size")

// errKept means that the caller's Blocks gave something else than what was put there.
var errKept = errors.New("a kept piece has another size")

// Blocks keeps pieces that have been unpacked, so that the next box need not unpack them again.
type Blocks interface {
	// Get returns the piece that begins at a place of the file. If it is not kept, unpack makes it,
	// which may be called by any goroutine. It has size bytes, and nobody changes them afterwards. As
	// unpack reads from the reader of the picture, that has to stay open until unpack has returned.
	//
	// No memory is taken before unpack is called. So this is the place to refuse a piece that is too
	// large.
	Get(ctx context.Context, at, size int64, unpack func(context.Context) ([]byte, error)) ([]byte, error)
}

// Read fills into with a box of samples, in the order t c z y x, little-endian and without gaps. The box
// is given in samples of the level. Where no piece lies the samples are 0.
//
// If the file does not contain some planes of the box, the error is ErrAbsent. Then the samples of
// these planes are 0, and those of the others have been read.
func (picture *Picture) Read(
	ctx context.Context, level int, first, size [5]int64, into []byte, blocks Blocks,
) error {
	if !picture.hasBox(level, first, size, int64(len(into))) {
		return errBox
	}
	reader := reader{source: until{ctx, picture.source}, picture: picture, blocks: blocks}
	wanted := area{x: first[4], y: first[3], width: size[4], height: size[3]}
	sample := picture.Number.Bytes()
	plane := wanted.width * wanted.height * sample
	isAbsent := false
	for t := range size[0] {
		for c := range size[1] {
			for z := range size[2] {
				target := target{area: wanted, samples: into[:plane], sample: sample}
				into = into[plane:]
				pieces := picture.levels[level].plane(picture.number(first[0]+t, first[1]+c, first[2]+z))
				isAbsent = isAbsent || len(pieces) == 0
				if err := reader.plane(pieces, &target); err != nil {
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
	shape[3], shape[4] = picture.levels[level].height, picture.levels[level].width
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
	source  until
	picture *Picture
	blocks  Blocks
}

// plane reads the wanted part of a plane, piece by piece.
func (reader *reader) plane(pieces []piece, target *target) error {
	if len(pieces) == 0 || pieces[0].area.common(target.area) != target.area {
		clear(target.samples)
	}
	for i := range pieces {
		piece := &pieces[i]
		wanted := piece.area.common(target.area)
		if wanted.width <= 0 || wanted.height <= 0 {
			continue
		}
		at, bytes, err := reader.find(piece)
		if err != nil {
			return err
		}
		if piece.packing == asItIs {
			err = reader.stored(piece, at, bytes, wanted, target)
		} else {
			err = reader.packed(piece, at, bytes, wanted, target)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// find returns where the samples of a piece begin, and how many bytes they take. All of them are in the
// file.
func (reader *reader) find(piece *piece) (at, bytes int64, err error) {
	at, bytes = piece.at, piece.bytes
	if locate := reader.picture.locate; locate != nil {
		if at, bytes, err = locate(reader.source, piece); err != nil {
			return 0, 0, err
		}
	}
	if at < 0 || bytes < 0 || at > reader.picture.fileBytes-bytes {
		return 0, 0, damaged("it ends too early")
	}
	return at, bytes, nil
}

// stored reads a piece that is not packed. A row that is longer than what is read at once is read in
// several parts.
func (reader *reader) stored(piece *piece, at, bytes int64, wanted area, target *target) error {
	if bytes < piece.needed(target.sample) {
		return damaged("a piece is too short")
	}
	part := wanted
	for part.width = (maxRead-target.sample)/piece.pixel + 1; part.x < wanted.right(); part.x += part.width {
		part.width = min(part.width, wanted.right()-part.x)
		if err := reader.rows(piece, at, part, target); err != nil {
			return err
		}
	}
	return nil
}

// rows reads only the parts of rows that are wanted, as many rows at once as is good.
func (reader *reader) rows(piece *piece, at int64, wanted area, target *target) error {
	length := (wanted.width-1)*piece.pixel + target.sample
	atOnce := int64(1)
	if piece.row-length <= maxGap {
		atOnce = max((maxRead-length)/piece.row+1, 1)
	}
	buffer := make([]byte, (min(atOnce, wanted.height)-1)*piece.row+length)
	at += piece.inside(wanted.x, wanted.y)
	for y := int64(0); y < wanted.height; y += atOnce {
		count := min(atOnce, wanted.height-y)
		rows := buffer[:(count-1)*piece.row+length]
		if err := reader.source.readFull(rows, at+y*piece.row); err != nil {
			return err
		}
		target.put(area{wanted.x, wanted.y + y, wanted.width, count}, rows, piece.pixel, piece.row)
	}
	return nil
}

// packed reads a piece that can only be unpacked as a whole.
func (reader *reader) packed(piece *piece, at, bytes int64, wanted area, target *target) error {
	size := piece.size()
	samples, err := reader.blocks.Get(reader.source.ctx, at, size, func(ctx context.Context) ([]byte, error) {
		if bytes < 1 || size/piece.packing.most() > bytes {
			return nil, damaged("a piece is too short")
		}
		// Nothing that can be packed grows by more than that.
		packed := make([]byte, min(bytes, 2*size+maxRead))
		if err := (until{ctx, reader.source.source}).readFull(packed, at); err != nil {
			return nil, err
		}
		return piece.packing.unpack(packed, size)
	})
	if err != nil {
		return err
	}
	if int64(len(samples)) != size {
		return errKept
	}
	target.put(wanted, samples[piece.inside(wanted.x, wanted.y):], piece.pixel, piece.row)
	return nil
}

// target is where the samples of a plane go.
type target struct {
	area    area // of the plane that is wanted
	samples []byte
	sample  int64 // bytes of one
}

// put copies a part of a plane, whose samples lie pixel and row bytes apart.
func (target *target) put(part area, from []byte, pixel, row int64) {
	length := part.width * target.sample
	to := target.area.width * target.sample
	start := (part.y-target.area.y)*to + (part.x-target.area.x)*target.sample
	for y := range part.height {
		pick(target.samples[start+y*to:][:length], from[y*row:], pixel, target.sample)
	}
}

// pick copies a sample from each pixel. The sizes that are common have loops of their own, which are
// several times as fast.
func pick(to, from []byte, pixel, sample int64) {
	switch {
	case pixel == sample:
		copy(to, from)
	case sample == 1:
		for i := range to {
			to[i] = from[int64(i)*pixel]
		}
	case sample == 2:
		for i := 0; i+2 <= len(to); i += 2 {
			binary.LittleEndian.PutUint16(to[i:], binary.LittleEndian.Uint16(from[int64(i/2)*pixel:]))
		}
	default:
		for i := int64(0); i < int64(len(to))/sample; i++ {
			copy(to[i*sample:(i+1)*sample], from[i*pixel:])
		}
	}
}
