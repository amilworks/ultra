package video

import (
	"encoding/binary"
	"math"
)

// AVI is described in the AVI RIFF File Reference of Microsoft, and what files of more than 1 GiB need in
// the OpenDML AVI File Format Extensions of Matrox.

// chunk is a part of a file. The name of a list is that of its content.
type chunk struct {
	name         string
	isList       bool
	offset, size int64
	// isCut means that the file ends before it does.
	isCut bool
}

func (in *input) eachIn(list chunk, visit func(chunk) error) error {
	return in.eachChunk(list.offset, list.offset+list.size, visit)
}

// eachChunk walks through the chunks of a part of the file. A chunk that goes on after the end is cut off.
func (in *input) eachChunk(from, end int64, visit func(chunk) error) error {
	for from+8 <= end {
		start, err := in.at(from, min(12, end-from))
		if err != nil {
			return err
		}
		found := chunk{name: string(start[:4]), offset: from + 8, size: int64(binary.LittleEndian.Uint32(start[4:]))}
		if left := end - found.offset; found.size > left {
			found.size, found.isCut = left, true
		}
		from = found.offset + found.size + found.size%2
		if (found.name == "LIST" || found.name == "RIFF") && len(start) == 12 && found.size >= 4 {
			found = chunk{string(start[8:]), true, found.offset + 4, found.size - 4, found.isCut}
		}
		if err := visit(found); err != nil {
			return err
		}
	}
	return nil
}

// tape is what was read of an AVI file so far.
type tape struct {
	in      *input
	streams int
	// number is that of the stream with the pictures, or -1.
	number        int
	header, about []byte
	parts         []byte
	hasSound      bool
	// movies are the lists with the pictures. index is the old one, which is for the first of them.
	movies []chunk
	index  chunk
	frames []Frame
}

func openAVI(in *input) (*File, error) {
	tape := &tape{in: in, number: -1}
	if err := in.eachChunk(0, in.size, func(file chunk) error {
		if !file.isList {
			return nil
		}
		return in.eachIn(file, tape.visit)
	}); err != nil {
		return nil, err
	}
	switch {
	case tape.number < 0:
		return nil, unsupported("a file without pictures")
	case len(tape.header) < 32 || len(tape.about) < 40:
		return nil, damaged("nothing says how it is coded")
	case len(tape.movies) == 0:
		return nil, damaged("it has no pictures")
	}
	file := &File{HasSound: tape.hasSound, Aspect: [2]int64{1, 1}, Colour: Colour{Bits: 8}}
	// A picture lasts so many units, of which a second has Scale.
	lasts := int64(binary.LittleEndian.Uint32(tape.header[20:]))
	file.Scale = int64(binary.LittleEndian.Uint32(tape.header[24:]))
	if lasts < 1 || file.Scale < 1 {
		return nil, damaged("nothing says when its pictures are shown")
	}
	var err error
	if file.Stills, err = tape.stills(); err != nil {
		return nil, err
	}
	height := int64(int32(binary.LittleEndian.Uint32(tape.about[8:])))
	file.Width, file.Height = int64(binary.LittleEndian.Uint32(tape.about[4:])), max(height, -height)
	if file.Width > maxEdge || file.Height > maxEdge {
		return nil, unsupported("such large pictures")
	}
	if err := tape.list(); err != nil {
		return nil, err
	}
	samples := make([]sample, len(tape.frames))
	for i, frame := range tape.frames {
		frame.IsKey = true
		samples[i] = sample{Frame: frame, shown: int64(i) * lasts, lasts: lasts}
	}
	return file, file.arrange(samples, nil)
}

func (tape *tape) visit(found chunk) error {
	switch {
	case found.isList && found.name == "hdrl":
		return tape.in.eachIn(found, func(inner chunk) error {
			if !inner.isList || inner.name != "strl" {
				return nil
			}
			return tape.stream(inner)
		})
	case found.isList && found.name == "movi":
		if len(tape.movies) == maxMovies {
			return damaged("too many parts")
		}
		tape.movies = append(tape.movies, found)
	case found.name == "idx1" && tape.index.size == 0:
		tape.index = found
	}
	return nil
}

const (
	maxMovies = 1 << 12
	// maxAboutBytes is more than a palette and an index of indexes need.
	maxAboutBytes = 1 << 20
)

func (tape *tape) stream(list chunk) error {
	number := tape.streams
	tape.streams++
	return tape.in.eachIn(list, func(found chunk) error {
		if found.size > maxAboutBytes {
			return damaged("its head is too large")
		}
		if found.name != "strh" && (number != tape.number || found.name != "strf" && found.name != "indx") {
			return nil
		}
		content, err := tape.in.copied(found.offset, found.size)
		if err != nil {
			return err
		}
		switch {
		case found.name == "strf":
			tape.about = content
		case found.name == "indx":
			tape.parts = content
		case len(content) >= 4 && string(content[:4]) == "auds":
			tape.hasSound = true
		case len(content) >= 4 && string(content[:4]) == "vids" && tape.number < 0:
			tape.number, tape.header = number, content
		}
		return nil
	})
}

// stills reads how the pictures are stored.
func (tape *tape) stills() (*Stills, error) {
	about := tape.about
	bits, kind := int(binary.LittleEndian.Uint16(about[14:])), string(about[16:20])
	stills := &Stills{Bits: bits, IsUpsideDown: int32(binary.LittleEndian.Uint32(about[8:])) > 0, order: [3]int{2, 1, 0}}
	switch kind {
	case "\x00\x00\x00\x00", "DIB ", "RGB ", "RAW ":
		switch bits {
		case 8:
			stills.order = [3]int{}
			size := int64(binary.LittleEndian.Uint32(about))
			count := int64(binary.LittleEndian.Uint32(about[32:]))
			if count == 0 || count > 256 {
				count = 256
			}
			if size < 40 || size > int64(len(about)) {
				return nil, damaged("nothing says how it is coded")
			}
			colours := about[size:]
			colours = colours[:min(4*count, int64(len(colours))/4*4)]
			stills.setPalette(colours)
		case 24, 32:
		default:
			return nil, unsupported("pixels of so many bits")
		}
	case "Y800", "Y8  ", "GREY":
		*stills = Stills{Bits: 8}
	case "MJPG", "mjpg", "JPEG", "jpeg", "png ", "PNG ", "PNG1", "MPNG":
		*stills = Stills{IsPacked: true}
	default:
		return nil, unsupported("pictures of the kind " + printable(kind))
	}
	return stills, nil
}

// list finds the pictures: in the index of a large file, in the old index, or by looking at everything.
func (tape *tape) list() error {
	for _, look := range []func() error{tape.listParts, tape.listOld} {
		tape.frames = nil
		if err := look(); err != nil && !isDamaged(err) {
			return err
		} else if err == nil && len(tape.frames) > 0 {
			return nil
		}
	}
	tape.frames = nil
	for _, movie := range tape.movies {
		if err := tape.in.eachIn(movie, func(found chunk) error {
			if !found.isList {
				return tape.walk(found)
			}
			// Such a list has what is to be read together, and no lists of its own.
			return tape.in.eachIn(found, tape.walk)
		}); err != nil {
			return err
		}
	}
	return nil
}

// walk takes a chunk between the pictures. If a recording was cut short, its last picture is left out.
func (tape *tape) walk(found chunk) error {
	if found.isList || found.isCut && len(tape.frames) > 0 {
		return nil
	}
	return tape.add(found.name, found.offset, found.size)
}

// add takes a chunk if it is a picture of the stream.
func (tape *tape) add(name string, offset, size int64) error {
	if tape.streamOf(name) != tape.number {
		return nil
	}
	switch name[2:] {
	case "pc":
		return unsupported("a palette that changes")
	case "db", "dc":
	default:
		return nil
	}
	if len(tape.frames) == maxFrames {
		return unsupported("so many pictures")
	}
	frame := Frame{}
	if err := frame.put(offset, size, tape.in.size); err != nil {
		return err
	}
	tape.frames = append(tape.frames, frame)
	return nil
}

// streamOf reads the number at the beginning of a name, or -1.
func (tape *tape) streamOf(name string) int {
	if len(name) != 4 || name[0] < '0' || name[0] > '9' || name[1] < '0' || name[1] > '9' {
		return -1
	}
	return int(name[0]-'0')*10 + int(name[1]-'0')
}

// listOld reads the index that every AVI file may have. Its places are counted from the list with the
// pictures, but some programs count from the beginning of the file.
func (tape *tape) listOld() error {
	if len(tape.movies) != 1 || tape.index.size < 16 || tape.index.size > maxIndexBytes {
		return nil
	}
	rows, err := tape.in.copied(tape.index.offset, tape.index.size/16*16)
	if err != nil {
		return err
	}
	base := int64(-1)
	for ; len(rows) > 0; rows = rows[16:] {
		name, offset := string(rows[:4]), int64(binary.LittleEndian.Uint32(rows[8:]))
		size := int64(binary.LittleEndian.Uint32(rows[12:]))
		if tape.streamOf(name) != tape.number {
			continue
		}
		if base < 0 {
			if base, err = tape.baseFor(name, offset); err != nil {
				return err
			}
		}
		if err := tape.add(name, base+offset+8, size); err != nil {
			return err
		}
	}
	return nil
}

func (tape *tape) baseFor(name string, offset int64) (int64, error) {
	for _, base := range []int64{tape.movies[0].offset - 4, 0} {
		if base+offset+8 > tape.in.size {
			continue
		}
		start, err := tape.in.at(base+offset, 4)
		if err != nil {
			return 0, err
		}
		if string(start) == name {
			return base, nil
		}
	}
	return 0, damaged("its index leads nowhere")
}

// listParts reads the index of indexes that large files have.
func (tape *tape) listParts() error {
	parts := tape.parts
	const header, isOfIndexes = 24, 0
	if len(parts) < header || parts[3] != isOfIndexes {
		return nil
	}
	count := min(int64(binary.LittleEndian.Uint32(parts[4:])), int64(len(parts)-header)/16)
	// All parts together are bounded, because many rows may name the same one.
	left := int64(maxIndexBytes)
	for i := range count {
		row := parts[header+16*i:]
		offset, size := binary.LittleEndian.Uint64(row), int64(binary.LittleEndian.Uint32(row[8:]))
		if left -= size; offset > math.MaxInt64/2 || left < 0 {
			return damaged("its index")
		}
		if size == 0 {
			continue
		}
		if err := tape.listPart(int64(offset), size); err != nil {
			return err
		}
	}
	return nil
}

func (tape *tape) listPart(offset, size int64) error {
	const header = 8 + 24
	content, err := tape.in.copied(offset, min(size, tape.in.size-min(offset, tape.in.size)))
	if err != nil {
		return err
	}
	const isOfChunks = 1
	if len(content) < header || content[8+3] != isOfChunks || binary.LittleEndian.Uint16(content[8:]) != 2 {
		return damaged("its index")
	}
	name, base := string(content[16:20]), binary.LittleEndian.Uint64(content[20:])
	count := int64(binary.LittleEndian.Uint32(content[12:]))
	if base > math.MaxInt64/2 || count > int64(len(content)-header)/8 {
		return damaged("its index")
	}
	for i := range count {
		row := content[header+8*i:]
		// The highest bit says that a picture needs others, which stills never do.
		size := int64(binary.LittleEndian.Uint32(row[4:]) & math.MaxInt32)
		if err := tape.add(name, int64(base)+int64(binary.LittleEndian.Uint32(row)), size); err != nil {
			return err
		}
	}
	return nil
}
