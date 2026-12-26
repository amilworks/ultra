package hdf5

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"slices"
)

const (
	// maxRead is how much of a file is read at once.
	maxRead = 1 << 20
	// maxGap is how much is read that nobody wants, if that saves a call.
	maxGap = 16 << 10
)

// errBox means that the caller asked for something that does not exist.
var errBox = errors.New("the box is not in the data set, or the buffer has another size")

// errKept means that the caller's Blocks gave something else than what was put there.
var errKept = errors.New("a kept piece has another size")

// Blocks keeps pieces that have been unpacked, so that the next box need not unpack them again.
type Blocks interface {
	// Get returns the piece that begins at a place of the file. If it is not kept, unpack makes it,
	// which may be called by any goroutine. It has size bytes, and nobody changes them afterwards. As
	// unpack reads from the reader of the file, that has to stay open until unpack has returned.
	//
	// No memory is taken before unpack is called. So this is the place to refuse a piece that is too
	// large.
	Get(ctx context.Context, at, size int64, unpack func(context.Context) ([]byte, error)) ([]byte, error)
}

// Box is a part of a data set, with a number for each of its axes.
type Box struct {
	First, Size []int64
	// Steps is how many bytes lie between neighbours along each axis where the box goes to.
	Steps []int64
}

// errNotFound means that the caller has forgotten Find.
var errNotFound = errors.New("nobody has looked where the pieces of the data set are")

// Read fills into with a box of numbers, whose bytes are in the order from the lowest to the highest.
// The box has to fill it without gaps. size is how many bytes the file has. The numbers that nobody has
// written are those that the file has for them, or 0.
func (dataset *Dataset) Read(
	ctx context.Context, source io.ReaderAt, size int64, box Box, into []byte, blocks Blocks,
) error {
	number := dataset.Number.Bytes()
	if !dataset.has(box, number, int64(len(into))) {
		return errBox
	}
	if dataset.layout.kind >= chunked && dataset.layout.places == nil {
		return errNotFound
	}
	element := dataset.elements.bytes
	reader := &reader{source: until{ctx, source}, size: size, dataset: dataset, blocks: blocks, into: into}
	if element != number {
		// The numbers become twice as long. So they are read into the second half first.
		reader.into = into[len(into)/2:]
		box.Steps = slices.Clone(box.Steps)
		for axis := range box.Steps {
			box.Steps[axis] /= number / element
		}
	}
	if err := reader.read(box); err != nil {
		return err
	}
	if dataset.elements.order == binary.BigEndian {
		turnBytes(reader.into, element)
	}
	if element != number {
		for i := range len(into) / 4 {
			little.PutUint32(into[4*i:], math.Float32bits(half(little.Uint16(reader.into[2*i:]))))
		}
	}
	return nil
}

func (dataset *Dataset) has(box Box, number, bytes int64) bool {
	rank := len(dataset.Shape)
	if len(box.First) != rank || len(box.Size) != rank || len(box.Steps) != rank {
		return false
	}
	// If the last number ends where the numbers would end without gaps, there are none, and no two
	// numbers go to the same place.
	all, last := number, number
	for axis, length := range dataset.Shape {
		if box.First[axis] < 0 || box.Size[axis] < 1 || box.Size[axis] > length-box.First[axis] || box.Steps[axis] < number {
			return false
		}
		all *= box.Size[axis]
		last += (box.Size[axis] - 1) * box.Steps[axis]
	}
	return all == bytes && last == bytes
}

// turnBytes changes the order of the bytes in each number.
func turnBytes(data []byte, element int64) {
	switch element {
	case 2:
		for i := 0; i+2 <= len(data); i += 2 {
			little.PutUint16(data[i:], binary.BigEndian.Uint16(data[i:]))
		}
	case 4:
		for i := 0; i+4 <= len(data); i += 4 {
			little.PutUint32(data[i:], binary.BigEndian.Uint32(data[i:]))
		}
	case 8:
		for i := 0; i+8 <= len(data); i += 8 {
			little.PutUint64(data[i:], binary.BigEndian.Uint64(data[i:]))
		}
	}
}

// reader reads a box. It belongs to one goroutine.
type reader struct {
	source  until
	size    int64
	dataset *Dataset
	blocks  Blocks
	into    []byte
	// piece is how many bytes a piece has that is not packed.
	piece  int64
	buffer []byte
}

func (reader *reader) read(box Box) error {
	dataset := reader.dataset
	element := dataset.elements.bytes
	all := newRegion(box.Size, dataset.steps(element), box.Steps)
	all.from = inside(box.First, dataset.steps(element))
	switch layout := &dataset.layout; layout.kind {
	case compact:
		all.copy(reader.into, layout.data, element)
	case contiguous:
		if layout.at == nowhere {
			reader.fill(all)
			return nil
		}
		return reader.stored(all, layout.at)
	default:
		return reader.chunks(box)
	}
	return nil
}

// inside is how many bytes behind the beginning an element lies.
func inside(position, steps []int64) (bytes int64) {
	for axis, index := range position {
		bytes += index * steps[axis]
	}
	return bytes
}

// chunks reads a box piece by piece.
func (reader *reader) chunks(box Box) error {
	layout := &reader.dataset.layout
	element := reader.dataset.elements.bytes
	rank := len(box.First)
	steps := stepsOf(layout.chunk, element)
	reader.piece = steps[0] * layout.chunk[0]
	first, last := make([]int64, rank), make([]int64, rank)
	for axis, length := range layout.chunk {
		first[axis] = box.First[axis] / length
		last[axis] = (box.First[axis] + box.Size[axis] - 1) / length
	}
	position := slices.Clone(first)
	from, size, to := make([]int64, rank), make([]int64, rank), make([]int64, rank)
	for {
		number, isEdge := int64(0), false
		for axis, length := range layout.chunk {
			start := position[axis] * length
			number = number*parts(reader.dataset.Shape[axis], length) + position[axis]
			isEdge = isEdge || start+length > reader.dataset.Shape[axis]
			begin := max(start, box.First[axis])
			from[axis], to[axis] = begin-start, begin-box.First[axis]
			size[axis] = min(start+length, box.First[axis]+box.Size[axis]) - begin
		}
		part := newRegion(size, steps, box.Steps)
		part.from, part.to = inside(from, steps), inside(to, box.Steps)
		if err := reader.chunk(layout.places[number], isEdge && layout.index.keepsEdges, part); err != nil {
			return err
		}
		axis := rank - 1
		for ; axis >= 0; axis-- {
			if position[axis]++; position[axis] <= last[axis] {
				break
			}
			position[axis] = first[axis]
		}
		if axis < 0 {
			return nil
		}
	}
}

// chunk reads a part of a piece.
func (reader *reader) chunk(place place, isStored bool, part region) error {
	dataset := reader.dataset
	if place.at == nowhere {
		reader.fill(part)
		return nil
	}
	if place.at > reader.size-int64(place.bytes) {
		return damaged("it ends too early")
	}
	if len(dataset.filters) == 0 || isStored {
		if int64(place.bytes) < reader.piece {
			return damaged("a piece is too short")
		}
		return reader.stored(part, place.at)
	}
	if int64(place.bytes) > 2*reader.piece+maxRead {
		return damaged("a piece is too long") // Nothing that can be packed grows by more than that.
	}
	unpack := func(ctx context.Context) ([]byte, error) {
		packed := make([]byte, place.bytes)
		if err := (until{ctx, reader.source.source}).readFull(packed, place.at); err != nil {
			return nil, err
		}
		return dataset.unpack(ctx, packed, place.skipped, reader.piece)
	}
	var data []byte
	var err error
	if reader.blocks == nil {
		data, err = unpack(reader.source.ctx)
	} else {
		data, err = reader.blocks.Get(reader.source.ctx, place.at, reader.piece, unpack)
	}
	if err != nil {
		return err
	}
	if int64(len(data)) != reader.piece {
		return errKept
	}
	part.copy(reader.into, data, dataset.elements.bytes)
	return nil
}

// fill gives the part of a box that nobody has written its number.
func (reader *reader) fill(part region) {
	number := reader.dataset.fill
	if number == nil {
		number = make([]byte, reader.dataset.elements.bytes)
	}
	// All of them come from the same place.
	part.from, part.fromSteps = 0, make([]int64, len(part.size))
	part.copy(reader.into, number, int64(len(number)))
}

// stored reads a region whose elements lie in the file as they are, from a place on.
func (reader *reader) stored(part region, at int64) error {
	element := reader.dataset.elements.bytes
	span, wanted, row, rows := element, element, element, int64(1)
	for axis, size := range slices.Backward(part.size) {
		if rows == 1 && part.fromSteps[axis] == row {
			row *= size
		} else {
			rows *= size
		}
		span += (size - 1) * part.fromSteps[axis]
		wanted *= size
	}
	if span == wanted && part.isWhole(element) {
		return reader.source.readFull(reader.into[part.to:][:span], at+part.from)
	}
	if axis := part.longest(); axis >= 0 && (span > maxRead || span-wanted > maxGap*rows) {
		// Half of it at a time, until so little lies between the elements that it can be read as well.
		half := part.size[axis] / 2
		if err := reader.stored(part.cut(axis, 0, half), at); err != nil {
			return err
		}
		return reader.stored(part.cut(axis, half, part.size[axis]-half), at)
	}
	if int64(cap(reader.buffer)) < span {
		reader.buffer = make([]byte, span)
	}
	buffer := reader.buffer[:span]
	if err := reader.source.readFull(buffer, at+part.from); err != nil {
		return err
	}
	part.from = 0
	part.copy(reader.into, buffer, element)
	return nil
}
