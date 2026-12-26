package pictures

import (
	"context"
	"encoding/binary"
	"errors"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
)

// Part stands for the array that has the samples of a channel at a time point, in one of the sizes that a
// picture has. If one array has them all, there is only one part.
type Part struct {
	// Level is 0 for the picture itself, and one more for each of Coarser.
	Level int
	T, C  int64
}

// Part returns the one for a channel at a time point.
func (picture *Picture) Part(level int, t, c int64) Part {
	if picture.pathOf == nil {
		return Part{}
	}
	return Part{level, t, c}
}

// Array has the samples of a part. It is safe for use by several goroutines at once.
type Array struct {
	// IsLabels is what the picture says, or what the samples tell if it says nothing.
	IsLabels bool

	picture *Picture
	part    Part
	size    [5]int64 // of the level
	// dataset is nil if the file does not have the samples. They are 0 then.
	dataset *hdf5.Dataset
}

// Open finds out where the samples of a part are, and maybe looks at some of them. blocks keeps what is
// unpacked for that, see hdf5.Dataset.Read.
func (picture *Picture) Open(
	ctx context.Context, source io.ReaderAt, part Part, blocks hdf5.Blocks,
) (*Array, error) {
	content, err := hdf5.Open(ctx, source, picture.bytes)
	if err != nil {
		return nil, err
	}
	array := &Array{IsLabels: picture.IsLabels, picture: picture, part: part, size: picture.Size}
	if part.Level > 0 {
		array.size = picture.Coarser[part.Level-1].Size
	}
	if picture.pathOf == nil {
		dataset := *picture.dataset // Others may be opening it, too.
		array.dataset = &dataset
	} else {
		array.dataset, err = stackAt(content, picture.pathOf(part.Level, part.T, part.C))
		if err != nil {
			return nil, err
		}
		if array.dataset == nil {
			return array, nil
		}
		if array.dataset.Number != picture.stored || !hasRoomFor(array.dataset, array.size) {
			return nil, errOther
		}
	}
	if err := array.dataset.Find(content); err != nil {
		return nil, err
	}
	if picture.pathOf == nil {
		if err := array.lookForLabels(ctx, source, blocks); err != nil {
			return nil, err
		}
	}
	return array, nil
}

// Memory is how many bytes are kept of what a file can have much of. All the rest is a few hundred.
func (array *Array) Memory() int64 {
	bytes := array.picture.Memory()
	if array.dataset != nil {
		bytes += array.dataset.Memory()
	}
	return bytes
}

var errBox = errors.New("the box is not in the array, or the buffer has another size")

// Read fills into with a box of samples, whose bytes are in the order from the lowest to the highest. They
// lie in the order t, c, z, y, x, so that neighbours along x are next to each other. Of t and c the box
// can only have those that the part stands for.
func (array *Array) Read(
	ctx context.Context, source io.ReaderAt, first, size [5]int64, into []byte, blocks hdf5.Blocks,
) error {
	picture := array.picture
	bytes := picture.Number.Bytes()
	for axis, length := range array.size {
		if first[axis] < 0 || size[axis] < 1 || size[axis] > length-first[axis] {
			return errBox
		}
		bytes *= size[axis]
	}
	isOther := picture.pathOf != nil && (first[0] != array.part.T || first[1] != array.part.C || size[0]*size[1] != 1)
	switch {
	case isOther || bytes != int64(len(into)):
		return errBox
	case array.dataset == nil:
		clear(into)
		return nil
	case picture.palette != nil:
		return array.readColors(ctx, source, first, size, into, blocks)
	case picture.columns > 0:
		return array.readList(ctx, source, first, size, into, blocks)
	}
	return array.dataset.Read(ctx, source, picture.bytes, picture.box(first, size), into, blocks)
}

// readColors reads the colours that the numbers in the array stand for.
func (array *Array) readColors(
	ctx context.Context, source io.ReaderAt, first, size [5]int64, into []byte, blocks hdf5.Blocks,
) error {
	picture := array.picture
	color, colors := first[1], size[1]
	first[1], size[1] = 0, 1
	numbers := make([]byte, size[2]*size[3]*size[4])
	if err := array.dataset.Read(ctx, source, picture.bytes, picture.box(first, size), numbers, blocks); err != nil {
		return err
	}
	for i := range colors {
		part := into[i*int64(len(numbers)):][:len(numbers)]
		for at, number := range numbers {
			part[at] = picture.palette[3*int(number)+int(color+i)]
		}
	}
	return nil
}

// readList reads a plane whose rows lie behind each other in a list.
func (array *Array) readList(
	ctx context.Context, source io.ReaderAt, first, size [5]int64, into []byte, blocks hdf5.Blocks,
) error {
	picture := array.picture
	rows, columns := size[3], size[4]
	if columns == picture.columns {
		rows, columns = 1, rows*columns
	}
	bytes := picture.Number.Bytes()
	rank := len(array.dataset.Shape)
	for i := range size[1] * rows {
		channel, row := first[1]+i/rows, first[3]+i%rows
		box := hdf5.Box{
			First: []int64{row*picture.columns + first[4], channel}[:rank],
			Size:  []int64{columns, 1}[:rank], Steps: []int64{bytes, bytes}[:rank],
		}
		part := into[i*columns*bytes:][:columns*bytes]
		if err := array.dataset.Read(ctx, source, picture.bytes, box, part, blocks); err != nil {
			return err
		}
	}
	return nil
}

// box says where the axes of the array begin, and how far neighbours lie apart in a buffer.
func (picture *Picture) box(first, size [5]int64) hdf5.Box {
	rank := 0
	for _, at := range picture.axes {
		rank = max(rank, at+1)
	}
	box := hdf5.Box{First: make([]int64, rank), Size: make([]int64, rank), Steps: make([]int64, rank)}
	step := picture.Number.Bytes()
	for axis := 4; axis >= 0; axis-- {
		if at := picture.axes[axis]; at != none {
			box.First[at], box.Size[at], box.Steps[at] = first[axis], size[axis], step
		}
		step *= size[axis]
	}
	return box
}

// little is the order of the bytes that Read gives.
var little = binary.LittleEndian
