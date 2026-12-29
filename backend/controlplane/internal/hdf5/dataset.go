package hdf5

import (
	"fmt"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5/filters"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// Dataset is a data set of plain numbers. After Find it is safe for use by several goroutines at once. It
// does not need the File that it comes from. A copy can be made of it, and has its own places.
type Dataset struct {
	// Shape has the length of each axis. Along the last one the numbers lie next to each other.
	Shape []int64
	// Number is what Read gives. Of numbers with 16 bits and a point there are none, so it is Float32 for
	// them.
	Number samples.Number
	// IsNamed means that the numbers stand for words from a list, such as true and false.
	IsNamed bool

	elements elements
	limits   []int64 // the most that the axes can grow to, or -1
	layout   layout
	filters  []filters.Filter
	// fill is an element that nobody has written, or nil if it is 0.
	fill []byte
}

// kinds of storage.
const (
	compact    = 0
	contiguous = 1
	chunked    = 2
	elsewhere  = 3 // in other data sets or files
)

// layout is how the elements lie in the file.
type layout struct {
	kind uint64
	// data has the elements of a compact data set, which are in its header.
	data []byte
	// at is where the elements begin, or the index of the chunks, or nowhere if there is nothing yet.
	at int64
	// chunk is the length of the pieces along each axis.
	chunk []int64
	index index
	// places are where the pieces are, in the order of the axes.
	places []place
}

// Dataset reads what the header of a data set says. Before its numbers can be read, Find has to be
// called.
func (object *Object) Dataset() (*Dataset, error) {
	if !object.IsDataset() {
		return nil, unsupported("it is no data set")
	}
	dataset := &Dataset{}
	for _, part := range []struct {
		kind uint64
		read func(*cursor)
	}{
		{messageSpace, func(cursor *cursor) { dataset.Shape, dataset.limits = cursor.shape() }},
		{messageType, func(cursor *cursor) { dataset.elements = cursor.elements() }},
		{messageOldFill, dataset.readOldFill},
		{messageFill, dataset.readFill},
		{messageFilters, func(cursor *cursor) { dataset.filters = cursor.filters() }},
		{messageLayout, func(cursor *cursor) { dataset.layout = cursor.layout() }},
	} {
		content, err := object.find(part.kind)
		if err != nil {
			return nil, err
		}
		if content == nil {
			continue
		}
		if part.read(content); content.err != nil {
			return nil, content.err
		}
	}
	if object.has(messageExternal) {
		dataset.layout.kind = elsewhere
	}
	dataset.Number, dataset.IsNamed = dataset.elements.number, dataset.elements.isNamed
	switch {
	case dataset.Shape == nil:
		return nil, unsupported("a data set without elements")
	case dataset.Number == 0:
		return nil, unsupported(fmt.Sprintf("elements of class %d with %d bytes", dataset.elements.class, dataset.elements.bytes))
	}
	return dataset, dataset.check(object.file)
}

// check compares the parts of a header with each other.
func (dataset *Dataset) check(file *File) error {
	element := dataset.elements.bytes
	bytes, ok := product(append(slices.Clone(dataset.Shape), element)...)
	if !ok {
		return unsupported("a data set with too many elements")
	}
	layout := &dataset.layout
	switch layout.kind {
	case compact:
		if int64(len(layout.data)) < bytes {
			return damaged("a data set is too short")
		}
	case contiguous:
		if layout.at != nowhere && (layout.at > file.size-bytes) {
			return damaged("it ends too early")
		}
	case elsewhere:
	default:
		// The size of an element stands behind the lengths of a piece.
		rank := len(layout.chunk) - 1
		if rank != len(dataset.Shape) || rank < 1 || layout.chunk[rank] != element {
			return damaged("the pieces of a data set have another shape")
		}
		if _, ok := product(layout.chunk...); !ok || slices.Contains(layout.chunk, 0) {
			return damaged("the pieces of a data set have no size")
		}
		layout.chunk = layout.chunk[:rank]
	}
	if len(dataset.fill) != 0 && int64(len(dataset.fill)) != element {
		return damaged("the number for what is missing has another size")
	}
	if layout.kind != chunked && len(dataset.filters) > 0 {
		return damaged("only pieces can be packed")
	}
	return nil
}

func (dataset *Dataset) readOldFill(cursor *cursor) {
	dataset.setFill(cursor.take(cursor.size(4)))
}

func (dataset *Dataset) readFill(cursor *cursor) {
	const isThere = 0x20
	switch cursor.number(1) {
	case 1, 2:
		cursor.take(2)
		if isDefined := cursor.number(1) != 0; !isDefined {
			return
		}
	case 3:
		if cursor.number(1)&isThere == 0 {
			return
		}
	default:
		cursor.err = unsupported("a number for what is missing in a later version")
		return
	}
	// If the size is -1, there is none after all.
	dataset.setFill(cursor.take(max(cursor.sizeOrNone(4), 0)))
}

// setFill keeps a number, unless it is 0 anyway.
func (dataset *Dataset) setFill(number []byte) {
	dataset.fill = nil
	if slices.ContainsFunc(number, func(part byte) bool { return part != 0 }) {
		dataset.fill = slices.Clone(number)
	}
}

// layout reads the message about where the elements are.
func (cursor *cursor) layout() layout {
	found := layout{at: nowhere}
	version := cursor.number(1)
	rank := int64(0)
	switch version {
	case 1, 2:
		rank = cursor.size(1)
		found.kind = cursor.number(1)
		cursor.take(5)
		if found.kind != compact {
			found.at = cursor.place()
		}
		lengths := cursor.lengths(rank, 4)
		switch found.kind {
		case compact:
			found.data = slices.Clone(cursor.take(cursor.size(4)))
		case chunked:
			found.chunk = lengths
		}
		return found
	case 3, 4, 5:
		found.kind = cursor.number(1)
	default:
		cursor.err = unsupported("a layout of a later version")
		return found
	}
	switch {
	case found.kind == compact:
		found.data = slices.Clone(cursor.take(cursor.size(2)))
	case found.kind == contiguous:
		found.at = cursor.place()
	case found.kind == chunked && version == 3:
		rank = cursor.size(1)
		found.at = cursor.place()
		found.chunk = cursor.lengths(rank, 4)
	case found.kind == chunked:
		flags := cursor.number(1)
		rank = cursor.size(1)
		found.chunk = cursor.lengths(rank, cursor.size(1))
		found.index = cursor.index(flags)
		found.at = cursor.place()
	case found.kind != elsewhere:
		cursor.err = damaged("the numbers are nowhere")
	}
	return found
}

func (cursor *cursor) lengths(count, bytes int64) []int64 {
	if count > maxRank+1 {
		cursor.err = damaged("a data set has too many axes")
		return nil
	}
	lengths := make([]int64, count)
	for axis := range lengths {
		lengths[axis] = cursor.size(bytes)
	}
	return lengths
}

// Memory is how many bytes are kept of what a file can have much of: the places of the pieces, numbers that
// are in the header, and the settings of filters.
func (dataset *Dataset) Memory() int64 {
	const onePlace, oneFilter, oneSetting = 16, 32, 4
	bytes := onePlace*int64(len(dataset.layout.places)) + int64(len(dataset.layout.data))
	for _, filter := range dataset.filters {
		bytes += oneFilter + oneSetting*int64(len(filter.Settings))
	}
	return bytes
}

// Packed is the shape of the pieces that have to be unpacked as a whole, and how many bytes each has then.
// The shape is nil if there are none.
func (dataset *Dataset) Packed() (shape []int64, bytes int64) {
	if len(dataset.filters) == 0 {
		return nil, 0
	}
	count, _ := product(dataset.layout.chunk...)
	return dataset.layout.chunk, count * dataset.elements.bytes
}

// Value reads all of a small data set.
func (object *Object) Value() (Value, error) {
	value := Value{file: object.file}
	dataset, err := object.Dataset()
	if err != nil {
		return value, err
	}
	count, _ := product(dataset.Shape...)
	bytes, ok := product(count, dataset.Number.Bytes())
	_, piece := dataset.Packed()
	if !ok || bytes > maxValue || piece > 16*maxValue {
		return value, unsupported("a value of more than 1 MiB")
	}
	if err := dataset.Find(object.file); err != nil {
		return value, err
	}
	// Pieces are unpacked as a whole, however little of them the data set has.
	if err := object.file.spend(bytes + piece*int64(len(dataset.layout.places))); err != nil {
		return value, err
	}
	data := make([]byte, bytes)
	if bytes > 0 {
		box := Box{First: make([]int64, len(dataset.Shape)), Size: dataset.Shape, Steps: dataset.steps(dataset.Number.Bytes())}
		err = dataset.Read(object.file.source.ctx, object.file.source.source, object.file.size, box, data, nil)
	}
	value.Count, value.data = count, data
	value.elements = elements{class: classWhole, bytes: dataset.Number.Bytes(), number: dataset.Number, order: little}
	return value, err
}

// steps is how many bytes lie between neighbours along each axis if there are no gaps.
func (dataset *Dataset) steps(element int64) []int64 { return stepsOf(dataset.Shape, element) }

func stepsOf(shape []int64, element int64) []int64 {
	steps := make([]int64, len(shape))
	for axis := len(shape) - 1; axis >= 0; axis-- {
		steps[axis] = element
		element *= shape[axis]
	}
	return steps
}
