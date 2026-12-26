package tiff

import (
	"bytes"
	"math"
	"slices"
	"strings"
)

// tagFluoView is where FluoView, a program for microscopes of Olympus, says what the pages are.
const tagFluoView = 34361

// fluoViewNames are the axes along which pages follow each other, by their names in capitals: 0 is time,
// 1 the channels and 2 the slices.
var fluoViewNames = map[string]int{"T": 0, "TIME": 0, "CH": 1, "WAVELENGTH": 1, "Z": 2}

// fluoViewAxis is an axis as FluoView describes it.
type fluoViewAxis struct {
	name  string // in capitals
	count int64  // of samples or planes. If the axis is not used it is 1
	step  float64
	unit  string
}

// readFluoView puts the stack together that a header of FluoView describes. It returns nil if there is
// none.
func (parser *parser) readFluoView(header entry, pages []page) ([]*stack, error) {
	if header.count == 0 {
		return nil, nil
	}
	axes, err := parser.fluoViewAxes(header)
	if err != nil {
		return nil, err
	}
	x, y, layout := axes[0], axes[1], pages[0].layout
	if x.name != "X" || x.count != layout.width || y.name != "Y" || y.count != layout.height {
		return nil, errMetadata
	}
	steps, units := [3]float64{x.step, y.step}, [3]string{x.unit, y.unit}
	size, stride, planes := [3]int64{1, 1, 1}, [3]int64{}, int64(1)
	var between *Interval
	for _, axis := range axes[2:] {
		if axis.count <= 1 {
			continue
		}
		// An axis with another name, such as one for the places of the stage, is none that a picture has.
		place, isKnown := fluoViewNames[axis.name]
		if !isKnown || size[place] != 1 {
			return nil, errMetadata
		}
		size[place], stride[place] = axis.count, planes
		planes, _ = product(planes, axis.count)
		switch place {
		case 0:
			between = NewInterval(axis.step, axis.unit)
		case 2:
			steps[2], units[2] = axis.step, axis.unit
		}
	}
	if planes != int64(len(pages)) {
		return nil, errMetadata
	}
	made, err := parser.series(pages, planes, size, stride)
	if err != nil {
		return nil, err
	}
	spacing, isWhole := NewSpacing(steps, units)
	made.spacing, made.interval, made.ignoresTags = spacing, between, !isWhole
	if !isWhole {
		made.note(NoteDistances)
	}
	return []*stack{made}, nil
}

// fluoViewAxes reads the ten axes that a header has room for. The first two are those of a page. Then
// comes the one that grows with every page, and so on.
func (parser *parser) fluoViewAxes(header entry) ([]fluoViewAxis, error) {
	const first, each, count = 284, 100, 10
	if header.count*kindBytes[header.kind] < first+count*each {
		return nil, errMetadata
	}
	raw, err := parser.bytes(header.at+first, count*each)
	if err != nil {
		return nil, err
	}
	order := parser.file.order
	axes := make([]fluoViewAxis, 0, count)
	for axis := range slices.Chunk(raw, each) {
		axes = append(axes, fluoViewAxis{
			name:  strings.ToUpper(fixedText(axis[:16])),
			count: int64(int32(order.Uint32(axis[16:]))),
			// The 8 bytes between them say where the first sample or plane lies. If the step is below zero,
			// the others lie on the other side of it.
			step: math.Abs(math.Float64frombits(order.Uint64(axis[28:]))),
			unit: fixedText(axis[36:]),
		})
	}
	return axes, nil
}

// fixedText reads a text that has a fixed number of bytes. If it is shorter it ends with a zero.
func fixedText(raw []byte) string {
	text, _, _ := bytes.Cut(raw, []byte{0})
	return strings.TrimSpace(readable(text))
}
