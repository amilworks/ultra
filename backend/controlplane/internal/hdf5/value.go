package hdf5

import (
	"bytes"
	"math"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const (
	// maxValue is the most bytes that the values of an attribute may have, or those of a data set that is
	// read as a whole.
	maxValue = 1 << 20
	// maxAttributes is how many attributes of an object are read.
	maxAttributes = 1 << 12
)

// Value is the content of an attribute or of a small data set.
type Value struct {
	Name string
	// Count is how many elements there are.
	Count int64

	file     *File
	elements elements
	data     []byte
}

// Attributes returns what is attached to an object. What cannot be read is left out.
func (object *Object) Attributes() ([]Value, error) {
	var values []Value
	add := func(content *cursor, err error) error {
		var value Value
		if err == nil {
			value, err = content.attribute()
		}
		if err == nil {
			values = append(values, value)
		}
		return skipped(err)
	}
	for _, message := range object.messages {
		if message.kind != messageAttribute || len(values) == maxAttributes {
			continue
		}
		if err := add(object.open(message)); err != nil {
			return nil, err
		}
	}
	info, err := object.find(messageAttributes)
	if err != nil || info == nil {
		return values, skipped(err)
	}
	info.expect(0)
	if info.number(1)&1 != 0 {
		info.take(2)
	}
	heap, names := info.place(), info.place()
	if info.err == nil && heap != nowhere {
		err = object.file.inHeap(heap, names, recordAttributeName, maxAttributes, add)
	}
	return values, skipped(err)
}

// attribute reads an attribute message.
func (cursor *cursor) attribute() (Value, error) {
	version := cursor.number(1)
	flags := cursor.number(1)
	name, typeBytes, spaceBytes := cursor.size(2), cursor.size(2), cursor.size(2)
	padded := func(bytes int64) int64 { return bytes }
	switch version {
	case 1:
		flags = 0 // It has no meaning yet.
		padded = func(bytes int64) int64 { return parts(bytes, 8) * 8 }
	case 2:
	case 3:
		cursor.take(1) // Names are ASCII or UTF-8, which has it in it.
	default:
		return Value{}, unsupported("an attribute of a later version")
	}
	named, _, _ := bytes.Cut(cursor.take(padded(name)), []byte{0})
	value := Value{Name: string(named), file: cursor.file}
	inType := part(cursor, padded(typeBytes))
	inSpace := part(cursor, padded(spaceBytes))
	if flags&2 != 0 {
		return Value{}, unsupported("a shared shape")
	}
	if flags&1 != 0 {
		// The type has a name in the file.
		other, err := cursor.file.shared(inType)
		if err != nil {
			return Value{}, err
		}
		if inType, err = other.find(messageType); err != nil || inType == nil {
			return Value{}, damaged("a type is missing")
		}
	}
	value.elements = inType.elements()
	shape, _ := inSpace.shape()
	for _, err := range []error{cursor.err, inType.err, inSpace.err} {
		if err != nil {
			return Value{}, err
		}
	}
	if shape == nil {
		return value, nil
	}
	return value, value.fill(shape, cursor.data)
}

func part(from *cursor, bytes int64) *cursor {
	return &cursor{file: from.file, data: from.take(bytes)}
}

// fill gives a value its elements.
func (value *Value) fill(shape []int64, data []byte) error {
	count, ok := product(shape...)
	bytes, fits := product(count, value.elements.bytes)
	switch {
	case value.elements.bytes < 1:
		return damaged("elements without a size") // There could be any number of them.
	case !ok || !fits || bytes > maxValue:
		return unsupported("a value of more than 1 MiB")
	case bytes > int64(len(data)):
		return damaged("a value is too short")
	}
	value.Count, value.data = count, data[:bytes]
	return nil
}

// Numbers returns the value if it consists of plain numbers.
func (value Value) Numbers() []float64 {
	if value.elements.number == 0 {
		return nil
	}
	numbers := make([]float64, value.Count)
	for i := range numbers {
		numbers[i] = value.elements.float(value.data[int64(i)*value.elements.bytes:])
	}
	return numbers
}

// float returns an element as a number with a point, which may not hold all of its digits.
func (elements elements) float(data []byte) float64 {
	switch order := elements.order; {
	case elements.isHalf:
		return float64(half(order.Uint16(data)))
	case elements.number == samples.Uint8:
		return float64(data[0])
	case elements.number == samples.Int8:
		return float64(int8(data[0]))
	case elements.number == samples.Uint16:
		return float64(order.Uint16(data))
	case elements.number == samples.Int16:
		return float64(int16(order.Uint16(data)))
	case elements.number == samples.Uint32:
		return float64(order.Uint32(data))
	case elements.number == samples.Int32:
		return float64(int32(order.Uint32(data)))
	case elements.number == samples.Uint64:
		return float64(order.Uint64(data))
	case elements.number == samples.Int64:
		return float64(int64(order.Uint64(data)))
	case elements.number == samples.Float32:
		return float64(math.Float32frombits(order.Uint32(data)))
	default:
		return math.Float64frombits(order.Uint64(data))
	}
}

// half turns the bits of a number with 16 bits and a point into one with 32.
func half(bits uint16) float32 {
	sign, exponent, mantissa := uint32(bits>>15)<<31, uint32(bits>>10&31), uint32(bits&1023)
	switch exponent {
	case 0:
		// So close to 0 there is no first digit that is always 1.
		number := float32(mantissa) / (1 << 24)
		return math.Float32frombits(math.Float32bits(number) | sign)
	case 31:
		return math.Float32frombits(sign | 0xff<<23 | mantissa<<13)
	}
	return math.Float32frombits(sign | (exponent+127-15)<<23 | mantissa<<13)
}

// Texts returns the value if it consists of texts.
func (value Value) Texts() ([]string, error) {
	elements := value.elements
	if elements.class != classText && !(elements.class == classVariable && elements.isText) {
		return nil, nil
	}
	texts := make([]string, value.Count)
	for i := range texts {
		data := value.data[int64(i)*elements.bytes:][:elements.bytes]
		if elements.class == classVariable {
			cursor := &cursor{file: value.file, data: data}
			var err error
			if data, err = cursor.inGlobalHeap(); err != nil {
				return nil, err
			}
		}
		const isFilledWithBlanks = 2
		text, _, _ := strings.Cut(string(data), "\x00")
		if elements.padding == isFilledWithBlanks {
			text = strings.TrimRight(text, " ")
		}
		texts[i] = text
	}
	return texts, nil
}

// Characters returns the value as one text if it is a list of single characters. Some programs write texts
// like that.
func (value Value) Characters() string {
	if value.elements.class != classText || value.elements.bytes != 1 {
		return ""
	}
	text, _, _ := strings.Cut(string(value.data), "\x00")
	return text
}

// Object returns the object that the value refers to, or nil if it refers to none.
func (value Value) Object() (*Object, error) {
	if value.elements.class != classReference || value.Count != 1 || value.elements.bytes != value.file.placeBytes {
		return nil, nil
	}
	cursor := &cursor{file: value.file, data: value.data}
	at := cursor.place()
	if at == nowhere {
		return nil, nil
	}
	return value.file.object(at)
}

// inGlobalHeap returns an element that can have any length. In its place it is only said where it is.
func (cursor *cursor) inGlobalHeap() ([]byte, error) {
	count := cursor.size(4)
	at, number := cursor.place(), cursor.number(4)
	if cursor.err != nil || count == 0 || at == nowhere {
		return nil, cursor.err
	}
	// The heap and each text in it begin with 8 bytes and a length. All of this ends where a number of 8
	// bytes can begin.
	before := parts(8+cursor.file.lengthBytes, 8) * 8
	start, err := cursor.file.bytes(at, before)
	if err != nil {
		return nil, err
	}
	cursor.data = start
	if string(cursor.take(4)) != "GCOL" {
		return nil, damaged("a text is not where it should be")
	}
	cursor.take(4)
	bytes := cursor.length()
	if cursor.err != nil || bytes < before || bytes > maxValue {
		return nil, damaged("a heap is wrong")
	}
	if cursor.data, err = cursor.file.bytes(at+before, bytes-before); err != nil {
		return nil, err
	}
	for int64(len(cursor.data)) >= before {
		found := cursor.number(2)
		cursor.take(6)
		size := cursor.length()
		if found == 0 {
			break // Here the free room begins.
		}
		cursor.take(before - 8 - cursor.file.lengthBytes)
		content := cursor.take(size)
		if found == number && cursor.err == nil {
			return content[:min(count, size)], nil
		}
		cursor.take(min(parts(size, 8)*8-size, int64(len(cursor.data))))
	}
	return nil, damaged("a text is missing")
}
