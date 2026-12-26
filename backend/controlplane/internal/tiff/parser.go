package tiff

import (
	"context"
	"encoding/binary"
	"io"
	"math"
)

// windowBytes is how much of the structure is read at once. Its many small parts lie close
// together.
const windowBytes = 4096

// until is a reader that stops when its context ends.
type until struct {
	ctx    context.Context
	source io.ReaderAt
}

func (until until) ReadAt(buffer []byte, at int64) (int, error) {
	if err := until.ctx.Err(); err != nil {
		return 0, err
	}
	return until.source.ReadAt(buffer, at)
}

// readFull fills a buffer from a place of the file.
func (until until) readFull(buffer []byte, at int64) error {
	if count, err := until.ReadAt(buffer, at); count < len(buffer) {
		return err
	}
	return nil
}

// parser reads the structure of a file. It belongs to one goroutine and one call.
type parser struct {
	file   *File
	source until
	// window is the part of the file that was read last, and at is its place.
	window []byte
	at     int64
	// entries are those of the directory that was read last.
	entries []entry
	// layouts has each kind of page once. Thousands of pages share one.
	layouts map[layout]*layout
	// texts is how many bytes of descriptions have been read.
	texts int64
	// compared is there as soon as two pages have been held against each other.
	compared *comparison
}

func newParser(ctx context.Context, file *File, source io.ReaderAt) *parser {
	return &parser{file: file, source: until{ctx, source}, layouts: map[layout]*layout{}}
}

// bytes returns a part of the file, which stays valid until the next call.
func (parser *parser) bytes(at, count int64) ([]byte, error) {
	if at < 0 || at > parser.file.size-count {
		return nil, damaged("it ends too early")
	}
	if start := at - parser.at; start >= 0 && start+count <= int64(len(parser.window)) {
		return parser.window[start : start+count], nil
	}
	length := min(max(count, windowBytes), parser.file.size-at)
	window := parser.window[:0]
	if int64(cap(window)) < length {
		window = make([]byte, 0, length)
	}
	window = window[:length]
	if err := parser.source.readFull(window, at); err != nil {
		parser.window = nil
		return nil, err
	}
	parser.window, parser.at = window, at
	return window[:count], nil
}

// entry says where the values of a tag are, how many there are and of which kind.
type entry struct {
	tag, kind uint16
	count, at int64
}

// kindBytes are the sizes of the kinds of values, by their number in the standard. A kind that
// nobody knows has none.
var kindBytes = [...]int64{
	1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4,
	16: 8, 17: 8, 18: 8,
}

// kindFraction is the kind of values that are stored as two whole numbers, and kindFloat64 the one of
// floating point numbers.
const (
	kindFraction = 5
	kindFloat64  = 12
)

// number returns the first value of an entry.
func (parser *parser) number(entry entry) (int64, error) {
	raw, err := parser.bytes(entry.at, kindBytes[entry.kind])
	if err != nil {
		return 0, err
	}
	return wholeNumber(parser.file.order, entry.kind, raw)
}

// numbers returns some of the values of an entry, from the one with the index first on. There have
// to be so many.
func (parser *parser) numbers(entry entry, first, count int64) ([]int64, error) {
	size := kindBytes[entry.kind]
	raw, err := parser.bytes(entry.at+first*size, count*size)
	if err != nil {
		return nil, err
	}
	numbers := make([]int64, count)
	for i := range numbers {
		numbers[i], err = wholeNumber(parser.file.order, entry.kind, raw[int64(i)*size:])
		if err != nil {
			return nil, err
		}
	}
	return numbers, nil
}

// fraction returns one of the values of an entry of that kind.
func (parser *parser) fraction(entry entry, index int64) (float64, error) {
	raw, err := parser.bytes(entry.at+8*index, 8)
	if err != nil {
		return 0, err
	}
	order := parser.file.order
	return float64(order.Uint32(raw)) / float64(order.Uint32(raw[4:])), nil
}

func wholeNumber(order binary.ByteOrder, kind uint16, raw []byte) (int64, error) {
	switch kind {
	case 1, 7:
		return int64(raw[0]), nil
	case 3:
		return int64(order.Uint16(raw)), nil
	case 4, 13:
		return int64(order.Uint32(raw)), nil
	case 6:
		return int64(int8(raw[0])), nil
	case 8:
		return int64(int16(order.Uint16(raw))), nil
	case 9:
		return int64(int32(order.Uint32(raw))), nil
	case 16, 17, 18:
		if value := order.Uint64(raw); value <= math.MaxInt64 || kind == 17 {
			return int64(value), nil
		}
	}
	return 0, damaged("a tag is no whole number")
}

// product multiplies sizes from a file, and reports whether the result fits. If not it is 0.
func product(factors ...int64) (int64, bool) {
	result := int64(1)
	for _, factor := range factors {
		if factor < 0 || (factor > 0 && result > math.MaxInt64/factor) {
			return 0, false
		}
		result *= factor
	}
	return result, true
}

// ceil divides a positive size, and rounds up.
func ceil(size, divisor int64) int64 { return (size-1)/divisor + 1 }
