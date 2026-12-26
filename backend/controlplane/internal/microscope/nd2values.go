package microscope

import (
	"bytes"
	"io"
	"math"

	"github.com/klauspost/compress/zlib"
)

// nd2Group is a list of values from the metadata of an ND2 file. Most have a name. Those of a list have
// none, and stand in their order.
type nd2Group []nd2Value

// nd2Value is a value of one of several kinds. The fields for the others are empty.
type nd2Value struct {
	name   string
	number float64 // which is 1 for yes and 0 for no
	raw    []byte  // of a text its letters, each of two bytes
	group  nd2Group
}

// get returns the first value with a name, or an empty one.
func (group nd2Group) get(name string) nd2Value {
	for _, value := range group {
		if value.name == name {
			return value
		}
	}
	return nd2Value{}
}

func (group nd2Group) text(name string) string { return decodeUTF16(group.get(name).raw) }

// whole returns a number that counts something. One that cannot be right becomes -1.
func (group nd2Group) whole(name string) int64 {
	number := group.get(name).number
	if number != math.Trunc(number) || number < 0 || number > 1<<40 {
		return -1
	}
	return int64(number)
}

// The kinds of values, by their number in the file.
const (
	nd2Bool       = 1
	nd2Int32      = 2
	nd2Uint32     = 3
	nd2Int64      = 4
	nd2Uint64     = 5
	nd2Float64    = 6
	nd2Pointer    = 7
	nd2Text       = 8
	nd2Bytes      = 9
	nd2List       = 11
	nd2Compressed = 76
)

const (
	// nd2Depth is more than groups lie inside of each other.
	nd2Depth = 64
	// nd2MaxValues is more than the metadata of any file has. Each takes a hundred bytes of memory.
	nd2MaxValues = 1 << 20
)

// nd2Decoder reads the metadata of a chunk.
type nd2Decoder struct {
	count      *int64 // of the values of the whole file so far
	isInflated bool   // they were packed. Nothing is packed twice
}

// values reads values that follow each other, but no more than a number of them.
func (decoder *nd2Decoder) values(raw []byte, most uint32, depth int) (nd2Group, error) {
	if depth == nd2Depth {
		return nil, damaged("its metadata is too deep")
	}
	var group nd2Group
	stream := nd2Stream{rest: raw}
	for ; most > 0 && len(stream.rest) > 0; most-- {
		if stream.rest[0] == nd2Compressed {
			return decoder.inflated(stream.rest, depth)
		}
		if *decoder.count++; *decoder.count > nd2MaxValues {
			return nil, unsupported("more than a million values in its metadata")
		}
		value, err := decoder.value(&stream, depth)
		if err != nil {
			return nil, err
		}
		group = append(group, value)
	}
	return group, nil
}

// value reads a single value: its kind, its name and what it is.
func (decoder *nd2Decoder) value(stream *nd2Stream, depth int) (nd2Value, error) {
	start := len(stream.rest)
	kind := stream.take(1)[0]
	value := nd2Value{name: decodeUTF16(stream.take(2 * int64(stream.take(1)[0])))}
	switch kind {
	case nd2Bool:
		// Some files have another number than 1 for yes.
		if stream.take(1)[0] != 0 {
			value.number = 1
		}
	case nd2Int32:
		value.number = float64(int32(stream.uint32()))
	case nd2Uint32:
		value.number = float64(stream.uint32())
	case nd2Int64:
		value.number = float64(int64(stream.uint64()))
	case nd2Uint64, nd2Pointer:
		value.number = float64(stream.uint64())
	case nd2Float64:
		value.number = math.Float64frombits(stream.uint64())
	case nd2Text:
		value.raw = stream.text()
	case nd2Bytes:
		value.raw = stream.take(int64(stream.uint64()))
	case nd2List:
		count, length := stream.uint32(), int64(stream.uint64())
		// The length includes what has been read of the group so far.
		inside := stream.take(length - int64(start-len(stream.rest)))
		var err error
		if value.group, err = decoder.values(inside, count, depth+1); err != nil {
			return value, err
		}
		stream.take(8 * int64(count)) // where each of them begins
	default:
		return value, damaged("its metadata has a value of an unknown kind")
	}
	if stream.isTooShort {
		return value, damaged("its metadata ends too early")
	}
	return value, nil
}

// inflated reads values that are packed.
func (decoder *nd2Decoder) inflated(packed []byte, depth int) (nd2Group, error) {
	const inFront = 10 // the kind, and more of which nobody knows what it means
	if decoder.isInflated || len(packed) < inFront {
		return nil, damaged("its metadata cannot be unpacked")
	}
	decoder.isInflated = true
	reader, err := zlib.NewReader(bytes.NewReader(packed[inFront:]))
	if err != nil {
		return nil, damaged("its metadata cannot be unpacked")
	}
	defer reader.Close()
	raw, err := io.ReadAll(io.LimitReader(reader, maxStructure))
	if err != nil || len(raw) == maxStructure {
		return nil, damaged("its metadata cannot be unpacked")
	}
	return decoder.values(raw, 1, depth+1)
}

// nd2Stream hands out bytes one after the other. If there are not enough it hands out zeros.
type nd2Stream struct {
	rest       []byte
	isTooShort bool
}

var zeros [8]byte

func (stream *nd2Stream) take(count int64) []byte {
	if count < 0 || count > int64(len(stream.rest)) {
		stream.isTooShort, stream.rest = true, nil
		return zeros[:min(max(count, 0), int64(len(zeros)))]
	}
	taken := stream.rest[:count]
	stream.rest = stream.rest[count:]
	return taken
}

func (stream *nd2Stream) uint32() uint32 { return little.Uint32(stream.take(4)) }
func (stream *nd2Stream) uint64() uint64 { return little.Uint64(stream.take(8)) }

// text returns the letters up to the one that is 0, and goes on behind it.
func (stream *nd2Stream) text() []byte {
	for at := 0; at+2 <= len(stream.rest); at += 2 {
		if stream.rest[at] == 0 && stream.rest[at+1] == 0 {
			return stream.take(int64(at + 2))
		}
	}
	return stream.take(int64(len(stream.rest)))
}
