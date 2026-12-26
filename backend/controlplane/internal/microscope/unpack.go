package microscope

import (
	"bytes"
	"io"
	"sync"

	"github.com/klauspost/compress/zlib"
	"github.com/klauspost/compress/zstd"
)

// packing is how the samples of a piece are packed.
type packing uint8

const (
	asItIs packing = iota
	deflated
	zstandard
	// zstandardBehindHeader has a few bytes in front that say whether the bytes of the samples were
	// put into another order.
	zstandardBehindHeader
)

// most is how many bytes can come out of a packed one at most. A piece that claims more is broken, and
// gets no memory.
func (packing packing) most() int64 {
	if packing == deflated {
		return 1032
	}
	return 32768
}

// unpack returns the samples of a piece, which has so many bytes of them.
func (packing packing) unpack(packed []byte, size int64) ([]byte, error) {
	switch packing {
	case deflated:
		return unpackDeflated(packed, size)
	case zstandard:
		return unpackZstandard(packed, size)
	}
	packed, isSplit, err := behindHeader(packed)
	if err != nil {
		return nil, err
	}
	samples, err := unpackZstandard(packed, size)
	if err != nil || !isSplit {
		return samples, err
	}
	if size%2 != 0 {
		return nil, damaged("half a sample is left over")
	}
	return joinBytes(samples), nil
}

func unpackDeflated(packed []byte, size int64) ([]byte, error) {
	reader, err := zlib.NewReader(bytes.NewReader(packed))
	if err != nil {
		return nil, damaged("a piece cannot be unpacked")
	}
	defer reader.Close()
	samples := make([]byte, size)
	if _, err := io.ReadFull(reader, samples); err != nil {
		return nil, damaged("a piece cannot be unpacked")
	}
	// The checksum behind the data is looked at when it ends.
	if _, err := reader.Read(make([]byte, 1)); err != io.EOF {
		return nil, damaged("a piece has another size or a wrong checksum")
	}
	return samples, nil
}

// zstdDecoders are those that are not in use. Each holds on to what it has unpacked last, until the
// garbage collector clears the pool.
var zstdDecoders sync.Pool

func unpackZstandard(packed []byte, size int64) ([]byte, error) {
	decoder, ok := zstdDecoders.Get().(*zstd.Decoder)
	if !ok {
		var err error
		// The decoder stops when the buffer is full, whatever a file claims.
		decoder, err = zstd.NewReader(nil, zstd.WithDecoderConcurrency(1), zstd.WithDecodeAllCapLimit(true))
		if err != nil {
			return nil, err
		}
	}
	defer zstdDecoders.Put(decoder)
	samples, err := decoder.DecodeAll(packed, make([]byte, 0, size))
	if err != nil || int64(len(samples)) != size {
		return nil, damaged("a piece cannot be unpacked")
	}
	return samples, nil
}

// behindHeader reads the bytes in front of the packed ones. The first says how many there are, itself
// included. Then come parts of two bytes: a number, and what it says. Only the number 1 is known,
// whose lowest bit means that the bytes are split.
func behindHeader(packed []byte) (rest []byte, isSplit bool, err error) {
	if len(packed) == 0 || packed[0] == 0 || int(packed[0]) > len(packed) {
		return nil, false, damaged("a piece has a wrong header")
	}
	switch header := packed[1:packed[0]]; {
	case len(header) == 0:
	case len(header) == 2 && header[0] == 1:
		isSplit = header[1]&1 == 1
	default:
		return nil, false, unsupported("header of a packed piece")
	}
	return packed[packed[0]:], isSplit, nil
}

// joinBytes puts samples of two bytes together, of which all the lower bytes come first and then all
// the higher ones. Split like that they are packed better.
func joinBytes(split []byte) []byte {
	joined := make([]byte, len(split))
	lower, higher := split[:len(split)/2], split[len(split)/2:]
	for i, low := range lower {
		joined[2*i], joined[2*i+1] = low, higher[i]
	}
	return joined
}
