package filters

import (
	"bytes"
	"io"
	"sync"

	"github.com/klauspost/compress/zlib"
	"github.com/klauspost/compress/zstd"
)

// inflaters are those that are not in use. A new one needs 40 KiB, which is much for a small part.
var inflaters sync.Pool

// newInflater returns one for packed data. It goes back to the others afterwards.
func newInflater(packed []byte) (io.ReadCloser, error) {
	source := bytes.NewReader(packed)
	if inflater, ok := inflaters.Get().(io.ReadCloser); ok {
		return inflater, inflater.(zlib.Resetter).Reset(source, nil)
	}
	return zlib.NewReader(source)
}

func inflate(packed []byte, most int64, _ settings) ([]byte, error) {
	const mostGrowth = 1032
	most = min(most, int64(len(packed))*mostGrowth)
	inflater, err := newInflater(packed)
	if err != nil {
		return nil, ErrBroken
	}
	defer inflaters.Put(inflater)
	data := make([]byte, most)
	count, err := io.ReadFull(inflater, data)
	if err == nil {
		// The checksum behind the data is looked at when it ends.
		var more [1]byte
		_, err = inflater.Read(more[:])
	}
	if err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, ErrBroken
	}
	return data[:count], nil
}

// zstdDecoders are those that are not in use. Each holds on to what it has unpacked last, until the
// garbage collector clears the pool.
var zstdDecoders sync.Pool

const zstdGrowth = 1 << 15

func unpackZstandard(packed []byte, most int64, _ settings) ([]byte, error) {
	return appendZstandard(make([]byte, 0, min(most, int64(len(packed))*zstdGrowth)), packed)
}

// appendZstandard puts what is packed behind the data, as far as there is room.
func appendZstandard(data, packed []byte) ([]byte, error) {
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
	data, err := decoder.DecodeAll(packed, data)
	if err != nil {
		return nil, ErrBroken
	}
	return data, nil
}
