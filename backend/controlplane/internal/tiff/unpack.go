package tiff

import (
	"bytes"
	"io"

	"github.com/klauspost/compress/zlib"
	"github.com/klauspost/compress/zstd"
)

// The ways to pack strips and tiles that are read, by the number in the standard.
const (
	uncompressed         = 1
	lzwCompressed        = 5
	jpegCompressed       = 7
	deflateCompressed    = 8
	oldDeflateCompressed = 32946
	packBitsCompressed   = 32773
	zstdCompressed       = 50000
)

// mostOfOne is how many bytes can come out of a packed one at most. A block that claims more is
// broken, and gets no memory.
var mostOfOne = map[int64]int64{
	lzwCompressed:        4096,
	jpegCompressed:       2048,
	deflateCompressed:    1032,
	oldDeflateCompressed: 1032,
	packBitsCompressed:   64,
	zstdCompressed:       32768,
}

// unpack makes the samples of a strip or tile ready. extra are the colours of a palette or the
// shared tables of JPEG.
func (file *File) unpack(layout *layout, extra, packed []byte, part area) ([]byte, error) {
	size := layout.storedRow() * part.height
	if size/mostOfOne[layout.compression] > int64(len(packed)) {
		return nil, damaged("a strip or tile is too short")
	}
	if layout.compression == jpegCompressed {
		return layout.unpackJPEG(packed, extra, part)
	}
	raw, err := file.decompress(layout.compression, packed, size, layout.storedRow()*layout.blockHeight)
	if err != nil {
		return nil, err
	}
	order := file.order
	switch layout.predictor {
	case 2:
		toLittleEndian(raw, order, layout.bits/8)
		addUp(raw, layout.storedRow(), layout.storedTogether(), layout.bits/8)
		order = little
	case 3:
		joinFloats(raw, layout.storedRow(), layout.storedTogether(), layout.bits/8)
		order = little
	}
	return layout.ready(raw, order, extra), nil
}

// errSize means that packed data does not belong to a page like this one. It must not be cut off,
// because then every row would begin in the wrong place.
var errSize = damaged("a strip or tile has another size than the page says")

// decompress returns so many bytes of packed data. There have to be as many, or, in a last strip,
// as many as in the others, which is their full size. Some programs pack rows that do not exist.
func (file *File) decompress(compression int64, packed []byte, size, full int64) ([]byte, error) {
	switch compression {
	case lzwCompressed:
		if isOlderLZW(packed) {
			return nil, unsupported("LZW in the way of before 1992")
		}
		return unpackLZW(packed, size, full)
	case deflateCompressed, oldDeflateCompressed:
		reader, err := zlib.NewReader(bytes.NewReader(packed))
		if err != nil {
			return nil, damaged("a strip or tile cannot be unpacked")
		}
		defer reader.Close()
		raw, err := readUnpacked(reader, size, full)
		if err != nil {
			return nil, err
		}
		// The checksum behind the data is looked at when it ends.
		if _, err := reader.Read(make([]byte, 1)); err != io.EOF {
			return nil, damaged("a strip or tile has a wrong checksum")
		}
		return raw, nil
	case packBitsCompressed:
		return unpackBits(packed, size, full)
	}
	return file.unpackZstd(packed, size, full)
}

// isOlderLZW reports whether a strip or tile was packed in the way of before 1992. It begins with the
// same code, but with the lowest bit of it.
func isOlderLZW(packed []byte) bool {
	return len(packed) > 1 && packed[0] == 0 && packed[1]&1 == 1
}

func readUnpacked(reader io.Reader, size, full int64) ([]byte, error) {
	raw := make([]byte, size)
	if _, err := io.ReadFull(reader, raw); err != nil {
		return nil, damaged("a strip or tile cannot be unpacked")
	}
	more, _ := io.CopyN(io.Discard, reader, full-size+2)
	if !isWhole(size+more, size, full) {
		return nil, errSize
	}
	return raw, nil
}

// isWhole reports whether a strip or tile has as many bytes as it should. One more does no harm.
// It appears if packed data is filled up to an even length.
func isWhole(count, size, full int64) bool {
	return count == size || count == size+1 || count == full || count == full+1
}

// unpackBits undoes PackBits: a number, and then as many bytes as it says or a single one that
// is repeated.
func unpackBits(packed []byte, size, full int64) ([]byte, error) {
	raw := make([]byte, size)
	unpacked := int64(0)
	for rest := raw; len(packed) > 1 && unpacked <= full+1; {
		count := int(int8(packed[0]))
		packed = packed[1:]
		switch {
		case count >= 0:
			count = min(count+1, len(packed))
			copy(rest, packed[:count])
			packed = packed[count:]
		case count > -128:
			count = 1 - count
			part := rest[:min(count, len(rest))]
			for i := range part {
				part[i] = packed[0]
			}
			packed = packed[1:]
		default:
			count = 0
		}
		unpacked += int64(count)
		rest = rest[min(count, len(rest)):]
	}
	if unpacked < size {
		return nil, damaged("a strip or tile cannot be unpacked")
	}
	if !isWhole(unpacked, size, full) {
		return nil, errSize
	}
	return raw, nil
}

// zstdDecoder returns a decoder that stops when the buffer is full, whatever a file claims.
func (file *File) zstdDecoder() (*zstd.Decoder, error) {
	if decoder, ok := file.zstd.Get().(*zstd.Decoder); ok {
		return decoder, nil
	}
	return zstd.NewReader(nil, zstd.WithDecoderConcurrency(1), zstd.WithDecodeAllCapLimit(true))
}

func (file *File) unpackZstd(packed []byte, size, full int64) ([]byte, error) {
	decoder, err := file.zstdDecoder()
	if err != nil {
		return nil, err
	}
	defer file.zstd.Put(decoder)
	raw, err := decoder.DecodeAll(packed, make([]byte, 0, size))
	if err != nil && size < full && full/mostOfOne[zstdCompressed] <= int64(len(packed)) {
		// This may be a last strip that is filled up. The decoder needs room for all of it.
		if raw, err = decoder.DecodeAll(packed, make([]byte, 0, full)); int64(len(raw)) == full {
			raw = bytes.Clone(raw[:size])
		}
	}
	if err != nil || int64(len(raw)) != size {
		return nil, damaged("a strip or tile cannot be unpacked")
	}
	return raw, nil
}
