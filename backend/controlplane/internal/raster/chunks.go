package raster

import (
	"bufio"
	"encoding/binary"
	"hash/crc32"
	"io"
	"slices"
	"strings"
)

// pngEnd is the chunk at the end of every PNG file.
const pngEnd = "\x00\x00\x00\x00IEND\xaeB`\x82"

// chunkFilter reads a PNG file without the chunks that its samples do not depend on, such as
// text. The decoder would refuse the file if one of them is broken. For the same reason the end
// always comes after the last chunk that counts, whatever the file has there. If samples are
// missing, the decoder finds that out by itself.
type chunkFilter struct {
	file  *bufio.Reader
	names []string // of the chunks that count
	name  string   // of the present chunk
	left  int64    // bytes of it that have not been read
	ended bool
}

func newChunkFilter(file io.Reader, colourType uint8) *chunkFilter {
	names := []string{"IHDR", "IDAT"}
	switch colourType {
	case pngPalette:
		names = append(names, "PLTE", "tRNS")
	case pngGrey, pngColour:
		// tRNS marks one grey or one colour as transparent. A palette is only a proposal for
		// screens with few colours.
		names = append(names, "tRNS")
	}
	return &chunkFilter{
		file:  bufio.NewReaderSize(file, 64<<10),
		names: names,
		left:  int64(len(pngSignature)),
	}
}

func (filter *chunkFilter) Read(p []byte) (int, error) {
	if filter.left == 0 {
		if err := filter.next(); err != nil {
			return 0, err
		}
	}
	n, err := filter.file.Read(p[:min(int64(len(p)), filter.left)])
	filter.left -= int64(n)
	return n, err
}

// next goes to the next chunk that counts.
func (filter *chunkFilter) next() error {
	for !filter.ended {
		head, err := filter.file.Peek(8)
		if err != nil && err != io.EOF {
			return err
		}
		if len(head) < 8 || string(head[4:]) == "IEND" {
			filter.file.Reset(strings.NewReader(pngEnd))
			filter.left, filter.ended = int64(len(pngEnd)), true
			return nil
		}
		// The length leaves out itself, the name and the checksum.
		size := int64(binary.BigEndian.Uint32(head)) + 12
		if name := string(head[4:]); slices.Contains(filter.names, name) {
			filter.name, filter.left = name, size
			return nil
		}
		if _, err := io.CopyN(io.Discard, filter.file, size); err != nil && err != io.EOF {
			return err
		}
	}
	return io.EOF
}

const (
	// mostChunks is more than any program writes before the samples, and mostExif as much as a JPEG has room for.
	mostChunks = 1000
	mostExif   = 64 << 10
)

// readPNGOrientation finds out how the camera was held. As in browsers, only Exif data before the samples count, the
// first ones if there are several, and none whose checksum is wrong.
func readPNGOrientation(file io.Reader) (int, error) {
	in := bufio.NewReader(file)
	if _, err := in.Discard(len(pngSignature)); err != nil {
		return upright, err
	}
	for range mostChunks {
		head, err := in.Peek(8)
		if err == io.EOF {
			break // Whoever decodes the samples finds out that there are none.
		} else if err != nil {
			return upright, err
		}
		size, name := int64(binary.BigEndian.Uint32(head)), string(head[4:])
		if name == "IDAT" || name == "eXIf" && size > mostExif {
			break
		}
		if name == "eXIf" {
			chunk := make([]byte, 8+size+4)
			if _, err := io.ReadFull(in, chunk); err != nil {
				return upright, err
			}
			if crc32.ChecksumIEEE(chunk[4:8+size]) != binary.BigEndian.Uint32(chunk[8+size:]) {
				break
			}
			return readOrientation(chunk[8 : 8+size]), nil
		}
		if _, err := io.CopyN(io.Discard, in, size+12); err != nil && err != io.EOF {
			return upright, err
		}
	}
	return upright, nil
}
