package raster

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"io"
	"slices"
)

// The segments of a JPEG file begin with 0xff and one of these markers.
const (
	jpegHeader      = 0xc0 // of the picture, in the first of the three forms that the decoder knows
	jpegProgressive = 0xc2 // the last of the three
	jpegRestart     = 0xd0 // the first of eight, which stand between samples and have no content
	jpegStart       = 0xd8 // of the picture, without content
	jpegEnd         = 0xd9
	jpegScan        = 0xda
	jpegTable       = 0xdb
	jpegExif        = 0xe1
)

// segments goes through a JPEG file from one marker to the next.
type segments struct {
	file    *bufio.Reader
	marker  byte
	content []byte // It is overwritten by the next segment.
}

func newSegments(in io.Reader) *segments {
	return &segments{file: bufio.NewReader(in)}
}

// next goes to the next segment, past the samples of a scan if there are any. It returns false at
// the end, and also where the file is broken, because the decoder gets there as well.
func (segments *segments) next() bool {
	marker, err := segments.nextMarker()
	segments.marker, segments.content = marker, segments.content[:0]
	if err != nil || marker == jpegEnd {
		return false
	}
	if jpegRestart <= marker && marker <= jpegStart {
		return true
	}
	var length [2]byte // It counts itself.
	if _, err := io.ReadFull(segments.file, length[:]); err != nil {
		return false
	}
	size := max(int(binary.BigEndian.Uint16(length[:]))-len(length), 0)
	segments.content = slices.Grow(segments.content, size)[:size]
	_, err = io.ReadFull(segments.file, segments.content)
	return err == nil
}

// nextMarker passes over whatever stands before the next marker, as the decoder does.
func (segments *segments) nextMarker() (byte, error) {
	for {
		_, err := segments.file.ReadSlice(0xff)
		if err == bufio.ErrBufferFull {
			continue
		}
		next := byte(0xff) // It may be repeated.
		for err == nil && next == 0xff {
			next, err = segments.file.ReadByte()
		}
		if err != nil || next != 0 { // A 0 says that the 0xff belongs to the samples.
			return next, err
		}
	}
}

// jpegFacts is what the decoder does not tell about a file.
type jpegFacts struct {
	orientation   int  // how the camera was held
	isProgressive bool // the samples come in many scans
	// Every blocks[0] blocks of pixels are stored in blocks[1] blocks of samples. In most photos those
	// are 4 in 6, because four pixels share their two samples of colour.
	blocks [2]int64
}

// readSegments looks into the segments before the samples for the facts, and for the name of a
// coding that the decoder does not know.
func readSegments(in io.Reader) (jpegFacts, error) {
	facts := jpegFacts{blocks: [2]int64{1, 3}}
	for segments := newSegments(in); segments.next() && segments.marker != jpegScan; {
		if coding := unknownCoding(segments.marker, segments.content); coding != "" {
			return jpegFacts{}, unsupported(coding)
		}
		if jpegHeader <= segments.marker && segments.marker <= jpegProgressive {
			facts.isProgressive = segments.marker == jpegProgressive
			facts.blocks = sharedBlocks(segments.content)
		}
		if segments.marker == jpegExif && facts.orientation == 0 {
			if exif, ok := bytes.CutPrefix(segments.content, []byte("Exif\x00\x00")); ok {
				facts.orientation = readOrientation(exif)
			}
		}
	}
	facts.orientation = max(facts.orientation, upright)
	return facts, nil
}

// sharedBlocks reads from the header of a picture how many blocks each channel has across and down
// in one unit. The channel with the most has a sample for every pixel.
func sharedBlocks(header []byte) (blocks [2]int64) {
	const channels, size = 6, 3
	for at := channels; at+size <= len(header); at += size {
		inUnit := int64(header[at+1]>>4) * int64(header[at+1]&15)
		blocks[0], blocks[1] = max(blocks[0], inUnit), blocks[1]+inUnit
	}
	if len(header) == channels+size || blocks[0] == 0 {
		return [2]int64{1, 1}
	}
	return blocks
}

// unknownCoding names the way in which the samples are coded, if a segment announces one that the
// decoder does not know.
func unknownCoding(marker byte, content []byte) string {
	switch marker {
	case 0xc3, 0xc7:
		return "lossless JPEG"
	case 0xc5, 0xc6:
		return "hierarchical JPEG"
	case 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf:
		return "arithmetic coding"
	case 0xf7:
		return "JPEG-LS"
	}
	if jpegHeader <= marker && marker <= jpegProgressive && bytes.HasPrefix(content, []byte{12}) {
		return "12 bits"
	}
	return ""
}
