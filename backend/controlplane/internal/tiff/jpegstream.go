package tiff

import (
	"bytes"
	"encoding/binary"
)

// The markers of a JPEG stream that matter here. Each comes after a byte 0xff. Most of them
// begin a segment, which has its length at the front.
const (
	jpegFirstFrame = 0xc0
	jpegHuffman    = 0xc4
	jpegLastFrame  = 0xcf
	jpegStart      = 0xd8
	jpegEnd        = 0xd9
	jpegScan       = 0xda
	jpegApp0       = 0xe0
)

// adobeMarker is a segment which says that the components are to be taken as they are.
var adobeMarker = []byte("\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00")

// jpegHeader is what the segments of a stream say that come before the samples.
type jpegHeader struct {
	isJFIF bool
	// frame has three bytes for each component: its name, how finely it is stored, and which
	// table of quantities it needs.
	frame []byte
}

// wholeJPEG makes a stream that Go's decoder takes: with the tables that all strips or tiles
// share, and with a marker for four components, which it refuses without one.
func wholeJPEG(packed, tables []byte) ([]byte, jpegHeader, error) {
	var header jpegHeader
	shared, _ := header.read(tables)
	own, samples := header.read(packed)
	components := len(header.frame) / 3
	if samples == nil || components == 0 {
		return nil, header, damaged("a strip or tile is no JPEG")
	}
	stream := make([]byte, 0, len(tables)+len(packed)+len(adobeMarker)+4)
	stream = append(stream, 0xff, jpegStart)
	stream = append(append(stream, shared...), own...)
	if components == 4 {
		stream = append(stream, adobeMarker...)
	}
	stream = append(stream, samples...)
	// Some programs forget the end. If samples are missing too, that is found out later.
	return append(stream, 0xff, jpegEnd), header, nil
}

// read goes through the segments of a stream. It returns those before the samples, and what
// begins with the samples, which is nil if there are none.
func (header *jpegHeader) read(stream []byte) (before, samples []byte) {
	stream, ok := bytes.CutPrefix(stream, []byte{0xff, jpegStart})
	for at := 0; ok && len(stream) >= at+4 && stream[at] == 0xff; {
		marker := stream[at+1]
		if marker == 0xff { // any number of these bytes may come before a marker
			at++
			continue
		}
		length := int(binary.BigEndian.Uint16(stream[at+2:]))
		if marker == jpegEnd || length < 2 || len(stream) < at+2+length {
			break
		}
		header.note(marker, stream[at+4:at+2+length])
		if marker == jpegScan {
			return stream[:at], stream[at:]
		}
		at += 2 + length
		before = stream[:at]
	}
	return before, nil
}

func (header *jpegHeader) note(marker byte, segment []byte) {
	switch {
	case marker == jpegApp0:
		header.isJFIF = header.isJFIF || bytes.HasPrefix(segment, []byte("JFIF\x00"))
	case marker >= jpegFirstFrame && marker <= jpegLastFrame && marker != jpegHuffman:
		if len(segment) > 6 {
			header.frame = segment[6 : 6+(len(segment)-6)/3*3]
		}
	}
}

// isFullColor reports whether all components are stored equally finely.
func (header *jpegHeader) isFullColor() bool {
	for i := 0; i < len(header.frame); i += 3 {
		if header.frame[i+1] != header.frame[1] {
			return false
		}
	}
	return true
}
