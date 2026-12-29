package microscope

import (
	"bytes"
	"fmt"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// An ND2 file consists of chunks. Each begins with a mark, with how long its name and its content are,
// and with the name. A map at the end says where they are. Every frame is a chunk, in which the samples
// of all channels lie side by side.
const (
	nd2Mark      = 0x0ABECEDA
	nd2Signature = "ND2 FILE SIGNATURE CHUNK NAME01!"
	nd2MapName   = "ND2 FILEMAP SIGNATURE NAME 0001!"
	nd2MapEnd    = "ND2 CHUNK MAP SIGNATURE 0000001!"
	nd2FrameName = "ImageDataSeq|"

	// These chunks say how the frames are stored, what the first of them shows, and what the microscope
	// repeated.
	nd2Attributes = "ImageAttributesLV!"
	nd2First      = "ImageMetadataSeqLV|0!"
	nd2Experiment = "ImageMetadataLV!"

	nd2HeaderBytes = 16
	// nd2TimeBytes stand in front of the samples of a frame, and say when it was taken.
	nd2TimeBytes = 8
)

// nd2Map says where the chunks begin that are needed.
type nd2Map struct {
	attributes, first, experiment int64 // 0 if there is none

	frames map[int64]int64 // by the number of the frame
	last   int64           // the highest number of a frame, or -1
}

func (parser *parser) nd2() ([]*Picture, error) {
	if err := parser.checkND2Version(); err != nil {
		return nil, err
	}
	places, err := parser.nd2Map()
	if err != nil {
		return nil, err
	}
	attributes, err := parser.nd2Metadata(places.attributes, nd2Attributes, "SLxImageAttributes")
	if err != nil {
		return nil, err
	}
	first, err := parser.nd2Metadata(places.first, nd2First, "SLxPictureMetadata")
	if err != nil {
		return nil, err
	}
	frame, err := newND2Frame(attributes, first)
	if err != nil {
		return nil, err
	}
	var experiment nd2Group
	if places.experiment != 0 { // else there is a single frame
		if experiment, err = parser.nd2Metadata(places.experiment, nd2Experiment, "SLxExperiment"); err != nil {
			return nil, err
		}
	}
	order, err := newND2Order(experiment, places.last+1)
	if err != nil {
		return nil, err
	}
	pictures := make([]*Picture, len(order.positions))
	for position := range pictures {
		if pictures[position], err = parser.nd2Picture(places, frame, order, int64(position)); err != nil {
			return nil, err
		}
	}
	return pictures, nil
}

// checkND2Version refuses files of older programs, whose metadata is written in another way.
func (parser *parser) checkND2Version() error {
	signature, err := parser.nd2Chunk(0, nd2Signature)
	if err != nil {
		return err
	}
	version := fixedText(signature)
	major, _, _ := strings.Cut(strings.TrimPrefix(version, "Ver"), ".")
	if number, err := strconv.Atoi(major); err != nil || number < 3 {
		return unsupported(fmt.Sprintf("an ND2 file of version %.10q", version))
	}
	return nil
}

// fixedText reads a text that ends with a zero if it is shorter than its place.
func fixedText(raw []byte) string {
	text, _, _ := bytes.Cut(raw, []byte{0})
	return string(text)
}

// insideND2Chunk returns where the content of a chunk begins, and how long it is.
func insideND2Chunk(source until, at int64) (content, length int64, err error) {
	header := make([]byte, nd2HeaderBytes)
	if err := source.readFull(header, at); err != nil {
		return 0, 0, err
	}
	if little.Uint32(header) != nd2Mark {
		return 0, 0, damaged("a part is not where it should be")
	}
	return at + nd2HeaderBytes + int64(little.Uint32(header[4:])), int64(little.Uint64(header[8:])), nil
}

// nd2Chunk returns the content of a chunk, which has to have a name.
func (parser *parser) nd2Chunk(at int64, name string) ([]byte, error) {
	called, err := parser.bytes(at, nd2HeaderBytes+int64(len(name)))
	if err != nil {
		return nil, err
	}
	content, length, err := insideND2Chunk(parser.source, at)
	if err != nil {
		return nil, err
	}
	if string(called[nd2HeaderBytes:]) != name {
		return nil, damaged("a part has another name than it should")
	}
	return parser.bytes(content, length)
}

// nd2Map reads the map at the end of the file. It is written last, so a recording that broke off has
// none.
func (parser *parser) nd2Map() (*nd2Map, error) {
	const length = int64(len(nd2MapEnd) + 8)
	end, err := parser.bytes(parser.size-length, length)
	if err != nil {
		return nil, err
	}
	if string(end[:len(nd2MapEnd)]) != nd2MapEnd {
		return nil, damaged("it was never finished")
	}
	content, err := parser.nd2Chunk(int64(little.Uint64(end[len(nd2MapEnd):])), nd2MapName)
	if err != nil {
		return nil, err
	}
	places := &nd2Map{frames: map[int64]int64{}, last: -1}
	for !bytes.HasPrefix(content, []byte(nd2MapEnd)) {
		// A name ends with an exclamation mark. Behind it are the place and the size of the chunk.
		length := bytes.IndexByte(content, '!') + 1
		if length == 0 || len(content) < length+16 {
			return nil, damaged("the list of its parts is too short")
		}
		if err := places.add(string(content[:length]), int64(little.Uint64(content[length:]))); err != nil {
			return nil, err
		}
		content = content[length+16:]
	}
	if places.last < 0 {
		return nil, damaged("it has no frames")
	}
	return places, nil
}

func (places *nd2Map) add(name string, at int64) error {
	switch name {
	case nd2Attributes:
		places.attributes = at
	case nd2First:
		places.first = at
	case nd2Experiment:
		places.experiment = at
	}
	digits, isFrame := strings.CutPrefix(name, nd2FrameName)
	if !isFrame {
		return nil
	}
	number, err := strconv.ParseInt(strings.TrimSuffix(digits, "!"), 10, 64)
	if err != nil || number < 0 {
		return damaged("a frame has no number")
	}
	if number >= maxPlanes {
		return errPlanes
	}
	places.frames[number] = at
	places.last = max(places.last, number)
	return nil
}

// nd2Metadata reads the values of a chunk. All of them are in a single group.
func (parser *parser) nd2Metadata(at int64, name, group string) (nd2Group, error) {
	if at == 0 {
		return nil, damaged("a part of its metadata is missing")
	}
	content, err := parser.nd2Chunk(at, name)
	if err != nil {
		return nil, err
	}
	decoder := nd2Decoder{count: &parser.values}
	values, err := decoder.values(content, 1, 0)
	if err != nil {
		return nil, err
	}
	return values.get(group).group, nil
}

// nd2Frame is how the samples of a frame are stored.
type nd2Frame struct {
	number        samples.Number
	width, height int64
	channels      int64 // whose samples lie side by side
	row           int64 // bytes from a row to the next one
	packing       packing
	shown         []tiff.Channel
	// step has the micrometres between samples and between rows, or 0. In some scans the rows are not
	// beside each other but one after the other.
	step [2]float64
}

// newND2Frame finds out how the frames are stored, and what the first of them says about all.
func newND2Frame(attributes, first nd2Group) (*nd2Frame, error) {
	frame := &nd2Frame{
		width: attributes.whole("uiWidth"), height: attributes.whole("uiHeight"),
		channels: attributes.whole("uiComp"), row: attributes.whole("uiWidthBytes"),
	}
	switch attributes.whole("uiBpcInMemory") {
	case 8:
		frame.number = samples.Uint8
	case 16:
		frame.number = samples.Uint16
	case 32:
		frame.number = samples.Float32
	default:
		return nil, ErrNumbers
	}
	const notPacked = 2
	packing := attributes.whole("eCompression")
	if attributes.get("eCompression").name == "" {
		packing = notPacked
	}
	switch packing {
	case 0:
		frame.packing = deflated
	case notPacked:
		frame.packing = asItIs
	default:
		return nil, unsupported("an ND2 file with lossy frames")
	}
	if !fits(frame.width, frame.height, frame.channels, frame.number.Bytes()) {
		return nil, damaged("its frames have a wrong size")
	}
	shortest := frame.width * frame.channels * frame.number.Bytes()
	if frame.row == 0 {
		frame.row = shortest
	}
	if frame.row < shortest || !fits(frame.row, frame.height) {
		return nil, damaged("its frames have a wrong size")
	}
	const ofTime = 2 // which is what an axis can be too
	if first.whole("bCalibrated") == 1 && first.whole("ePictureXAxis") != ofTime {
		frame.step[0] = first.get("dCalibration").number
		if first.whole("ePictureYAxis") != ofTime {
			frame.step[1] = frame.step[0]
		}
	}
	return frame, frame.readChannels(first.get("sPicturePlanes").group)
}

// readChannels reads what the file says about the channels, which it calls planes.
func (frame *nd2Frame) readChannels(planes nd2Group) error {
	list := planes.get("sPlaneNew").group
	if list == nil {
		list = planes.get("sPlane").group
	}
	for _, plane := range list {
		if plane.group.whole("uiCompCount") > 1 {
			// It is not known in which order the colours are.
			return unsupported("an ND2 file from a camera for colours")
		}
		// Red is the lowest byte.
		color := max(plane.group.whole("uiColor"), 0)
		frame.shown = append(frame.shown, tiff.Channel{
			Name:  strings.TrimSpace(plane.group.text("sDescription")),
			Color: fmt.Sprintf("#%02x%02x%02x", color&0xff, color>>8&0xff, color>>16&0xff),
		})
	}
	if int64(len(frame.shown)) != frame.channels {
		frame.shown = nil
	}
	return nil
}

// nd2Picture makes the picture of a position of the stage.
func (parser *parser) nd2Picture(places *nd2Map, frame *nd2Frame, order *nd2Order, position int64) (*Picture, error) {
	size := [3]int64{order.times, frame.channels, order.slices}
	planes, err := parser.count(size, order.times*frame.channels*order.slices)
	if err != nil {
		return nil, err
	}
	picture := &Picture{Picture: tiff.Picture{
		Name:     order.positions[position],
		Size:     [5]int64{size[0], size[1], size[2], frame.height, frame.width},
		Number:   frame.number,
		Channels: frame.shown,
		Spacing:  micrometres([3]float64{frame.step[0], frame.step[1], order.depth}),
		Interval: seconds(order.seconds),
	}, locate: locateInND2}
	level := level{
		width: frame.width, height: frame.height,
		pieces: make([]piece, 0, planes), ends: make([]int32, 0, planes),
	}
	sample := frame.number.Bytes()
	for t := range size[0] {
		for c := range size[1] {
			for z := range size[2] {
				if at, ok := places.frames[order.frame(t, position, z)]; ok {
					level.pieces = append(level.pieces, piece{
						area: area{width: frame.width, height: frame.height},
						at:   at, first: c * sample, pixel: frame.channels * sample, row: frame.row,
						packing: frame.packing,
					})
				}
				level.endPlane()
			}
		}
	}
	picture.addLevel(level)
	return picture, nil
}

// locateInND2 finds the samples of a frame, behind the time at which it was taken.
func locateInND2(source until, piece *piece) (at, bytes int64, err error) {
	content, length, err := insideND2Chunk(source, piece.at)
	return content + nd2TimeBytes, length - nd2TimeBytes, err
}
