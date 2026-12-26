package microscope

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// A LIF file begins with a text that describes all pictures: for each axis how many samples it has, and
// how many bytes further the next one is. Behind it are the samples of one picture after the other, in
// blocks with names. They are never packed.
const (
	lifMark = 0x70
	lifStar = 0x2A
)

// The axes, by their number in the file.
const (
	lifX          = 1
	lifY          = 2
	lifZ          = 3
	lifTime       = 4
	lifWavelength = 5
	lifTiles      = 10
)

// lifHeader is the text at the beginning.
type lifHeader struct {
	Version  string       `xml:"Version,attr"`
	Elements []lifElement `xml:"Element"`
}

// lifElement is a picture, or a folder of others, or both.
type lifElement struct {
	Name   string `xml:"Name,attr"`
	Memory struct {
		Block string `xml:"MemoryBlockID,attr"`
	} `xml:"Memory"`
	Channels []lifChannel `xml:"Data>Image>ImageDescription>Channels>ChannelDescription"`
	Axes     []lifAxis    `xml:"Data>Image>ImageDescription>Dimensions>DimensionDescription"`
	Children []lifElement `xml:"Children>Element"`
}

type lifChannel struct {
	Kind  string `xml:"DataType,attr"`   // 1 for floating point numbers
	Bits  string `xml:"Resolution,attr"` // that the detector had
	Tag   string `xml:"ChannelTag,attr"` // 1, 2 and 3 for red, green and blue
	Color string `xml:"LUTName,attr"`
	First string `xml:"BytesInc,attr"` // where its first sample lies
}

type lifAxis struct {
	Kind   string `xml:"DimID,attr"`
	Count  string `xml:"NumberOfElements,attr"`
	Origin string `xml:"Origin,attr"`
	Length string `xml:"Length,attr"`   // from the first sample to the last one
	Step   string `xml:"BytesInc,attr"` // from a sample to the next one
}

// lifBlock is where the samples of a picture lie.
type lifBlock struct{ at, bytes int64 }

func (parser *parser) lif() ([]*Picture, error) {
	at, bytes, err := parser.lifText(8)
	if err != nil {
		return nil, err
	}
	var header lifHeader
	letters := &utf16Letters{source: io.NewSectionReader(parser.source, at, bytes)}
	if err := readXML(letters, &header); err != nil {
		return nil, err
	}
	blocks, err := parser.lifBlocks(at+bytes, header.Version)
	if err != nil {
		return nil, err
	}
	found := &lifPictures{parser: parser, blocks: blocks}
	for i, file := range header.Elements { // There is one, which stands for the file.
		pictures := file.Children
		if len(file.Axes) > 0 {
			pictures = header.Elements[i : i+1]
		}
		for j := range pictures {
			if err := found.add(&pictures[j], ""); err != nil {
				return nil, err
			}
		}
	}
	return found.result()
}

// lifText returns where a text begins, and how long it is. In front of it are a star and how many letters
// it has, each of which takes two bytes.
func (parser *parser) lifText(star int64) (at, bytes int64, err error) {
	header, err := parser.bytes(star, 5)
	if err != nil {
		return 0, 0, err
	}
	if header[0] != lifStar {
		return 0, 0, damaged("a part is not where it should be")
	}
	at, bytes = star+5, 2*int64(little.Uint32(header[1:]))
	if bytes > parser.size-at {
		return 0, 0, damaged("it ends too early")
	}
	return at, bytes, nil
}

// lifBlocks goes from one block to the next. If the file ends too early, those in front of the end are
// still all right.
func (parser *parser) lifBlocks(at int64, version string) (map[string]lifBlock, error) {
	blocks := map[string]lifBlock{}
	for at < parser.size {
		name, block, err := parser.lifBlock(at, version)
		if errors.Is(err, ErrDamaged) {
			break
		} else if err != nil {
			return nil, err
		}
		if len(blocks) == maxPlanes {
			return nil, errPlanes
		}
		if _, isThere := blocks[name]; isThere {
			return nil, damaged("two parts have the same name")
		}
		blocks[name] = block
		at = block.at + block.bytes
	}
	return blocks, nil
}

// lifBlock reads what is in front of a block: how long it is, in 4 or 8 bytes, and its name.
func (parser *parser) lifBlock(at int64, version string) (name string, block lifBlock, err error) {
	sizeBytes := int64(8)
	if version == "1" {
		sizeBytes = 4
	}
	header, err := parser.bytes(at, 9+sizeBytes)
	if err != nil {
		return "", block, err
	}
	if little.Uint32(header) != lifMark || header[8] != lifStar {
		return "", block, damaged("a part is not where it should be")
	}
	if sizeBytes == 4 {
		block.bytes = int64(little.Uint32(header[9:]))
	} else {
		block.bytes = int64(little.Uint64(header[9:]))
	}
	const longest = 4096 // Names are no longer than a line.
	start, length, err := parser.lifText(at + 9 + sizeBytes)
	if err != nil {
		return "", block, err
	}
	raw, err := parser.bytes(start, min(length, longest))
	if err != nil {
		return "", block, err
	}
	block.at = start + length
	if block.bytes < 0 || block.bytes > parser.size-block.at {
		return "", block, damaged("it ends too early")
	}
	return decodeUTF16(raw), block, nil
}

// lifPictures collects the pictures of a file. One that cannot be read is left out, because the others
// have nothing to do with it.
type lifPictures struct {
	parser *parser
	blocks map[string]lifBlock

	read             []*Picture
	refusal          error
	largest, leftOut float64 // samples of a picture
}

// add adds the pictures of an element and of those inside of it. The folders that they are in are part
// of their names.
func (found *lifPictures) add(element *lifElement, folder string) error {
	name := shortened(folder + element.Name)
	if len(element.Axes) > 0 {
		size := 1.0
		for _, axis := range element.Axes {
			size *= max(readNumber(axis.Count), 1)
		}
		pictures, err := found.parser.lifPictures(element, found.blocks, name)
		switch {
		case err == nil:
			found.read = append(found.read, pictures...)
			found.largest = max(found.largest, size)
		case !errors.Is(err, ErrDamaged) && !errors.Is(err, ErrUnsupported):
			return err
		case found.refusal == nil || size > found.leftOut:
			found.refusal, found.leftOut = err, size
		}
		if len(found.read) > maxPictures {
			return errPictures
		}
	}
	for i := range element.Children {
		if err := found.add(&element.Children[i], name+"/"); err != nil {
			return err
		}
	}
	return nil
}

func (found *lifPictures) result() ([]*Picture, error) {
	if found.leftOut > found.largest {
		return nil, found.refusal // Whoever opens the file wants to see this one.
	}
	if len(found.read) == 0 {
		return nil, unsupported("a LIF file without pictures")
	}
	if found.refusal != nil {
		found.read[0].Notes = append(found.read[0].Notes, tiff.NotePages)
	}
	if len(found.read) == 1 {
		found.read[0].Name = "" // The picture is the whole file.
	}
	return found.read, nil
}

// lifLine is an axis with its numbers read.
type lifLine struct {
	kind, count, step int64
	origin, apart     float64 // where the first sample lies, and how far the next one is
}

// rank says which of several axes with the same step comes first. The next sample along an axis with a
// single one would be where that of the next axis is.
func (line lifLine) rank() int {
	switch {
	case line.kind == lifX:
		return 0
	case line.count == 1:
		return 1
	}
	return 2
}

// lifLines returns the axes of a picture. The samples of a row lie closest together, and then the rows.
// Axes that have a single sample are left out if there are enough others.
func lifLines(axes []lifAxis) ([]lifLine, error) {
	lines := make([]lifLine, 0, len(axes)+1)
	for _, axis := range axes {
		line := lifLine{
			kind: lifWhole(axis.Kind), count: lifWhole(axis.Count), step: lifWhole(axis.Step),
			origin: readNumber(axis.Origin),
		}
		if line.kind < 0 || line.count < 1 || line.step < 0 || !fits(line.count, max(line.step, 1)) {
			return nil, damaged("a picture has a wrong size")
		}
		if line.count > 1 {
			line.apart = math.Abs(readNumber(axis.Length)) / float64(line.count-1)
		} else if line.kind != lifX && (line.kind != lifY || line.step == 0) {
			continue
		}
		lines = append(lines, line)
	}
	slices.SortStableFunc(lines, func(a, b lifLine) int {
		return cmp.Or(cmp.Compare(a.step, b.step), cmp.Compare(a.rank(), b.rank()))
	})
	if len(lines) == 0 || lines[0].kind != lifX {
		return nil, unsupported("a LIF picture without rows")
	}
	if len(lines) == 1 {
		lines = append(lines, lifLine{kind: lifY, count: 1, step: lines[0].count * lines[0].step})
	}
	return lines, nil
}

// lifCube is how the samples of a picture are stored.
type lifCube struct {
	number samples.Number
	// across and down are the axes of a plane. In some scans the rows are not beside each other but one
	// below the other, or the same one again and again. The others have one sample if the picture lacks
	// them.
	across, down                  lifLine
	depth, time, wavelength, tile lifLine
	channels                      []lifChannel
	first                         []int64 // where the first sample of each channel lies
}

func newLIFCube(element *lifElement) (*lifCube, error) {
	lines, err := lifLines(element.Axes)
	if err != nil {
		return nil, err
	}
	single := lifLine{count: 1}
	cube := &lifCube{
		across: lines[0], down: lines[1], depth: single, time: single, wavelength: single, tile: single,
		channels: element.Channels,
	}
	for _, line := range lines[2:] {
		var place *lifLine
		switch line.kind {
		case lifY, lifZ:
			place = &cube.depth
		case lifTime:
			place = &cube.time
		case lifWavelength:
			place = &cube.wavelength
		case lifTiles:
			place = &cube.tile
		}
		if place == nil || place.count > 1 {
			return nil, unsupported(fmt.Sprintf("a LIF picture with an axis of kind %d", line.kind))
		}
		*place = line
	}
	for _, channel := range cube.channels {
		first := lifWhole(channel.First)
		if first < 0 {
			return nil, damaged("a channel is in no place")
		}
		cube.first = append(cube.first, first)
	}
	return cube, cube.readNumber()
}

// readNumber finds out of what kind the samples are, which has to be the same in all channels.
func (cube *lifCube) readNumber() error {
	if len(cube.channels) == 0 {
		return damaged("a picture has no channels")
	}
	for i, channel := range cube.channels {
		number := channel.number()
		if number == 0 || i > 0 && number != cube.number {
			return ErrNumbers
		}
		cube.number = number
	}
	return nil
}

// number is the kind that the samples of a channel are of, or 0 if nobody knows it. The detector may
// have had fewer bits than are stored.
func (channel *lifChannel) number() samples.Number {
	bits := lifWhole(channel.Bits)
	switch isFloat := channel.Kind == "1"; {
	case isFloat && bits == 32:
		return samples.Float32
	case isFloat && bits == 64:
		return samples.Float64
	case isFloat || bits < 1 || bits > 32:
		return 0
	case bits <= 8:
		return samples.Uint8
	case bits <= 16:
		return samples.Uint16
	}
	return samples.Uint32
}

// isIn reports whether all samples lie in a block, and those of a row in front of the next row.
func (cube *lifCube) isIn(block lifBlock) bool {
	sample := cube.number.Bytes()
	last := slices.Max(cube.first)
	for _, line := range [...]lifLine{cube.across, cube.down, cube.depth, cube.time, cube.wavelength, cube.tile} {
		last += (line.count - 1) * line.step
	}
	return last >= 0 && last <= block.bytes-sample && cube.across.step >= sample &&
		cube.down.step >= (cube.across.count-1)*cube.across.step+sample
}

// lifPictures reads an element. Each of the tiles of a scan is a picture, because the file does not say
// here how they have to be put together.
func (parser *parser) lifPictures(element *lifElement, blocks map[string]lifBlock, name string) ([]*Picture, error) {
	cube, err := newLIFCube(element)
	if err != nil {
		return nil, err
	}
	block, ok := blocks[element.Memory.Block]
	if !ok {
		return nil, damaged("the samples of a picture are missing")
	}
	if !cube.isIn(block) {
		return nil, damaged("a picture is larger than its samples")
	}
	if cube.tile.count > maxPictures {
		return nil, errPictures
	}
	pictures := make([]*Picture, cube.tile.count)
	for tile := range pictures {
		picture, err := parser.lifPicture(cube, block.at+int64(tile)*cube.tile.step)
		if err != nil {
			return nil, err
		}
		picture.Name = name
		if len(pictures) > 1 {
			picture.Name = fmt.Sprintf("%s, tile %d", name, tile+1)
		}
		pictures[tile] = picture
	}
	return pictures, nil
}

// lifPicture makes the picture whose samples begin at a place of the file.
func (parser *parser) lifPicture(cube *lifCube, at int64) (*Picture, error) {
	channels := int64(len(cube.channels))
	size := [3]int64{cube.time.count, cube.wavelength.count * channels, cube.depth.count}
	planes, err := parser.count(size, 0)
	if err != nil {
		return nil, err
	}
	picture := &Picture{Picture: tiff.Picture{
		Size:    [5]int64{size[0], size[1], size[2], cube.down.count, cube.across.count},
		Number:  cube.number,
		IsColor: cube.isColor(),
	}}
	cube.describe(&picture.Picture)
	level := level{
		width: cube.across.count, height: cube.down.count,
		pieces: make([]piece, 0, planes), ends: make([]int32, 0, planes),
	}
	for t := range size[0] {
		for c := range size[1] {
			for z := range size[2] {
				plane := piece{
					area: area{width: level.width, height: level.height},
					at: at + t*cube.time.step + c/channels*cube.wavelength.step + cube.first[c%channels] +
						z*cube.depth.step,
					pixel: cube.across.step, row: cube.down.step,
				}
				plane.bytes = plane.needed(cube.number.Bytes())
				level.pieces = append(level.pieces, plane)
				level.endPlane()
			}
		}
	}
	picture.addLevel(level)
	return picture, nil
}

// isColor reports whether the channels are the colours of a camera.
func (cube *lifCube) isColor() bool {
	return cube.wavelength.count == 1 && len(cube.channels) == 3 &&
		cube.channels[0].Tag == "1" && cube.channels[1].Tag == "2" && cube.channels[2].Tag == "3"
}

// lifColors are the colours in which channels are shown, by their names in the file.
var lifColors = map[string]string{
	"Red": "#ff0000", "Green": "#00ff00", "Blue": "#0000ff", "Cyan": "#00ffff", "Magenta": "#ff00ff",
	"Yellow": "#ffff00", "Gray": "#ffffff", "Grey": "#ffffff",
}

// describe says of a picture what the file does.
func (cube *lifCube) describe(picture *tiff.Picture) {
	const micrometre, nanometre = 1e6, 1e9 // in a metre
	steps := [3]float64{cube.across.apart * micrometre, 0, cube.depth.apart * micrometre}
	if cube.down.kind != lifTime {
		steps[1] = cube.down.apart * micrometre
	}
	picture.Spacing = micrometres(steps)
	picture.Interval = seconds(cube.time.apart)
	if picture.IsColor {
		return
	}
	for wavelength := range cube.wavelength.count {
		name := ""
		if cube.wavelength.count > 1 {
			name = fmt.Sprintf("%.0f nm", (cube.wavelength.origin+float64(wavelength)*cube.wavelength.apart)*nanometre)
		}
		for _, channel := range cube.channels {
			picture.Channels = append(picture.Channels, tiff.Channel{Name: name, Color: lifColors[channel.Color]})
		}
	}
}

// lifWhole reads a whole number that is not below zero, or returns -1.
func lifWhole(text string) int64 {
	number, err := strconv.ParseInt(text, 10, 64)
	if err != nil || number < 0 {
		return -1
	}
	return number
}
