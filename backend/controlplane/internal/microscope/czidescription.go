package microscope

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// cziDescription is what a viewer needs of the metadata of a CZI file. Most of it is about the
// microscope.
type cziDescription struct {
	Channels []cziChannel `xml:"Metadata>Information>Image>Dimensions>Channels>Channel"`
	// Shown are the channels as they were on the screen, with the colours that somebody chose.
	Shown  []cziChannel `xml:"Metadata>DisplaySetting>Channels>Channel"`
	Scenes []struct {
		Index string `xml:"Index,attr"`
		Name  string `xml:"Name,attr"`
	} `xml:"Metadata>Information>Image>Dimensions>S>Scenes>Scene"`
	Seconds   string `xml:"Metadata>Information>Image>Dimensions>T>Positions>Interval>Increment"`
	Distances []struct {
		Axis   string `xml:"Id,attr"`
		Metres string `xml:"Value"`
	} `xml:"Metadata>Scaling>Items>Distance"`

	isWrong bool // it could not be read
	shown   map[string]cziChannel
}

type cziChannel struct {
	ID    string `xml:"Id,attr"`
	Name  string `xml:"Name,attr"`
	Color string `xml:"Color"`
}

// cziDescription reads the metadata. If they are wrong the samples can still be shown.
func (parser *parser) cziDescription(at int64) (*cziDescription, error) {
	description := &cziDescription{shown: map[string]cziChannel{}}
	if at == 0 {
		return description, nil
	}
	err := parser.readCZIDescription(at, description)
	if errors.Is(err, ErrDamaged) || errors.Is(err, ErrUnsupported) {
		return &cziDescription{isWrong: true}, nil
	} else if err != nil {
		return nil, err
	}
	for _, channel := range description.Shown {
		description.shown[channel.ID] = channel
	}
	return description, nil
}

func (parser *parser) readCZIDescription(at int64, into *cziDescription) error {
	at, length, err := parser.segment(at, cziMetadata)
	if err != nil {
		return err
	}
	const inFront = 256
	header, err := parser.bytes(at, 4)
	if err != nil {
		return err
	}
	if length -= inFront; length < 0 {
		return damaged("its description is too short")
	}
	return readXML(io.NewSectionReader(parser.source, at+inFront, min(int64(little.Uint32(header)), length)), into)
}

// describe says of a picture what the metadata do.
func (description *cziDescription) describe(picture *tiff.Picture, frame *cziFrame) {
	if description.isWrong {
		picture.Notes = append(picture.Notes, noteMetadata)
	}
	var steps [3]float64
	for _, distance := range description.Distances {
		if axis := strings.Index("XYZ", distance.Axis); axis >= 0 && len(distance.Axis) == 1 {
			steps[axis] = readNumber(distance.Metres) * 1e6
		}
	}
	picture.Spacing = micrometres(steps)
	picture.Interval = seconds(readNumber(description.Seconds))
	first, count := frame.first[1], frame.size[1]
	if frame.kind.channels != 1 || first < 0 || first+count > int64(len(description.Channels)) {
		return
	}
	for _, channel := range description.Channels[first : first+count] {
		shown := description.shown[channel.ID]
		picture.Channels = append(picture.Channels, tiff.Channel{
			Name:  cmp.Or(channel.Name, shown.Name),
			Color: cmp.Or(withoutOpacity(shown.Color), withoutOpacity(channel.Color)),
		})
	}
}

// names says which part of the file each picture is. If there is only one, it has no name. The file
// gives names to some of the scenes, such as the place on a plate. It counts them from 0, and people
// from 1.
func (description *cziDescription) names(groups [][]cziEntry) []string {
	var differs [len(cziApart)]bool
	for _, entries := range groups {
		for axis := range differs {
			differs[axis] = differs[axis] || entries[0].group[axis] != groups[0][0].group[axis]
		}
	}
	scenes := map[string]string{}
	for _, scene := range description.Scenes {
		scenes[scene.Index] = shortened(scene.Name)
	}
	names := make([]string, len(groups))
	for i, entries := range groups {
		var parts []string
		for axis, apart := range cziApart {
			if !differs[axis] {
				continue
			}
			index := entries[0].group[axis]
			part := fmt.Sprintf("%s %d", apart.name, int64(index)+1)
			if apart.letter == 'S' {
				part = cmp.Or(scenes[strconv.Itoa(int(index))], part)
			}
			parts = append(parts, part)
		}
		names[i] = strings.Join(parts, ", ")
	}
	return names
}

// withoutOpacity turns a colour such as "#FF00FF5B", which begins with its opacity, into "#00ff5b". It
// returns "" if the text is no colour.
func withoutOpacity(color string) string {
	digits, isColor := strings.CutPrefix(color, "#")
	if _, err := strconv.ParseUint(digits, 16, 32); err != nil || !isColor || len(digits) != 8 && len(digits) != 6 {
		return ""
	}
	return "#" + strings.ToLower(digits[len(digits)-6:])
}
