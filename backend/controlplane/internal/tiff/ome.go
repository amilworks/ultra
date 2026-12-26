package tiff

import (
	"bytes"
	"cmp"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// maxDescription is how much of a description is looked at. The part about the planes comes
// before the notes of the microscope, which can have many megabytes.
const maxDescription = 256 << 20

// omeImage is a picture as OME-XML describes it.
type omeImage struct {
	name          string
	width, height int64
	size          [3]int64 // t, c and z, where the samples of a pixel count as channels
	order         string   // of the axes, such as "XYZCT"
	number        string   // the type of the samples
	channels      []omeChannel
	data          []omeData
	spacing       *Spacing
	isMeasured    bool // the units of all its distances are known
	interval      *Interval
}

type omeChannel struct {
	Channel
	perPixel int64 // how many samples of a pixel it has, or 0 if it does not say
}

// omeData says where planes are that follow each other, both in the picture and in the file.
type omeData struct {
	first       [3]int64 // t, c and z of the first one
	page        int64    // of the first one, or -1 if it does not say
	count       int64    // or 0 if it does not say
	isElsewhere bool     // they are in another file
}

// omeReader reads a description. Files that belong together carry the same description, and
// know themselves in it by their identifier.
type omeReader struct {
	*elements
	itself string
	isSure bool // the file says itself what its identifier is
	parts  int  // how many channels and groups of planes were read
}

// omeImages reads a description in OME-XML. It returns nil if the text is something else.
func (parser *parser) omeImages(description entry) ([]omeImage, error) {
	length := min(description.count, maxDescription)
	reader := omeReader{elements: newElements(io.NewSectionReader(parser.source, description.at, length))}
	start, err := reader.text.Peek(16)
	if err != nil && err != io.EOF {
		return nil, err
	}
	if !bytes.HasPrefix(bytes.TrimLeft(start, "\ufeff \t\r\n"), []byte("<")) {
		return nil, nil
	}
	if !reader.child(0) || reader.name() != "OME" {
		return nil, reader.failure()
	}
	reader.itself = reader.attribute("UUID")
	reader.isSure = reader.itself != ""
	var images []omeImage
	for reader.child(1) {
		name := reader.name()
		if name == "Image" {
			if len(images) == maxPictures {
				return nil, errMetadata
			}
			images = append(images, reader.image())
		} else if len(images) > 0 && (name == "StructuredAnnotations" || name == "ROI") {
			return images, nil
		}
	}
	if reader.err == errXML || len(images) == 0 {
		return nil, cmp.Or(reader.failure(), errMetadata)
	}
	return images, reader.err
}

// failure returns the error of the reader of the file, if there was one.
func (reader *omeReader) failure() error {
	if reader.err == errXML {
		return nil
	}
	return reader.err
}

func (reader *omeReader) image() omeImage {
	image := omeImage{name: reader.attribute("Name")}
	for reader.child(2) {
		if reader.name() == "Pixels" {
			reader.pixels(&image)
		}
	}
	return image
}

func (reader *omeReader) pixels(image *omeImage) {
	image.width, image.height = reader.integer("SizeX", 0), reader.integer("SizeY", 0)
	image.size = [3]int64{reader.integer("SizeT", 0), reader.integer("SizeC", 0), reader.integer("SizeZ", 0)}
	image.order = reader.attribute("DimensionOrder")
	image.number = reader.attribute("Type")
	image.spacing, image.isMeasured = NewSpacing(
		[3]float64{reader.distance("PhysicalSizeX"), reader.distance("PhysicalSizeY"), reader.distance("PhysicalSizeZ")},
		[3]string{reader.unit("PhysicalSizeX", "\u00b5m"), reader.unit("PhysicalSizeY", "\u00b5m"), reader.unit("PhysicalSizeZ", "\u00b5m")},
	)
	image.interval = NewInterval(reader.distance("TimeIncrement"), reader.unit("TimeIncrement", "s"))
	for reader.child(3) {
		switch reader.name() {
		case "Channel":
			image.channels = append(image.channels, omeChannel{
				Channel:  Channel{Name: reader.attribute("Name"), Color: omeColor(reader.attribute("Color"))},
				perPixel: reader.integer("SamplesPerPixel", 0),
			})
			reader.count()
		case "TiffData":
			image.data = append(image.data, reader.planes())
			reader.count()
		}
	}
}

// count notes that a description has one part more. It cannot have more than there may be pages.
func (reader *omeReader) count() {
	if reader.parts++; reader.parts > maxPages {
		reader.fail(errXML)
	}
}

func (reader *omeReader) planes() omeData {
	data := omeData{
		first: [3]int64{reader.integer("FirstT", 0), reader.integer("FirstC", 0), reader.integer("FirstZ", 0)},
		page:  reader.integer("IFD", -1),
		// The older name of the attribute is NumPlanes.
		count: reader.integer("PlaneCount", reader.integer("NumPlanes", 0)),
	}
	for reader.child(4) {
		if reader.name() != "UUID" {
			continue
		}
		identifier := reader.content()
		if reader.itself == "" {
			reader.itself = identifier
		}
		data.isElsewhere = identifier != "" && !strings.EqualFold(identifier, reader.itself)
		if data.isElsewhere && !reader.isSure {
			reader.fail(errXML)
		}
	}
	return data
}

// integer returns a whole number from 0 on. Anything else makes the description useless.
func (reader *omeReader) integer(name string, otherwise int64) int64 {
	text := reader.attribute(name)
	if text == "" {
		return otherwise
	}
	number, err := strconv.ParseInt(text, 10, 64)
	if err != nil || number < 0 {
		reader.fail(errXML)
	}
	return number
}

func (reader *omeReader) distance(name string) float64 {
	number, _ := strconv.ParseFloat(reader.attribute(name), 64)
	return number
}

func (reader *omeReader) unit(name, otherwise string) string {
	if unit := reader.attribute(name + "Unit"); unit != "" {
		return unit
	}
	return otherwise
}

// omeColor turns a colour into the form that is usual for pages in a browser. In OME-XML it is
// a number with a sign, whose bytes are red, green, blue and opacity.
func omeColor(text string) string {
	number, err := strconv.ParseInt(text, 10, 64)
	if err != nil {
		return ""
	}
	return fmt.Sprintf("#%06x", uint32(number)>>8)
}
