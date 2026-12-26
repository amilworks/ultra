package pictures

import (
	"cmp"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// Imaris, a program for microscopy from Oxford Instruments, writes HDF5 files with this structure:
//
//	/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data    samples with the axes z, y, x
//	/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0         ImageSizeX, ImageSizeY, ImageSizeZ
//	/DataSetInfo/Image                                       ExtMin0 … ExtMax2, Unit
//	/DataSetInfo/Channel 0                                   Name, Color, ColorMode, ColorRange
//	/DataSetInfo/TimeInfo                                    TimePoint1, TimePoint2 …
//
// All that is said about the picture is in attributes, as text. Even numbers are, and each element has one
// character.

// openImaris describes the image in a file of Imaris. It is nil if the file is something else.
func openImaris(content *hdf5.File) (*File, error) {
	about, err := textsOf(content, "/")
	if err != nil || about["ImarisDataSet"] != "ImarisDataSet" {
		return nil, err
	}
	samplesIn := "/" + cmp.Or(about["DataSetDirectoryName"], "DataSet")
	picture := &Picture{Path: samplesIn}
	inChannel := func(level int, t, c int64) string {
		return fmt.Sprintf("%s/ResolutionLevel %d/TimePoint %d/Channel %d", samplesIn, level, t, c)
	}
	picture.pathOf = func(level int, t, c int64) string { return inChannel(level, t, c) + "/Data" }

	if picture.Size[0], err = countIn(content, samplesIn+"/ResolutionLevel 0", "TimePoint %d"); err != nil {
		return nil, err
	}
	if picture.Size[1], err = countIn(content, samplesIn+"/ResolutionLevel 0/TimePoint 0", "Channel %d"); err != nil {
		return nil, err
	}
	if picture.Size[1] > maxStackChannels {
		return nil, errOther
	}
	if err := picture.readImarisLevels(content, inChannel); err != nil {
		return nil, err
	}
	if err := picture.readImarisInfo(content, "/"+cmp.Or(about["DataSetInfoDirectoryName"], "DataSetInfo")); err != nil {
		return nil, err
	}
	// Further images are in groups with other names. Hardly any file has one.
	images, _ := strconv.Atoi(about["NumberOfDataSets"])
	return &File{Pictures: []*Picture{picture}, IsIncomplete: images > 1}, nil
}

// countIn is how many of these there are in a group: 0, 1 and so on, up to the first that is missing.
func countIn(content *hdf5.File, path, form string) (count int64, err error) {
	numbers, err := numbersIn(content, path, form)
	for _, number := range numbers {
		if number != count {
			break
		}
		count++
	}
	return count, err
}

// readImarisLevels finds out how large the levels are, and of which type the numbers. They are the same for
// each channel and time point.
func (picture *Picture) readImarisLevels(content *hdf5.File, inChannel func(level int, t, c int64) string) error {
	var levels []Level
	for len(levels) < maxLevels {
		level, isThere, err := picture.imarisLevel(content, len(levels), inChannel)
		if err != nil {
			return err
		}
		if !isThere || len(levels) > 0 && !level.isBelow(&levels[0], &levels[len(levels)-1]) {
			break
		}
		levels = append(levels, level)
	}
	if len(levels) == 0 {
		return ErrNone
	}
	picture.setLevels(levels)
	return nil
}

// imarisLevel describes a level by the first channel that has samples: of an empty one, Imaris leaves the
// array out. Of the largest level it looks at all of them, because they could have numbers of other types.
func (picture *Picture) imarisLevel(
	content *hdf5.File, number int, inChannel func(level int, t, c int64) string,
) (level Level, isThere bool, err error) {
	for c := range picture.Size[1] {
		dataset, err := stackAt(content, picture.pathOf(number, 0, c))
		if err != nil {
			return level, false, err
		}
		if dataset == nil {
			continue
		}
		if picture.Number == 0 {
			picture.Number, picture.stored = dataset.Number, dataset.Number
		}
		if dataset.Number != picture.stored {
			return level, false, errOther
		}
		if isThere {
			continue
		}
		// The array can be larger than the image, so that it has only whole pieces.
		about, err := textsOf(content, inChannel(number, 0, c))
		if err != nil {
			return level, false, err
		}
		size := [3]int64(dataset.Shape)
		for axis, letter := range []string{"Z", "Y", "X"} {
			if used, err := strconv.ParseInt(about["ImageSize"+letter], 10, 64); err == nil && used > 0 {
				size[axis] = min(used, size[axis])
			}
		}
		level, isThere = picture.levelOf(dataset, size), true
		if number > 0 {
			break
		}
	}
	return level, isThere, nil
}

// isBelow reports whether a level is smaller than the one before, and finds out by how much. Imaris halves
// an axis or leaves it as it is, and if the number of samples is odd, it leaves the last one out.
func (level *Level) isBelow(largest, before *Level) bool {
	isSmaller := false
	for i := range level.Scale {
		axis := 4 - i
		switch size, was := level.Size[axis], before.Size[axis]; size {
		case was:
			level.Scale[i] = before.Scale[i]
		case was / 2, (was + 1) / 2:
			level.Scale[i], isSmaller = 2*before.Scale[i], true
		default:
			if size > was {
				return false
			}
			level.Scale[i], isSmaller = float64(largest.Size[axis])/float64(size), true
		}
	}
	return isSmaller
}

// readImarisInfo reads how far samples and time points lie apart, and what the channels are.
func (picture *Picture) readImarisInfo(content *hdf5.File, path string) error {
	image, err := textsOf(content, path+"/Image")
	if err != nil {
		return err
	}
	var steps [3]float64
	for i := range steps {
		start, end := readNumbers(image[fmt.Sprintf("ExtMin%d", i)]), readNumbers(image[fmt.Sprintf("ExtMax%d", i)])
		if len(start) == 1 && len(end) == 1 {
			steps[i] = math.Abs(end[0]-start[0]) / float64(picture.Size[4-i])
		}
	}
	unit := cmp.Or(image["Unit"], "um")
	picture.Spacing, _ = tiff.NewSpacing(steps, [3]string{unit, unit, unit})

	times, err := textsOf(content, path+"/TimeInfo")
	if err != nil {
		return err
	}
	const form = "2006-01-02 15:04:05"
	start, noStart := time.Parse(form, times["TimePoint1"])
	end, noEnd := time.Parse(form, times[fmt.Sprintf("TimePoint%d", picture.Size[0])])
	if noStart == nil && noEnd == nil && picture.Size[0] > 1 {
		picture.Interval = tiff.NewInterval(end.Sub(start).Seconds()/float64(picture.Size[0]-1), "s")
	}

	isKnown := false
	channels := make([]tiff.Channel, picture.Size[1])
	for c := range channels {
		about, err := textsOf(content, fmt.Sprintf("%s/Channel %d", path, c))
		if err != nil {
			return err
		}
		channels[c] = imarisChannel(about, picture.Number)
		isKnown = isKnown || channels[c] != tiff.Channel{}
	}
	if isKnown {
		picture.Channels = channels
	}
	return nil
}

// imarisChannel takes over what a file says about a channel.
func imarisChannel(about map[string]string, number samples.Number) (channel tiff.Channel) {
	if name := about["Name"]; !strings.HasPrefix(name, "(name not specified") {
		channel.Name = shortened(name)
	}
	// The other mode is a table with a color for each number.
	if color := readNumbers(about["Color"]); len(color) == 3 && about["ColorMode"] != "TableColor" {
		channel.Color = "#"
		for _, part := range color {
			channel.Color += fmt.Sprintf("%02x", int(math.Round(255*min(max(part, 0), 1))))
		}
	}
	if shown := readNumbers(about["ColorRange"]); len(shown) == 2 && shown[0] < shown[1] {
		// If every number that there can be is in it, nobody has chosen it.
		isAll := shown[0] <= 0 && (number == samples.Uint8 && shown[1] >= math.MaxUint8 ||
			number == samples.Uint16 && shown[1] >= math.MaxUint16)
		if !isAll {
			channel.Range = [2]float64(shown)
		}
	}
	return channel
}

// readNumbers reads numbers with blanks between them. If one of them is none, there are none.
func readNumbers(text string) (numbers []float64) {
	const most = 4
	for part := range strings.FieldsSeq(text) {
		number, err := strconv.ParseFloat(part, 64)
		if err != nil || math.IsNaN(number) || math.IsInf(number, 0) || len(numbers) == most {
			return nil
		}
		numbers = append(numbers, number)
	}
	return numbers
}

// textsOf returns the attributes of an object as texts, also those that are a number. If there is no such
// object, there are none.
func textsOf(content *hdf5.File, path string) (map[string]string, error) {
	object, err := content.Lookup(path)
	if err != nil || object == nil {
		return nil, err
	}
	values, err := object.Attributes()
	if err != nil {
		return nil, err
	}
	texts := make(map[string]string, len(values))
	for _, value := range values {
		text := value.Characters()
		if text == "" && value.Count == 1 {
			whole, err := value.Texts()
			if skipped(err) != nil {
				return nil, err
			}
			text = strings.Join(whole, "")
			for _, number := range value.Numbers() {
				text = strconv.FormatFloat(number, 'f', -1, 64)
			}
		}
		if !utf8.ValidString(text) {
			// Then each byte is a letter, such as µ.
			letters := make([]rune, len(text))
			for i := range letters {
				letters[i] = rune(text[i])
			}
			text = string(letters)
		}
		texts[value.Name] = strings.TrimSpace(text)
	}
	return texts, nil
}
