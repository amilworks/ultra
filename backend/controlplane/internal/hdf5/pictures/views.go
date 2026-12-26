package pictures

import (
	"fmt"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// BigDataViewer is a part of Fiji, and many programs for light-sheet microscopes write its files. They have
// one or more views, which can be channels, angles or places:
//
//	/s00/resolutions       how many samples one of each level covers, along x, y and z
//	/s00                   dataType, which older versions do not write
//	/t00000/s00/0/cells    the samples of a view at a time point, in a level, with the axes z, y, x
//
// What the views are and how far their samples lie apart is in a second file, which nobody has here.

// openViews describes the views in a file of BigDataViewer. It is nil if the file is something else.
func openViews(content *hdf5.File) (*File, error) {
	times, err := numbersIn(content, "/", "t%05d")
	if err != nil || len(times) == 0 {
		return nil, err
	}
	views, err := numbersIn(content, "/", "s%02d")
	if err != nil {
		return nil, err
	}
	file := &File{}
	for _, number := range views {
		view, err := openView(content, fmt.Sprintf("s%02d", number), times)
		switch {
		case skipped(err) != nil:
			return nil, err
		case err != nil || view == nil || len(file.Pictures) == maxPictures:
			file.IsIncomplete = true
		default:
			file.Pictures = append(file.Pictures, view)
		}
	}
	if len(file.Pictures) == 0 {
		return nil, nil // The names mean something else, or the samples are in other files.
	}
	return file, nil
}

// openView describes a view. It is nil if there are no samples at the first time point. The numbers of the
// time points are those of the recording, of which a file may have only a part.
func openView(content *hdf5.File, name string, times []int64) (*Picture, error) {
	object, err := content.Lookup("/" + name + "/resolutions")
	if err != nil || object == nil {
		return nil, err
	}
	value, err := object.Value()
	if err != nil {
		return nil, err
	}
	picture := &Picture{Path: "/" + name, Name: name, Size: [5]int64{int64(len(times)), 1}}
	picture.pathOf = func(level int, t, _ int64) string {
		return fmt.Sprintf("/t%05d/%s/%d/cells", times[t], name, level)
	}
	var levels []Level
	for scales := value.Numbers(); len(scales) >= 3 && len(levels) < maxLevels; scales = scales[3:] {
		dataset, err := stackAt(content, picture.pathOf(len(levels), 0, 0))
		if err != nil {
			return nil, err
		}
		if dataset == nil {
			break
		}
		level := picture.levelOf(dataset, [3]int64(dataset.Shape))
		level.Scale = [3]float64(scales[:3])
		if len(levels) == 0 {
			picture.stored = dataset.Number
		} else if dataset.Number != picture.stored || !level.isSmallerThan(&levels[len(levels)-1]) {
			break
		}
		levels = append(levels, level)
	}
	if len(levels) == 0 {
		return nil, nil
	}
	about, err := textsOf(content, "/"+name)
	if err != nil {
		return nil, err
	}
	picture.Number = picture.stored
	if picture.Number == samples.Int16 && about["dataType"] != "int16" {
		picture.Number = samples.Uint16 // Older versions write the numbers with a sign, and read them without.
	}
	picture.setLevels(levels)
	return picture, nil
}

// isSmallerThan reports whether a level is smaller than the one before along one axis at least, and larger
// along none. If its scale makes no sense, it is none.
func (level *Level) isSmallerThan(before *Level) bool {
	for _, scale := range level.Scale {
		if !(scale >= 1) || !tiff.IsStep(scale) {
			return false
		}
	}
	for axis := range level.Size {
		if level.Size[axis] > before.Size[axis] {
			return false
		}
	}
	return level.Size != before.Size
}
