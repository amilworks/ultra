package httpapi

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// The platform makes a TIFF with tiles and levels of files that are large or come from the
// maker of a microscope, and writes down what is in it. The samples stay the same numbers, so
// the engine can show that copy where it does not read the file itself.

// findLensCopy returns the copy of a file that was made of exactly this content, and what the
// platform wrote down about it. The error is errNoDerivative if there is none.
func findLensCopy(
	root string, record resourceRecord, path string,
) (manifest derivativeManifest, copied string, err error) {
	manifest, copied, err = findDerivative(root, record, path)
	if err == nil && prefersBioioReader(record.OriginalName) && manifest.Producer.Reader != "bioio" {
		// Another reader may have understood the file differently.
		return manifest, "", errNoDerivative
	}
	return manifest, copied, err
}

// lensHasCopy reports whether a file has a copy. An error comes from the disk.
func lensHasCopy(root string, record resourceRecord, path string) (bool, error) {
	_, _, err := findLensCopy(root, record, path)
	if errors.Is(err, errNoDerivative) {
		return false, nil
	}
	return err == nil, err
}

// openCopy opens the copy of a file. The error is errNoDerivative if there is none.
func (engine *lensEngine) openCopy(ctx context.Context, source *lensSource) (*lensFile, error) {
	manifest, path, err := findLensCopy(source.uploadRoot, source.record, source.filePath())
	if err != nil {
		return nil, err
	}
	content, err := engine.describeTIFF(ctx, source)
	if err != nil {
		return nil, err
	}
	copied := *source
	copied.path = resourceDerivedDir + "/" + filepath.Base(path)
	copied.digest, copied.bytes = manifest.Artifact.SHA256, manifest.Artifact.SizeBytes
	file, err := engine.openTIFF(ctx, &copied)
	if err != nil {
		return nil, err
	}
	isOnlyOne := len(file.pictures) == 1
	picture, written := file.own(), manifest.Semantics
	original, isOther := picture.originalIn(content)
	switch source.format {
	case lensFormatTIFF, lensFormatPNG, lensFormatJPEG:
		written.Spacing = written.Spacing.withoutPrint()
	default:
		isOther = false // Other formats use the pages of a TIFF file in ways of their own.
	}
	err = lensUnsupported(lensReasonFormat)
	if isOnlyOne && picture.matches(written) && !isOther {
		if original != nil && original.Size != picture.grids[0].shape {
			picture.turn()
		}
		err = picture.describe(written, original)
	}
	if err != nil {
		_ = file.close()
		return nil, err
	}
	return file, nil
}

// own leaves a file its first picture only, which can be changed then. What a list says of a picture is also
// for all others who use the list.
func (file *lensFile) own() *lensPicture {
	picture := file.readable(0)
	picture.grids = slices.Clone(picture.grids)
	picture.facts.Notes, picture.facts.Channels = slices.Clone(picture.facts.Notes), slices.Clone(picture.facts.Channels)
	file.pictures, file.readable = []*lensPicture{picture}, nil
	return picture
}

// matches reports whether a copy has the shape and the kind of numbers that the file has.
func (picture *lensPicture) matches(original derivativeSemantics) bool {
	sizes := original.AxisSizes
	shape := [5]int64{int64(sizes.T), int64(sizes.C), int64(sizes.Z), int64(sizes.Y), int64(sizes.X)}
	number := original.DType
	if number == "float16" {
		number = "float32" // That is how the TIFF reader hands them out.
	}
	return picture.grids[0].shape == shape && picture.number.String() == number
}

// originalIn finds the picture of a TIFF file that a copy holds. There is none if nobody knows what is in
// the file, or if it has several that could be it. isOther means that it has nothing like the copy.
// That includes a scan whose 0 is white in only one of them: nobody knows whether its numbers were
// turned round as well.
//
// What the engine shows as depth may still be channels in the copy, because the program that writes it
// goes by the words in the file. Then the picture has another size than the copy.
func (picture *lensPicture) originalIn(content *tiff.File) (original *tiff.Picture, isOther bool) {
	isNegative := len(picture.facts.Channels) > 0 && picture.facts.Channels[0].Inverted
	shape := picture.grids[0].shape
	alike := 0
	for _, inFile := range content.Pictures {
		hasSize := inFile.Size == shape ||
			(slices.Contains(inFile.Notes, tiff.NoteDepth) && inFile.Size == channelsAsDepth(shape))
		if hasSize && inFile.Number == picture.number && inFile.IsNegative == isNegative {
			original = inFile
			alike++
		}
	}
	if alike > 1 {
		return nil, false
	}
	return original, alike == 0 && len(content.Pictures) > 0
}

// withoutPrint leaves out what is the resolution of a print. The platform takes it for a distance if it
// does not find another one.
func (spacing derivativePhysicalSpacing) withoutPrint() derivativePhysicalSpacing {
	x, y := spacing.X, spacing.Y
	read, _ := tiff.NewSpacing([3]float64{x.Value, y.Value}, [3]string{x.Unit, y.Unit})
	const micrometre = 1e6 // picometres
	if read != nil && max(x.Value, y.Value)*tiff.Picometres(read.Unit[0]) >= tiff.FinestPrint*micrometre {
		return derivativePhysicalSpacing{}
	}
	return spacing
}

// describe takes over what the original says about itself, because a copy may have lost it. What only
// the copy says is not from the file: the program that writes it gives the channels colours of
// its own. Without an original, there is what the platform wrote down.
func (picture *lensPicture) describe(written derivativeSemantics, original *tiff.Picture) error {
	picture.isAveraged = true // That is how the platform makes the levels of a copy.
	if original != nil {
		picture.setFacts(original)
	} else {
		picture.setWrittenFacts(written)
	}
	picture.facts.Notes = append(picture.facts.Notes, "file:converted")
	if scene := written.Scene; scene.Count > 1 {
		picture.facts.Notes = append(picture.facts.Notes, fmt.Sprintf("scene:%d/%d", scene.Index+1, scene.Count))
	}
	// Which levels are computed, and how much of the copy that needs, depends on the distances.
	return picture.check()
}

func (picture *lensPicture) setWrittenFacts(written derivativeSemantics) {
	x, y, z := written.Spacing.X, written.Spacing.Y, written.Spacing.Z
	spacing, isWhole := tiff.NewSpacing(
		[3]float64{x.Value, y.Value, z.Value}, [3]string{x.Unit, y.Unit, z.Unit},
	)
	picture.setSpacing(spacing)
	if !isWhole {
		picture.facts.Notes = append(picture.facts.Notes, tiff.NoteDistances)
	}
	channels := picture.facts.Channels
	if len(channels) != len(written.Channels) {
		channels = make([]lensChannel, len(written.Channels))
	}
	for i, channel := range written.Channels {
		channels[i].Name, channels[i].Color = lensForeignName(channel.Name), ""
	}
	picture.facts.Channels = lensKnownChannels(channels)
	picture.facts.Name = ""
}

// turn makes slices of the channels of a copy. Each of its chunks is a part of one plane, and stays so.
func (picture *lensPicture) turn() {
	for i := range picture.grids {
		picture.grids[i].shape = channelsAsDepth(picture.grids[i].shape)
	}
	read, has := picture.read, picture.has
	picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
		return read(ctx, level, channelsAsDepth(first), channelsAsDepth(size), into)
	}
	picture.has = func(t, c, z int64) bool { return has(t, z, c) }
}

// channelsAsDepth changes places between the second and the third of the axes t c z y x.
func channelsAsDepth(box [5]int64) [5]int64 {
	box[1], box[2] = box[2], box[1]
	return box
}
