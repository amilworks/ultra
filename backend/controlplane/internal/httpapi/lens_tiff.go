package httpapi

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// lensSmallestBlock is how many bytes a strip, a tile or a piece must have to be kept. To keep track of
// one takes about 300 more, which nobody counts. From this size on that is less than a tenth. A file can
// have millions of smaller ones, and they are unpacked again within microseconds.
const lensSmallestBlock = 4 << 10

// lensBlocks are the decoded strips and tiles of one file.
type lensBlocks struct {
	engine  *lensEngine
	version string
}

func (blocks lensBlocks) Get(
	ctx context.Context, block tiff.BlockKey, size int64, decode func(context.Context) ([]byte, error),
) ([]byte, error) {
	if size < lensSmallestBlock {
		return decode(ctx)
	}
	return blocks.engine.kept(ctx, lensPartKey{version: blocks.version, block: block}, size, decode)
}

func (engine *lensEngine) openTIFF(ctx context.Context, source *lensSource) (*lensFile, error) {
	file, err := openLensList(ctx, engine, source, engine.layouts, describeLensTIFF, engine.tiffPicture)
	return file, lensTIFFError(err)
}

// partsOf says by what version the unpacked parts of a file are kept, and how to close it.
func (engine *lensEngine) partsOf(source *lensSource, version string, file io.Closer) (string, func() error) {
	if !source.isForList {
		return version, file.Close
	}
	// They are of no use once the small picture is drawn, and those of a long list would push out everything
	// that is kept for the people who look at pictures. One of them may be looking at this file.
	version += ":list"
	return version, func() error {
		engine.parts.Drop(func(key lensPartKey) bool { return key.version == version })
		return file.Close()
	}
}

// describeTIFF finds out what a file says about its pictures, even if nobody here can unpack them. There
// are none if it is no TIFF file, or of a kind that is not known.
func (engine *lensEngine) describeTIFF(ctx context.Context, source *lensSource) (*tiff.File, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, err
	}
	defer file.Close()
	version := lensVersion(source.digest, info, false)
	return engine.originals.find(ctx, version, source.isForList, func(ctx context.Context) (*tiff.File, error) {
		content, err := tiff.Describe(ctx, file, info.Size())
		if errors.Is(err, tiff.ErrDamaged) || errors.Is(err, tiff.ErrUnsupported) {
			return &tiff.File{}, nil // This is kept as well, because every part of a copy asks for it.
		}
		return content, err
	})
}

func describeLensTIFF(ctx context.Context, file io.ReaderAt, size int64) (*lensPictureList[tiff.Picture], error) {
	content, err := tiff.Open(ctx, file, size)
	if err != nil {
		return nil, err
	}
	return lensTIFFPictures(content), nil
}

// lensTIFFPictures describes what can be shown of the pictures in a file.
func lensTIFFPictures(content *tiff.File) *lensPictureList[tiff.Picture] {
	list := &lensPictureList[tiff.Picture]{}
	var refusal error
	largest, refused := int64(0), int64(0) // samples of a plane
	for i, inFile := range content.Pictures {
		plane := inFile.Size[3] * inFile.Size[4]
		picture, err := lensTIFFPicture(inFile)
		if err != nil {
			if i == 0 {
				return &lensPictureList[tiff.Picture]{refusal: err} // The others are labels and overviews of it.
			}
			if refusal == nil || plane > refused {
				refusal, refused = err, plane
			}
			continue
		}
		largest = max(largest, plane)
		list.add(inFile, picture)
	}
	if refused > largest {
		return &lensPictureList[tiff.Picture]{refusal: refusal} // Whoever opens the file wants to see this one.
	}
	if first := list.pictures[0]; refusal != nil && !slices.Contains(first.facts.Notes, tiff.NotePages) {
		first.facts.Notes = append(first.facts.Notes, tiff.NotePages)
	}
	return list
}

// tiffPicture returns a picture of the list so that it can be read from the open file.
func (engine *lensEngine) tiffPicture(
	file io.ReaderAt, version string, list *lensPictureList[tiff.Picture], number int,
) *lensPicture {
	picture, inFile := *list.pictures[number], list.inFile[number].From(file)
	picture.has = inFile.Has
	picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
		return lensTIFFError(inFile.Read(ctx, level, first, size, into, lensBlocks{engine, version}))
	}
	return &picture
}

// lensTIFFError says what an error of the TIFF reader means to the user.
func lensTIFFError(err error) error {
	switch {
	case errors.Is(err, tiff.ErrNumbers):
		return lensUnsupported(lensReasonDataType)
	case errors.Is(err, tiff.ErrBlocks):
		return lensUnsupported(lensReasonNoCoarseLevel)
	case errors.Is(err, tiff.ErrUnsupported):
		return lensUnsupported(lensReasonFormat)
	case errors.Is(err, tiff.ErrDamaged):
		return lensUnreadable(lensReasonDamaged)
	case errors.Is(err, tiff.ErrAbsent):
		return errLensAbsent
	}
	return err
}

func lensTIFFPicture(inFile *tiff.Picture) (*lensPicture, error) {
	picture := &lensPicture{number: inFile.Number, order: binary.LittleEndian, together: 1}
	if inFile.IsColor {
		picture.together = inFile.Size[1]
	}
	picture.setFacts(inFile)
	if len(inFile.Levels) > lensMaxLevels {
		picture.facts.Notes = append(picture.facts.Notes, lensNoteLevels)
	}
	for i, level := range inFile.Levels[:min(len(inFile.Levels), lensMaxLevels)] {
		shape := inFile.Size
		shape[3], shape[4] = level.Height, level.Width
		block := lensBlock{level.BlockWidth, level.BlockHeight, 1, level.BlockBytes}
		picture.grids = append(picture.grids, lensGrid{shape, picture.finestChunk(shape, block)})
		if level.IsPacked && level.BlockBytes > lensMaxBlockBytes {
			return nil, lensUnsupported(lensReasonNoCoarseLevel)
		}
		if level.IsPacked && i == 0 {
			picture.packed = &block
		}
	}
	return picture, picture.check()
}

// setFacts takes over what a file says about a picture beside its samples. Nothing is left of what was
// there before.
func (picture *lensPicture) setFacts(inFile *tiff.Picture) {
	picture.facts = lensFacts{
		Name: lensForeignName(inFile.Name), NoData: inFile.NoData, Notes: slices.Clone(inFile.Notes),
	}
	switch {
	case inFile.IsColor:
		picture.facts.Semantics = lensColour
	case lensAreStains(inFile):
		picture.facts.Semantics = lensIntensity
	}
	if inFile.Interval != nil {
		picture.facts.Time = &lensTime{Step: inFile.Interval.Step, Unit: inFile.Interval.Unit}
	}
	picture.setSpacing(inFile.Spacing)
	picture.setChannels(inFile)
}

// lensAreStains reports whether somebody has set the contrast of three channels of 8 bits. Without that they
// may be a photo, which is shown as it is. ImageJ writes a range for every channel, from 0 to 255 if nobody has
// touched it.
func lensAreStains(inFile *tiff.Picture) bool {
	isSet := func(channel tiff.Channel) bool {
		return channel.Range != [2]float64{} && channel.Range != [2]float64{0, 255}
	}
	return inFile.Size[1] == 3 && inFile.Number == samples.Uint8 && slices.ContainsFunc(inFile.Channels, isSet)
}

// setChannels says what the samples of each channel stand for, and how it is shown at first. A picture
// with too many of them is refused anyway, and a small file can claim as many as it has bytes.
func (picture *lensPicture) setChannels(inFile *tiff.Picture) {
	if inFile.Size[1] > lensMaxChannels {
		return
	}
	scale := tiff.Scale{Slope: 1}
	if inFile.Scale != nil {
		scale = *inFile.Scale
	}
	channels := make([]lensChannel, inFile.Size[1])
	for i := range channels {
		channel := &channels[i]
		channel.Inverted = inFile.IsNegative
		if inFile.Scale != nil {
			channel.Slope, channel.Intercept, channel.Unit = &scale.Slope, &scale.Intercept, scale.Unit
		}
		if i >= len(inFile.Channels) {
			continue
		}
		said := inFile.Channels[i]
		channel.Name, channel.Color = lensForeignName(said.Name), said.Color
		dark := scale.Slope*said.Range[0] + scale.Intercept
		if bright := scale.Slope*said.Range[1] + scale.Intercept; dark < bright {
			channel.Window = &[2]float64{dark, bright}
		}
	}
	picture.facts.Channels = lensKnownChannels(channels)
}
