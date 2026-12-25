package httpapi

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// lensSmallestBlock is how many bytes a strip or tile must have to be kept. To keep track of one takes
// about 300 more, which nobody counts. From this size on that is less than a tenth. A file can have
// millions of smaller ones, and they are unpacked again within microseconds.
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
	file, info, err := source.open()
	if err != nil {
		return nil, err
	}
	version := lensVersion(source.digest, info)
	content, err := engine.layouts.find(ctx, version, func(ctx context.Context) (*tiff.File, error) {
		return tiff.Open(ctx, file, info.Size())
	})
	var pictures []*lensPicture
	if err == nil {
		pictures, err = engine.tiffPictures(file, version, content)
	}
	if err != nil {
		_ = file.Close()
		return nil, lensTIFFError(err)
	}
	return &lensFile{digest: source.digest, version: version, pictures: pictures, close: file.Close}, nil
}

// describeTIFF finds out what a file says about its pictures, even if nobody here can unpack them. There
// are none if it is no TIFF file, or of a kind that is not known.
func (engine *lensEngine) describeTIFF(ctx context.Context, source *lensSource) (*tiff.File, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, err
	}
	defer file.Close()
	version := lensVersion(source.digest, info) + ":described"
	return engine.layouts.find(ctx, version, func(ctx context.Context) (*tiff.File, error) {
		content, err := tiff.Describe(ctx, file, info.Size())
		if errors.Is(err, tiff.ErrDamaged) || errors.Is(err, tiff.ErrUnsupported) {
			return &tiff.File{}, nil // This is kept as well, because every part of a copy asks for it.
		}
		return content, err
	})
}

func (engine *lensEngine) tiffPictures(
	file io.ReaderAt, version string, content *tiff.File,
) ([]*lensPicture, error) {
	pictures := make([]*lensPicture, 0, len(content.Pictures))
	var refusal error
	largest, refused := int64(0), int64(0) // samples of a plane
	for i, inFile := range content.Pictures {
		plane := inFile.Size[3] * inFile.Size[4]
		picture, err := lensTIFFPicture(inFile)
		if err != nil {
			if i == 0 {
				return nil, err // The others are labels and overviews of it.
			}
			if refusal == nil || plane > refused {
				refusal, refused = err, plane
			}
			continue
		}
		// The list of the pictures outlives the file that it was read from.
		inFile := inFile.From(file)
		picture.has = inFile.Has
		picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
			return lensTIFFError(inFile.Read(ctx, level, first, size, into, lensBlocks{engine, version}))
		}
		largest = max(largest, plane)
		pictures = append(pictures, picture)
	}
	if refused > largest {
		return nil, refusal // Whoever opens the file wants to see this one.
	}
	if first := pictures[0]; refusal != nil && !slices.Contains(first.facts.Notes, tiff.NotePages) {
		first.facts.Notes = append(first.facts.Notes, tiff.NotePages)
	}
	return pictures, nil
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
		block := lensBlock{level.BlockWidth, level.BlockHeight, level.BlockBytes}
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
	picture.channels = nil
	picture.facts = lensFacts{
		Name: lensForeignName(inFile.Name), NoData: inFile.NoData, Notes: slices.Clone(inFile.Notes),
	}
	if inFile.IsColor {
		picture.facts.Semantics = lensColour
	}
	if inFile.Interval != nil {
		picture.facts.Time = &lensTime{Step: inFile.Interval.Step, Unit: inFile.Interval.Unit}
	}
	picture.setSpacing(inFile.Spacing)
	picture.setChannels(inFile)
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
	facts := make([]lensChannel, inFile.Size[1])
	isKnown := inFile.Scale != nil
	for i := range facts {
		if inFile.Scale != nil {
			facts[i] = lensChannel{Slope: &scale.Slope, Intercept: &scale.Intercept, Unit: scale.Unit}
		}
		if i >= len(inFile.Channels) {
			continue
		}
		dark := scale.Slope*inFile.Channels[i].Range[0] + scale.Intercept
		if bright := scale.Slope*inFile.Channels[i].Range[1] + scale.Intercept; dark < bright {
			facts[i].Window = &[2]float64{dark, bright}
			isKnown = true
		}
	}
	if isKnown {
		picture.facts.Channels = facts
	}
	named := inFile.Channels
	if inFile.IsNegative && len(named) == 0 {
		named = make([]tiff.Channel, inFile.Size[1])
	}
	for _, channel := range named {
		picture.channels = append(picture.channels, lensNamedChannel{
			Label:    lensForeignName(channel.Name),
			Color:    strings.TrimPrefix(channel.Color, "#"),
			Inverted: inFile.IsNegative,
		})
	}
}
