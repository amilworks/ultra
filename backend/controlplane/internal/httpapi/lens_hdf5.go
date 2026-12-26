package httpapi

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"regexp"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5/pictures"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// An HDF5 file holds arrays, and the package pictures finds those that can be shown. There is no converted
// copy of such a file. The previous viewer shows what is refused here, such as a file with only tables,
// and lists everything that is in a file.
//
// The files of Imaris are HDF5 files, too. The platform makes copies of those, as of all files of microscopes.

// lensHDF5Name is how the names of these files end, as is_hdf5_data_file in imaging/hdf5.py has it. A series
// can have a number behind it. The tables of single cells, .h5ad and .loom, are left to the previous
// viewer.
var lensHDF5Name = regexp.MustCompile(`(?i)\.(h5|hdf5|hdf|he5|h5ebsd|dream3d|nxs)(_\d+)?\s*$`)

func (engine *lensEngine) openHDF5(ctx context.Context, source *lensSource) (*lensFile, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, err
	}
	version := lensVersion(source.digest, info, false)
	list, err := engine.arrays.find(ctx, version, source.isForList, func(ctx context.Context) (*lensPictureList[pictures.Picture], error) {
		content, err := pictures.Open(ctx, file, info.Size())
		if err != nil {
			return nil, err
		}
		return lensArrays(content), nil
	})
	if err == nil {
		err = list.refusal
	}
	if err != nil {
		_ = file.Close()
		return nil, lensHDF5Error(err)
	}
	pieces, end := engine.partsOf(source, version, file)
	arrays := engine.openArrays
	if source.isForList {
		arrays = newLensLayouts(lensOpenArrayPlanes) // They go together with the file.
	}
	return &lensFile{
		digest: source.digest, version: version, pictures: list.pictures, close: end,
		readable: func(number int) *lensPicture {
			return lensArrayFrom(file, arrays, lensPieces{engine, pieces}, list, number)
		},
	}, nil
}

// openImaris opens a file of Imaris. The platform has a copy of most of them. So it has to turn out right away
// whether the samples that are shown first can be read.
func (engine *lensEngine) openImaris(ctx context.Context, source *lensSource) (*lensFile, error) {
	file, err := engine.openHDF5(ctx, source)
	if err != nil {
		return nil, err
	}
	if _, err := file.picture(ctx, 0); err != nil {
		_ = file.close()
		return nil, err
	}
	return file, nil
}

// checkHDF5 returns an error if a file has nothing that can be shown, or if that is damaged which would be
// shown first.
func (engine *lensEngine) checkHDF5(ctx context.Context, source *lensSource) error {
	file, err := engine.openHDF5(ctx, source)
	if err != nil {
		return err
	}
	defer file.close()
	_, err = file.picture(ctx, 0)
	return err
}

// lensArrays describes what can be shown of the arrays in a file. One that is too large is left out. If that
// is the first, whoever opens the file wants to see it, and another one would only confuse.
func lensArrays(content *pictures.File) *lensPictureList[pictures.Picture] {
	list := &lensPictureList[pictures.Picture]{}
	for i, inFile := range content.Pictures {
		if picture, err := lensHDF5Picture(inFile); err == nil {
			list.add(inFile, picture)
		} else if i == 0 {
			return &lensPictureList[pictures.Picture]{refusal: err}
		}
	}
	if content.IsIncomplete || len(list.pictures) < len(content.Pictures) {
		first := list.pictures[0]
		first.facts.Notes = append(first.facts.Notes, tiff.NotePages)
	}
	return list
}

// lensArrayFrom returns a picture of the list so that it can be read from the open file. arrays has those of its
// arrays that were found.
func lensArrayFrom(
	file io.ReaderAt, arrays *lensLayouts[pictures.Array], pieces lensPieces,
	list *lensPictureList[pictures.Picture], number int,
) *lensPicture {
	picture, inFile := *list.pictures[number], list.inFile[number]
	// A picture can have thousands of arrays. Each is looked for when somebody wants to see a part of it.
	array := func(ctx context.Context, level int, t, c int64) (*pictures.Array, error) {
		part := inFile.Part(level, t, c)
		key := fmt.Sprintf("%s/%d/%d/%d/%d", pieces.version, number, part.Level, part.T, part.C)
		return arrays.find(ctx, key, false, func(ctx context.Context) (*pictures.Array, error) {
			return inFile.Open(ctx, file, part, pieces)
		})
	}
	picture.open = func(ctx context.Context) error {
		first, err := array(ctx, 0, 0, 0)
		if err == nil && first.IsLabels {
			picture.facts.Semantics = lensLabels
		}
		return lensHDF5Error(err)
	}
	picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
		opened, err := array(ctx, level, first[0], first[1])
		if err == nil {
			err = opened.Read(ctx, file, first, size, into, pieces)
		}
		return lensHDF5Error(err)
	}
	return &picture
}

func lensHDF5Picture(inFile *pictures.Picture) (*lensPicture, error) {
	picture := &lensPicture{
		number: inFile.Number, order: binary.LittleEndian, together: 1, isAveraged: len(inFile.Coarser) > 0,
	}
	if inFile.IsColor {
		picture.together = inFile.Size[1]
	}
	var notes []string
	if inFile.LeavesOutOpacity {
		notes = append(notes, tiff.NoteAlpha)
	}
	if inFile.IsTurned {
		notes = append(notes, tiff.NoteTurned)
	}
	picture.setFacts(&tiff.Picture{
		Name: inFile.Name, Size: inFile.Size, IsColor: inFile.IsColor, Spacing: inFile.Spacing, Interval: inFile.Interval,
		Channels: inFile.Channels, Notes: notes,
	})
	finest := pictures.Level{Size: inFile.Size, Scale: [3]float64{1, 1, 1}, Block: inFile.Block}
	for i, level := range append([]pictures.Level{finest}, inFile.Coarser...) {
		block := lensBlock{1, 1, 1, 1}
		if level.Block != nil {
			if level.Block.Bytes > lensMaxBlockBytes {
				return nil, lensUnsupported(lensReasonNoCoarseLevel)
			}
			// Channels that are shown together may be in blocks of their own.
			block = lensBlock{
				level.Block.Width, level.Block.Height, level.Block.Depth,
				level.Block.Bytes * lensCeil(picture.together, level.Block.Channels),
			}
			if i == 0 {
				picture.packed = &block
			}
		}
		grid := lensGrid{level.Size, picture.finestChunk(level.Size, block)}
		if i > 0 && level.Size[2] > 1 {
			grid.chunk = picture.coarseChunk(level.Size) // These serve a volume, and slices in every direction.
		}
		picture.grids = append(picture.grids, grid)
		picture.scales = append(picture.scales, level.Scale)
	}
	if err := picture.check(); err != nil {
		return nil, err
	}
	if inFile.Unit != "" {
		if picture.facts.Channels == nil {
			picture.facts.Channels = make([]lensChannel, inFile.Size[1])
		}
		for i := range picture.facts.Channels {
			picture.facts.Channels[i].Unit = inFile.Unit
		}
	}
	return picture, nil
}

// lensHDF5Error says what an error of the reader means to the user.
func lensHDF5Error(err error) error {
	switch {
	case errors.Is(err, hdf5.ErrUnsupported):
		return lensUnsupported(lensReasonFormat)
	case errors.Is(err, hdf5.ErrDamaged):
		return lensUnreadable(lensReasonDamaged)
	}
	return err
}
