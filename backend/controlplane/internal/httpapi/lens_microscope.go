package httpapi

import (
	"context"
	"errors"
	"io"
	"slices"
	"strconv"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/microscope"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// The package microscope reads the files of three makers of microscopes. It describes a picture as the
// TIFF reader does. So from there on both are the same.

// lensPieces are the unpacked pieces of one file.
type lensPieces struct {
	engine  *lensEngine
	version string
}

func (pieces lensPieces) Get(
	ctx context.Context, at, size int64, unpack func(context.Context) ([]byte, error),
) ([]byte, error) {
	if size < lensSmallestBlock {
		return unpack(ctx)
	}
	key := lensPartKey{version: pieces.version, path: lensPiece + strconv.FormatInt(at, 10)}
	return pieces.engine.kept(ctx, key, size, unpack)
}

func (engine *lensEngine) openMicroscope(ctx context.Context, source *lensSource) (*lensFile, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, err
	}
	version := lensVersion(source.digest, info, false)
	read := func(ctx context.Context) (*lensPictureList[microscope.Picture], error) {
		content, err := microscope.Open(ctx, file, info.Size())
		if err != nil {
			return nil, err
		}
		return lensMicroscopePictures(content), nil
	}
	list, err := engine.microscopes.find(ctx, version, source.isForList, read)
	if err == nil {
		err = list.refusal
	}
	if err != nil {
		_ = file.Close()
		return nil, lensMicroscopeError(err)
	}
	pieces, end := engine.partsOf(source, version, file)
	return &lensFile{
		digest: source.digest, version: version, pictures: list.pictures, close: end,
		readable: func(number int) *lensPicture { return engine.microscopePicture(file, pieces, list, number) },
	}, nil
}

// lensMicroscopePictures describes what can be shown of the pictures in a file. None of them belongs to another
// one: they are the places that somebody went to. So one that is refused is left out, except if it is
// the largest. The platform's copy has only that one, and may be able to show it.
func lensMicroscopePictures(content *microscope.File) *lensPictureList[microscope.Picture] {
	list := &lensPictureList[microscope.Picture]{}
	var refusal error
	largest, refused := 0.0, 0.0 // samples of a picture, which can be more than an int64 counts
	for _, inFile := range content.Pictures {
		samples := 1.0
		for _, length := range inFile.Size {
			samples *= float64(length)
		}
		picture, err := lensTIFFPicture(&inFile.Picture)
		if err != nil {
			if samples > refused {
				refusal, refused = err, samples
			}
			continue
		}
		largest = max(largest, samples)
		list.add(inFile, picture)
	}
	if refused > largest {
		return &lensPictureList[microscope.Picture]{refusal: refusal}
	}
	if first := list.pictures[0]; refusal != nil && !slices.Contains(first.facts.Notes, tiff.NotePages) {
		first.facts.Notes = append(first.facts.Notes, tiff.NotePages)
	}
	return list
}

// microscopePicture returns a picture of the list so that it can be read from the open file.
func (engine *lensEngine) microscopePicture(
	file io.ReaderAt, version string, list *lensPictureList[microscope.Picture], number int,
) *lensPicture {
	picture, inFile := *list.pictures[number], list.inFile[number].From(file)
	picture.has = inFile.Has
	picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
		return lensMicroscopeError(inFile.Read(ctx, level, first, size, into, lensPieces{engine, version}))
	}
	return &picture
}

// lensMicroscopeError says what an error of the reader means to the user.
func lensMicroscopeError(err error) error {
	switch {
	case errors.Is(err, microscope.ErrNumbers):
		return lensUnsupported(lensReasonDataType)
	case errors.Is(err, microscope.ErrUnsupported):
		return lensUnsupported(lensReasonFormat)
	case errors.Is(err, microscope.ErrDamaged):
		return lensUnreadable(lensReasonDamaged)
	case errors.Is(err, microscope.ErrAbsent):
		return errLensAbsent
	}
	return err
}
