// Package microscope reads the files of three makers of microscopes: CZI from Zeiss, ND2 from Nikon and
// LIF from Leica.
//
// In all of them a plane lies in one or more rectangular pieces, each of which is in one place of the
// file. The package finds out which pictures a file has and where their pieces are, and hands out any
// box of their samples as plain numbers. What it does not know it refuses, because a picture that is
// shown wrong is worse than one that has to be converted first.
package microscope

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// Errors that are answered differently. Any other error comes from the reader of the file, the
// context or the caller's Blocks, and is passed on as it is.
var (
	// ErrDamaged means that a part of the file is wrong or missing.
	ErrDamaged = errors.New("the file is damaged")
	// ErrUnsupported means that the file is in order, but of a kind that is not read. The text of the
	// error says what it is.
	ErrUnsupported = errors.New("this kind of file is not supported")
	// ErrNumbers is an ErrUnsupported about samples that are no numbers of a known type.
	ErrNumbers = fmt.Errorf("%w: its samples", ErrUnsupported)
	// ErrAbsent means that the file does not contain a plane that it counts. That happens when somebody
	// ends a recording early.
	ErrAbsent = errors.New("the file does not contain the plane")
)

func damaged(what string) error { return fmt.Errorf("%w: %s", ErrDamaged, what) }

func unsupported(what string) error { return fmt.Errorf("%w: %s", ErrUnsupported, what) }

const (
	// maxPlanes is the most planes that all pictures of a file may have together, and maxPieces the most
	// pieces. If each had only half a megabyte, the file would have 128 GB.
	maxPlanes = 1 << 18
	maxPieces = 1 << 18
	// maxPictures is more than anybody finds something in.
	maxPictures = 10000
	// maxStructure is the most bytes that are read at once to learn what is in a file.
	maxStructure = 128 << 20
)

var (
	errPlanes   = unsupported("more than 262144 planes or pieces of planes")
	errPictures = unsupported("more than 10000 pictures")
)

// noteMetadata is the note for a file whose description cannot be read. Its samples can. The code is the
// one that the TIFF reader has for it.
const noteMetadata = "metadata:ignored"

// File is safe for use by several goroutines at once.
type File struct {
	Pictures []*Picture // at least one
}

// Picture is a picture in a file. What is known about it beside its samples has the form in which the
// TIFF reader describes its own, so that whoever shows them needs only one. Has, Read and From are those
// of this package.
type Picture struct {
	tiff.Picture

	source    io.ReaderAt
	fileBytes int64
	levels    []level // in the order of Levels
	// locate finds the samples of a piece. In some files that only stands in front of each of them.
	locate func(source until, piece *piece) (at, bytes int64, err error)
}

// Open reads the structure of a file: which pictures it has and where their samples are.
func Open(ctx context.Context, source io.ReaderAt, size int64) (*File, error) {
	parser := &parser{source: until{ctx, source}, size: size}
	start, err := parser.bytes(0, min(size, 16))
	if err != nil {
		return nil, err
	}
	read := parser.nothing
	if len(start) == 16 {
		switch {
		case string(start[:len(cziFile)]) == cziFile:
			read = parser.czi
		case little.Uint32(start) == nd2Mark:
			read = parser.nd2
		case little.Uint32(start) == lifMark && start[8] == lifStar:
			read = parser.lif
		}
	}
	pictures, err := read()
	if err != nil {
		return nil, err
	}
	for _, picture := range pictures {
		picture.source, picture.fileBytes = source, size
	}
	return &File{Pictures: pictures}, nil
}

func (parser *parser) nothing() ([]*Picture, error) {
	return nil, unsupported("it is neither CZI nor ND2 nor LIF")
}

// little is the order of the bytes in all of these files.
var little = binary.LittleEndian

// until is a reader that stops when its context ends.
type until struct {
	ctx    context.Context
	source io.ReaderAt
}

func (until until) ReadAt(buffer []byte, at int64) (int, error) {
	if err := until.ctx.Err(); err != nil {
		return 0, err
	}
	return until.source.ReadAt(buffer, at)
}

// readFull fills a buffer from a place of the file.
func (until until) readFull(buffer []byte, at int64) error {
	if at < 0 {
		return damaged("a part is not where it should be")
	}
	if count, err := until.ReadAt(buffer, at); count < len(buffer) {
		if errors.Is(err, io.EOF) {
			return damaged("it ends too early")
		}
		return err
	}
	return nil
}

// parser reads the structure of a file. It belongs to one goroutine and one call.
type parser struct {
	source until
	size   int64
	// planes and pieces are how many the pictures have so far, and values how many the metadata of an
	// ND2 file has.
	planes, pieces, values int64
}

// bytes returns a part of the file.
func (parser *parser) bytes(at, count int64) ([]byte, error) {
	if at < 0 || count < 0 || at > parser.size-count {
		return nil, damaged("it ends too early")
	}
	if count > maxStructure {
		return nil, unsupported("more than 128 MiB of structure")
	}
	buffer := make([]byte, count)
	if err := parser.source.readFull(buffer, at); err != nil {
		return nil, err
	}
	return buffer, nil
}
