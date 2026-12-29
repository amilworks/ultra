// Package tiff reads the structure and the samples of TIFF and BigTIFF files.
//
// A TIFF file is a chain of pages, each of which holds one plane. Which plane that is, every
// program writes in its own way, mostly into the description of the first page. The package
// finds out which pictures a file has, and hands out any box of their samples as plain
// numbers. Where a description contradicts the pages, the pages are right.
package tiff

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"sync"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// Errors that are answered differently. Any other error comes from the reader of the file, the
// context or the caller's Blocks, and is passed on as it is.
var (
	// ErrDamaged means that the file is not a TIFF file, or that a part of it is wrong or
	// missing.
	ErrDamaged = errors.New("the TIFF file is damaged")
	// ErrUnsupported means that the file is in order, but of a kind that is not read. The text
	// of the error says what it is.
	ErrUnsupported = errors.New("this kind of TIFF file is not supported")
	// ErrNumbers is an ErrUnsupported about samples that are no numbers of a known type, such as
	// complex ones.
	ErrNumbers = fmt.Errorf("%w: its samples", ErrUnsupported)
	// ErrBlocks is an ErrUnsupported about strips or tiles that are too large to be unpacked.
	ErrBlocks = fmt.Errorf("%w: its strips or tiles", ErrUnsupported)
	// ErrArea is an ErrUnsupported about a page that has too many pixels to be decoded as a whole.
	ErrArea = fmt.Errorf("%w: more than 64 megapixels in one picture", ErrUnsupported)
	// ErrAbsent means that the file does not contain a plane that its description counts.
	ErrAbsent = errors.New("the TIFF file does not contain the plane")
)

func damaged(what string) error { return fmt.Errorf("%w: %s", ErrDamaged, what) }

func unsupported(what string) error { return fmt.Errorf("%w: %s", ErrUnsupported, what) }

// File is safe for use by several goroutines at once.
type File struct {
	Pictures []*Picture // at least one

	size  int64
	order binary.ByteOrder
	isBig bool // it is a BigTIFF, which counts with 64 bits
	// hidesFloats means that samples of 32 bits are floating point numbers if a page does not say
	// what they are. By the standard they would be whole numbers.
	hidesFloats bool
	// hasNoMasks means that the mark of a mask stands for something else in this file. Its first page is
	// marked as one too, and there is none before it of which it could be the mask.
	hasNoMasks bool
	// isLSM means that the file is one of those that lsm.go is about.
	isLSM bool
	// isOnlyDescribed means that nobody looks at how the samples are packed, or reads them.
	isOnlyDescribed bool
	// zstd has decoders that are not in use. Each holds on to the strip or tile that it has unpacked
	// last, so they must not be kept as long as the file.
	zstd sync.Pool
}

// Picture is what microscopes write: up to five axes, of which a page of the file holds two.
type Picture struct {
	Name       string   // empty if the file does not say
	Size       [5]int64 // t c z y x of the finest level
	Number     samples.Number
	IsColor    bool      // the three channels are red, green and blue
	IsNegative bool      // 0 is meant to be white, as in some scans. The samples are as they are stored
	Levels     []Level   // finest first, at least one
	Spacing    *Spacing  // nil if the file does not say
	Interval   *Interval // nil if the file does not say
	Scale      *Scale    // nil if the samples stand for themselves
	NoData     *float64  // the sample that stands for a missing one, or nil
	Channels   []Channel // one per channel, or empty
	// Notes are facts a user should be told, as short codes. They are listed in notes.go.
	Notes []string

	file    *File
	source  io.ReaderAt
	perPage int64 // how many channels a page holds
	planes  planes
	levels  []levelPages
}

// Level is the picture at one resolution. All levels have the same t, c and z.
type Level struct {
	Width, Height           int64
	BlockWidth, BlockHeight int64 // the tiles or strips it is stored in, or several small strips
	BlockBytes              int64 // the samples of a block, as Blocks gets them
	IsPacked                bool  // whether a block can only be decoded as a whole
}

// Spacing is how far neighbouring samples lie apart, along x, y and z. If no axis has a unit, the
// file only gives proportions.
type Spacing struct {
	Step [3]float64 // 0 along an axis for which the file gives no distance
	Unit [3]string  // as OME-Zarr spells it, such as "micrometer". Empty where Step is 0
}

// Interval is the time between two time points.
type Interval struct {
	Step float64
	Unit string // as OME-Zarr spells it, such as "second"
}

// Scale is what a sample stands for: Slope times the sample, plus Intercept.
type Scale struct {
	Slope, Intercept float64
	Unit             string // as the file spells it, or empty
}

// Channel is what the file says about a channel.
type Channel struct {
	Name  string
	Color string // such as "#00ff00", or empty
	// Range has the samples that are shown darkest and brightest. Both are 0 if the file does not
	// say.
	Range [2]float64
}

// Open reads the structure of a file: which pictures it has and where their samples are.
func Open(ctx context.Context, source io.ReaderAt, size int64) (*File, error) {
	return open(ctx, source, &File{size: size})
}

// Describe is Open for a file whose samples may be packed in a way that is not read. Its pictures say
// what is in the file and what the samples stand for, but none of them can be read.
func Describe(ctx context.Context, source io.ReaderAt, size int64) (*File, error) {
	return open(ctx, source, &File{size: size, isOnlyDescribed: true})
}

func open(ctx context.Context, source io.ReaderAt, file *File) (*File, error) {
	parser := newParser(ctx, file, source)
	first, err := parser.header()
	if err != nil {
		return nil, err
	}
	if first == 0 {
		return nil, damaged("it has no page")
	}
	if file.hidesFloats, err = parser.isByIndicaLabs(first); err != nil {
		return nil, err
	}
	if file.isLSM, err = parser.isLSM(first); err != nil {
		return nil, err
	}
	pages, err := parser.pages(first)
	if err != nil {
		return nil, err
	}
	if file.isLSM {
		if pages = withoutPreviews(pages); len(pages) == 0 {
			return nil, damaged("it has nothing but previews")
		}
	}
	if file.Pictures, err = parser.pictures(pages); err != nil {
		return nil, err
	}
	return file, nil
}

// Has reports whether the file contains a plane.
func (picture *Picture) Has(t, c, z int64) bool {
	for axis, index := range [3]int64{t, c, z} {
		if index < 0 || index >= picture.Size[axis] {
			return false
		}
	}
	_, ok := picture.planes.find(t, c/picture.perPage, z)
	return ok
}
