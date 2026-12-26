package httpapi

import (
	"context"
	"encoding/binary"
	"math"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// A file that is no OME-Zarr store is presented as one. Level 0 has the samples of the file,
// number by number. Coarser levels that the file does not have are computed when somebody asks
// for a part of them; nothing is written to the disk.

const (
	// lensChunkBytes is the most a chunk may have, lensPlanesBytes the most that several
	// planes may have together. The first picture shows one plane, and whatever comes with
	// it delays it.
	lensChunkBytes  = 1 << 20
	lensPlanesBytes = 256 << 10
	// Coarser levels of a volume are cut into boxes, which serve slices in every direction.
	lensBoxEdge  = 128
	lensBoxDepth = 32
	// lensTileEdge is for flat pictures.
	lensTileEdge = 512
)

// lensPicture is a picture whose samples the server reads itself. All shapes are t c z y x, all
// lists of three x y z.
type lensPicture struct {
	number samples.Number
	order  binary.ByteOrder
	// grids are the levels in the file, finest first.
	grids []lensGrid
	// scales are how many samples of level 0 one of each level in the file covers. It is nil if only their
	// sizes tell.
	scales [][3]float64
	// isAveraged means that the coarser levels in the file are known to be averages.
	isAveraged bool
	// isReducible means that the server can compute coarser levels, see check.
	isReducible bool
	// packed is how level 0 is cut, if it can only be unpacked block by block.
	packed *lensBlock
	// together is how many channels share a chunk: the three of a colour, else one.
	together int64
	// open finds out what is only needed of the picture that somebody looks at, before anything else is
	// done with that. It is nil if everything is known.
	open func(context.Context) error
	// read fills a buffer with a box of samples of a level in the file, without gaps.
	read func(ctx context.Context, level int, first, size [5]int64, into []byte) error
	// has reports whether the file contains a plane. It is nil if nothing can be missing.
	has func(t, c, z int64) bool
	// helper lets a level be computed on several processors. It asks for one that has nothing to do,
	// and for memory. If there is both, what it returns gives them back. It may be nil.
	helper func(bytes int64) (release func())

	spacing [3]float64
	units   [3]string
	facts   lensFacts
}

// lensGrid is a level in the file, and how it is cut into chunks.
type lensGrid struct{ shape, chunk [5]int64 }

// lensBlock is a strip or a tile. In an HDF5 file it can have several planes.
type lensBlock struct{ width, height, depth, bytes int64 }

// setSpacing says how far samples lie apart, which is nil if nobody knows. Along an axis for which the
// file gives no distance they are taken to be as close as along the finest other one. The reader does
// the same, and learns from the missing unit that nobody measured it. It reads a number without a
// unit as one of the first axis that has a unit.
func (picture *lensPicture) setSpacing(spacing *tiff.Spacing) {
	if spacing == nil {
		spacing = &tiff.Spacing{Step: [3]float64{1, 1, 1}}
	}
	picture.spacing, picture.units = spacing.Step, spacing.Unit
	finest := math.Inf(1)
	for _, step := range picture.alike() {
		if step > 0 {
			finest = min(finest, step)
		}
	}
	for axis, step := range picture.spacing {
		if step == 0 {
			picture.spacing[axis] = finest
		}
	}
}

// alike has the distances in one unit, so that they can be compared: in that of the first axis
// that has one. A file may give the planes in micrometres and the pixels in nanometres.
func (picture *lensPicture) alike() [3]float64 {
	steps, first := picture.spacing, ""
	for axis, unit := range picture.units {
		if first == "" {
			first = unit
		}
		if unit != "" && unit != first {
			steps[axis] *= tiff.Picometres(unit) / tiff.Picometres(first)
		}
	}
	return steps
}

// finestChunk cuts a level of a file whose samples have to be collected anyway: into whole
// planes if they are small, else into tiles, made of whole blocks of the file if these are not
// larger.
func (picture *lensPicture) finestChunk(shape [5]int64, block lensBlock) [5]int64 {
	plane := picture.together * shape[3] * shape[4] * picture.number.Bytes()
	if plane <= lensChunkBytes {
		return [5]int64{1, picture.together, min(max(lensPlanesBytes/plane, 1), shape[2]), shape[3], shape[4]}
	}
	width, height := picture.tile()
	return [5]int64{
		1, picture.together, 1,
		lensTilePart(shape[3], block.height, height), lensTilePart(shape[4], block.width, width),
	}
}

// weight is about how many bytes a description takes, without the names in it, which the reader keeps too.
func (picture *lensPicture) weight() int64 {
	const itself, level, channel = 500, 150, 120
	return itself + level*int64(len(picture.grids)) + channel*int64(len(picture.facts.Channels))
}

// tile is the size of the tiles that flat pictures are cut into.
func (picture *lensPicture) tile() (width, height int64) {
	width, height = lensTileEdge, lensTileEdge
	for width*height*picture.together*picture.number.Bytes() > lensChunkBytes {
		if height == width {
			height /= 2
		} else {
			width /= 2
		}
	}
	return width, height
}

// lensTilePart is the edge of the tiles along an axis. Blocks larger than a tile are cut, since
// they stay in memory while their parts are asked for.
func lensTilePart(length, block, edge int64) int64 {
	block = min(block, edge)
	return min(edge/block*block, length)
}

// coarseChunk cuts a computed level. The reader holds flat pictures in squares of 256 samples. The tiles
// end where some of those end, so that it takes each square out of one tile.
func (picture *lensPicture) coarseChunk(shape [5]int64) [5]int64 {
	if shape[2] == 1 {
		width, height := picture.tile()
		return [5]int64{1, picture.together, 1, min(shape[3], height), min(shape[4], width)}
	}
	plane := lensBoxEdge * lensBoxEdge * picture.together * picture.number.Bytes()
	depth := max(min(lensChunkBytes/plane, lensBoxDepth), 1)
	return [5]int64{
		1, picture.together,
		lensEqualPart(shape[2], depth), lensEqualPart(shape[3], lensBoxEdge), lensEqualPart(shape[4], lensBoxEdge),
	}
}

// lensEqualPart is the length of the parts if an axis is cut into as few as the limit allows, and
// these are as equal as they can be. Only the last one may be shorter.
func lensEqualPart(length, limit int64) int64 {
	return lensCeil(length, lensCeil(length, limit))
}

// lensCeil divides a positive size and rounds up.
func lensCeil(size, divisor int64) int64 {
	return (size-1)/divisor + 1
}

// lensProduct multiplies sizes from a file, and reports whether the result fits.
func lensProduct(factors ...int64) (int64, bool) {
	product := int64(1)
	for _, factor := range factors {
		next, ok := checkedNonNegativeProduct(product, factor)
		if !ok {
			return 0, false
		}
		product = next
	}
	return product, true
}
