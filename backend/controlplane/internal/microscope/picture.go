package microscope

import (
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// area is a rectangle of a plane, in samples.
type area struct{ x, y, width, height int64 }

func (a area) right() int64  { return a.x + a.width }
func (a area) bottom() int64 { return a.y + a.height }

// common returns the part that two areas share. Its width or height is not positive if there is none.
func (a area) common(b area) area {
	x, y := max(a.x, b.x), max(a.y, b.y)
	return area{x, y, min(a.right(), b.right()) - x, min(a.bottom(), b.bottom()) - y}
}

// around returns the smallest area that has both in it.
func (a area) around(b area) area {
	x, y := min(a.x, b.x), min(a.y, b.y)
	return area{x, y, max(a.right(), b.right()) - x, max(a.bottom(), b.bottom()) - y}
}

// piece is a rectangle of a plane whose samples lie together in the file.
type piece struct {
	area area
	// at is where it begins in the file, and bytes how long it is there.
	at, bytes int64
	// first is how many bytes behind the beginning its first sample lies. The channels of a plane may
	// share a piece. pixel is how far the next sample is, and row the first one of the next row. All
	// three are as after unpacking.
	first, pixel, row int64
	packing           packing
}

// size is how many bytes a piece has when it is unpacked.
func (piece *piece) size() int64 { return piece.row * piece.area.height }

// inside is how many bytes behind the beginning of a piece one of its samples lies.
func (piece *piece) inside(x, y int64) int64 {
	return piece.first + (y-piece.area.y)*piece.row + (x-piece.area.x)*piece.pixel
}

// needed is how many bytes there have to be if a piece is not packed. Behind the last sample, whose size
// is given, nothing has to follow, even if something does behind those of the other rows.
func (piece *piece) needed(sample int64) int64 {
	return piece.inside(piece.area.right()-1, piece.area.bottom()-1) + sample
}

// level is a picture at one resolution.
type level struct {
	width, height int64
	pieces        []piece
	// ends says for each plane, by t, c and z, where its pieces end in the list. Those that lie on top
	// of others come behind them.
	ends []int32
}

// endPlane says that all pieces of the next plane have been added.
func (level *level) endPlane() { level.ends = append(level.ends, int32(len(level.pieces))) }

// plane returns the pieces of a plane, which has a number among all of them.
func (level *level) plane(number int64) []piece {
	start := int32(0)
	if number > 0 {
		start = level.ends[number-1]
	}
	return level.pieces[start:level.ends[number]]
}

// addLevel adds a level, which is the finest one or coarser than those before.
func (picture *Picture) addLevel(level level) {
	block := tiff.Level{Width: level.width, Height: level.height, BlockWidth: 1, BlockHeight: 1}
	for i := range level.pieces {
		piece := &level.pieces[i]
		block.BlockWidth = max(block.BlockWidth, min(piece.area.width, level.width))
		block.BlockHeight = max(block.BlockHeight, min(piece.area.height, level.height))
		block.BlockBytes = max(block.BlockBytes, piece.size())
		block.IsPacked = block.IsPacked || piece.packing != asItIs
	}
	picture.levels = append(picture.levels, level)
	picture.Levels = append(picture.Levels, block)
}

// number is the place of a plane among all of them.
func (picture *Picture) number(t, c, z int64) int64 {
	return (t*picture.Size[1]+c)*picture.Size[2] + z
}

// Has reports whether the file contains a plane.
func (picture *Picture) Has(t, c, z int64) bool {
	for axis, index := range [3]int64{t, c, z} {
		if index < 0 || index >= picture.Size[axis] {
			return false
		}
	}
	return len(picture.levels[0].plane(picture.number(t, c, z))) > 0
}

// Pieces is how many pieces of planes the picture has. For each of them about 80 bytes stay in memory.
func (picture *Picture) Pieces() (pieces int64) {
	for i := range picture.levels {
		pieces += int64(len(picture.levels[i].pieces))
	}
	return pieces
}

// From returns the picture as another reader of the same file gives it. A File can be kept this way
// while the file on the disk is closed and opened again.
func (picture *Picture) From(source io.ReaderAt) *Picture {
	again := *picture
	again.source = source
	return &again
}

// count adds to the planes and pieces of a file, and refuses it if there are too many. A small file can
// claim any number of planes, and every one takes memory.
func (parser *parser) count(size [3]int64, pieces int64) (planes int64, err error) {
	planes = 1
	for _, length := range size {
		if length < 1 {
			return 0, damaged("it has no planes")
		}
		if length > maxPlanes/planes {
			return 0, errPlanes
		}
		planes *= length
	}
	parser.planes += planes
	parser.pieces += pieces
	if parser.planes > maxPlanes || parser.pieces > maxPieces {
		return 0, errPlanes
	}
	return planes, nil
}

// fits reports whether the product of sizes from a file stays far from the largest number there is.
func fits(factors ...int64) bool {
	product := int64(1)
	for _, factor := range factors {
		if factor < 1 || factor > (1<<60)/product {
			return false
		}
		product *= factor
	}
	return true
}
