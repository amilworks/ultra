package httpapi

import (
	"context"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
)

// findChunk looks a path in the store up. The levels of both kinds are there, whichever of them
// a document names.
func (picture *lensPicture) findChunk(path string) (level lensLevel, index [5]int64, ok bool) {
	for rule := range lensRules {
		for _, level := range append(picture.levels(coarse.Rule(rule)), picture.across()...) {
			if key, ok := strings.CutPrefix(path, level.path+"/"); ok {
				index, ok = level.chunkIndex(key)
				return level, index, ok
			}
		}
	}
	return lensLevel{}, index, false
}

// chunkIndex reads a chunk key such as "c/7/0/2/0/0". Every chunk has one key.
func (grid lensGrid) chunkIndex(name string) (index [5]int64, ok bool) {
	digits, ok := strings.CutPrefix(name, "c/")
	parts := strings.Split(digits, "/")
	if !ok || len(parts) != len(index) {
		return index, false
	}
	for axis, part := range parts {
		value, err := strconv.ParseInt(part, 10, 64)
		if err != nil || strconv.FormatInt(value, 10) != part ||
			value < 0 || value >= lensCeil(grid.shape[axis], grid.chunk[axis]) {
			return index, false
		}
		index[axis] = value
	}
	return index, true
}

func (picture *lensPicture) chunkBytes(grid lensGrid) int64 {
	return lensBoxSize(grid.chunk) * picture.number.Bytes()
}

func lensBoxSize(size [5]int64) int64 {
	return size[0] * size[1] * size[2] * size[3] * size[4]
}

// memory is about what readChunk needs, the result included.
func (picture *lensPicture) memory(level lensLevel) int64 {
	needed := 2 * picture.chunkBytes(level.lensGrid)
	switch {
	case level.factor != nil:
		_, _, band := picture.bandSize(level)
		needed += band
	case level.isFlat:
		// Whole rows are read for a few samples of each, or whole planes if they are small.
		rows, row := level.chunk[3], level.shape[4]*picture.number.Bytes()
		if level.shape[3]*row <= lensShortRow {
			rows = level.chunk[2] * level.shape[3]
		}
		needed += min(rows*row, lensBandBytes)
	}
	return needed
}

// readChunk makes one chunk. At the end of an axis it reaches over the picture, where it stays
// zero.
func (picture *lensPicture) readChunk(ctx context.Context, level lensLevel, index [5]int64) ([]byte, error) {
	var first, size [5]int64
	for axis, chunk := range level.chunk {
		first[axis] = index[axis] * chunk
		size[axis] = min(chunk, level.shape[axis]-first[axis])
	}
	inside := make([]byte, lensBoxSize(size)*picture.number.Bytes())
	var err error
	if level.factor == nil {
		err = picture.readBox(ctx, level.stored, first, size, inside)
	} else {
		err = picture.reduce(ctx, level, first, size, inside)
	}
	if err != nil || size == level.chunk {
		return inside, err
	}
	whole := make([]byte, picture.chunkBytes(level.lensGrid))
	lensCopyBox(whole, level.chunk, [5]int64{}, inside, size, [5]int64{}, size, picture.number.Bytes())
	return whole, nil
}

// readBox reads a box of a level in the file. Planes that the file does not contain are zero,
// and if it has none of them, the error is errLensAbsent.
func (picture *lensPicture) readBox(
	ctx context.Context, level int, first, size [5]int64, into []byte,
) error {
	planes := size[0] * size[1] * size[2]
	place := func(plane int64) [5]int64 {
		return [5]int64{
			first[0] + plane/(size[1]*size[2]), first[1] + plane/size[2]%size[1], first[2] + plane%size[2],
			first[3], first[4],
		}
	}
	present := planes
	if picture.has != nil {
		for plane := range planes {
			if at := place(plane); !picture.has(at[0], at[1], at[2]) {
				present--
			}
		}
	}
	switch present {
	case planes:
		return picture.read(ctx, level, first, size, into)
	case 0:
		return errLensAbsent
	}
	single := [5]int64{1, 1, 1, size[3], size[4]}
	bytes := lensBoxSize(single) * picture.number.Bytes()
	for plane := range planes {
		at, part := place(plane), into[plane*bytes:][:bytes]
		if !picture.has(at[0], at[1], at[2]) {
			clear(part)
		} else if err := picture.read(ctx, level, at, single, part); err != nil {
			return err
		}
	}
	return nil
}

// lensCopyBox copies a box of samples from one array to another. Each array has a shape and the
// place of the box in it.
func lensCopyBox(
	to []byte, toShape, toFirst [5]int64, from []byte, fromShape, fromFirst [5]int64, size [5]int64, bytes int64,
) {
	place := func(shape, first [5]int64, t, c, z, y int64) int64 {
		at := first[0] + t
		at = at*shape[1] + first[1] + c
		at = at*shape[2] + first[2] + z
		at = at*shape[3] + first[3] + y
		return (at*shape[4] + first[4]) * bytes
	}
	for t := range size[0] {
		for c := range size[1] {
			for z := range size[2] {
				for y := range size[3] {
					source := place(fromShape, fromFirst, t, c, z, y)
					copy(to[place(toShape, toFirst, t, c, z, y):], from[source:source+size[4]*bytes])
				}
			}
		}
	}
}
