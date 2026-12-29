package httpapi

const (
	// lensFlatEdge is how long the chunks for slices across x and y are along the two axes of such
	// a slice. The engine loads slices in bricks of the same size. lensFlatDepth is how many slices
	// the chunks have, if lensChunkBytes has room for as many. With chunks deeper than
	// lensDeepestFlat too much would be sent for a slice.
	lensFlatEdge    = 256
	lensFlatDepth   = 8
	lensDeepestFlat = 64
	// lensLeastFlatBytes is how much a time point has to have in the channels that are shown at
	// first, which are up to lensFirstChannels. Less than that is soon there as a whole, and with
	// it every slice.
	lensLeastFlatBytes = 32 << 20
	lensFirstChannels  = 3
	// A packed strip or tile is unpacked for each chunk that has a part of it. It is kept, but not
	// for long if many people look at other files. So the chunks are deep enough for it to lie in
	// lensUnpackings of them, and in one more if it cannot be divided evenly. There may be more of
	// them as long as no more than lensStepBytes are unpacked for each slice that somebody goes on.
	lensUnpackings = 4
	lensStepBytes  = 1 << 20
	// lensMaxUnpackedBytes is the most that may have to be unpacked for a slice. There is room for it
	// until all chunks of the slice are cut from it.
	lensMaxUnpackedBytes = lensPartsBytes / 2
)

// across lists level 0 again, in chunks that are flat across x and in others that are flat across
// y. Its own chunks are the images of a stack or parts of them. A slice across x or y has a line of
// each image, and all of the stack would have to be sent for it. An axis is left out if the server
// would have to read or to unpack too much for a slice.
func (picture *lensPicture) across() (levels []lensLevel) {
	base, sample := picture.grids[0].shape, picture.number.Bytes()
	shown := min(base[1], lensFirstChannels)
	bytes, ok := lensProduct(shown, base[2], base[3], base[4], sample)
	usual := min(lensChunkBytes/(lensFlatEdge*lensFlatEdge*picture.together*sample), lensFlatDepth)
	if !ok || bytes < lensLeastFlatBytes || base[2] == 1 || usual == 0 {
		return nil
	}
	// To read a few samples of each row takes as long as to read whole rows. What is packed can
	// only be unpacked in whole blocks, with all the channels and planes that are in them.
	block, most := lensBlock{width: base[4], height: 1}, int64(lensMaxVolumeBytes)
	if picture.packed != nil {
		block, most = *picture.packed, lensMaxUnpackedBytes
		channels := max(block.bytes/(block.width*block.height*block.depth*sample), 1)
		planes := lensCeil(base[2], block.depth) * block.depth
		bytes = lensCeil(shown, channels) * channels * planes * base[3] * base[4] * sample
	}
	for _, flat := range [...]struct {
		path  string
		axis  int
		block int64
	}{{"across/x", 4, block.width}, {"across/y", 3, block.height}} {
		length, depth := base[flat.axis], usual
		slice := bytes / length
		if picture.packed != nil {
			depth = max(depth, lensCeil(flat.block, max(lensUnpackings, lensStepBytes/slice)))
		}
		needed := slice * lensTouched(depth, depth, flat.block, length) * flat.block
		if needed <= most && depth <= lensDeepestFlat {
			levels = append(levels, picture.flat(flat.path, flat.axis, depth))
		}
	}
	return levels
}

// flat is level 0 in chunks of so many slices across an axis of t c z y x. Deep ones have fewer
// planes.
func (picture *lensPicture) flat(path string, axis int, depth int64) lensLevel {
	level := lensLevel{path: path, scale: [3]float64{1, 1, 1}, isFlat: true}
	level.shape = picture.grids[0].shape
	planes := lensChunkBytes / (lensFlatEdge * depth * picture.together * picture.number.Bytes())
	level.chunk = [5]int64{1, picture.together, min(planes, lensFlatEdge), lensFlatEdge, lensFlatEdge}
	level.chunk[axis] = depth
	for axis, length := range level.shape {
		level.chunk[axis] = min(level.chunk[axis], length)
	}
	return level
}
