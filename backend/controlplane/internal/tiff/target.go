package tiff

// area is a part of a page, in samples.
type area struct{ x, y, width, height int64 }

// common returns the part that two areas share. Its width or height is not positive if there is
// none.
func (a area) common(b area) area {
	x, y := max(a.x, b.x), max(a.y, b.y)
	return area{x, y, min(a.x+a.width, b.x+b.width) - x, min(a.y+a.height, b.y+b.height) - y}
}

// target is where samples of a page go: into planes of a box, one for each channel.
type target struct {
	area            area // of the page that is wanted
	samples         []byte
	bytes           int64 // of a sample
	row, plane      int64 // bytes from a row to the next one, and from a channel to the next one
	first, channels int64 // which of the samples of a pixel are wanted
}

// channel is the target of a single channel, in a page that keeps its channels apart.
func (target *target) channel(index int64) *target {
	single := *target
	single.samples = target.samples[index*target.plane:]
	single.first, single.channels = 0, 1
	return &single
}

// ready is a part of a page whose samples are ready to be copied. Those of a pixel lie side by
// side.
type ready struct {
	area     area
	samples  []byte
	row      int64 // bytes from a row to the next one
	together int64 // samples of a pixel
}

// put copies what is wanted of a part of a page.
func (target *target) put(part ready) {
	wanted := target.area.common(part.area)
	pixel := part.together * target.bytes
	for y := range wanted.height {
		start := (wanted.y+y-part.area.y)*part.row + (wanted.x-part.area.x)*pixel
		for c := range target.channels {
			from := part.samples[start+(target.first+c)*target.bytes:]
			pick(target.rowAt(wanted, y, c), from, pixel, target.bytes)
		}
	}
}

// fill sets a part of a page to a single colour, which has a byte for each channel, or to 0.
func (target *target) fill(part area, color []byte) {
	wanted := target.area.common(part)
	for y := range wanted.height {
		for c := range target.channels {
			row := target.rowAt(wanted, y, c)
			clear(row)
			if color != nil {
				for i := range row {
					row[i] = color[target.first+c]
				}
			}
		}
	}
}

// rowAt is where a row of an area goes.
func (target *target) rowAt(wanted area, y, channel int64) []byte {
	start := channel*target.plane + (wanted.y+y-target.area.y)*target.row +
		(wanted.x-target.area.x)*target.bytes
	return target.samples[start : start+wanted.width*target.bytes]
}

// pick copies a sample of a number of bytes from each pixel.
func pick(to, from []byte, pixel, bytes int64) {
	switch bytes {
	case pixel:
		copy(to, from)
	case 1:
		for i := range to {
			to[i] = from[int64(i)*pixel]
		}
	default:
		for i := int64(0); i < int64(len(to))/bytes; i++ {
			copy(to[i*bytes:(i+1)*bytes], from[i*pixel:])
		}
	}
}
