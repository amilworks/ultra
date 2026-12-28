package tiff

const (
	// maxRead is how much of a file is read at once.
	maxRead = 1 << 20
	// maxGap is how much is read that nobody wants, if that saves a call.
	maxGap = 16 << 10
)

// stored reads strips or tiles that are not packed: only the parts of rows that are wanted,
// since a strip may be a whole plane of many megabytes.
func (reader *reader) stored(layout *layout, extra []byte, blocks []block, target *target) error {
	for i := 0; i < len(blocks); {
		part := blocks[i]
		i++
		if part.at == 0 {
			target.fill(part.area, layout.emptyColor(extra))
			continue
		}
		// Strips that follow each other in the file are read like a single one.
		for !layout.isTiled && i < len(blocks) && blocks[i].at == part.at+part.length {
			part.length += blocks[i].length
			part.area.height += blocks[i].area.height
			i++
		}
		if err := reader.rows(layout, extra, part, target); err != nil {
			return err
		}
	}
	return nil
}

// rows reads what is wanted of a strip or tile, as many rows at once as is good.
func (reader *reader) rows(layout *layout, extra []byte, part block, target *target) error {
	wanted := part.area.common(target.area)
	row, pixelBits := layout.storedRow(), layout.storedTogether()*layout.bits
	left := wanted.x - part.area.x
	left -= left % 8 // so that the first pixel begins with a byte, also if a sample is a bit
	before := left * pixelBits / 8
	length := ceil((wanted.x-part.area.x+wanted.width)*pixelBits, 8) - before
	atOnce := int64(1)
	if row-length <= maxGap {
		atOnce = max((maxRead-length)/row+1, 1)
	}
	if most := (min(atOnce, wanted.height)-1)*row + length; int64(len(reader.raw)) < most {
		reader.raw = make([]byte, most)
	}
	for y := wanted.y; y < wanted.y+wanted.height; y += atOnce {
		count := min(atOnce, wanted.y+wanted.height-y)
		raw := reader.raw[:(count-1)*row+length]
		if err := reader.parser.source.readFull(raw, part.at+(y-part.area.y)*row+before); err != nil {
			return err
		}
		if length < row {
			// Nobody needs the rest of the rows to be made ready.
			for i := int64(1); i < count; i++ {
				copy(raw[i*length:], raw[i*row:][:length])
			}
		}
		target.put(ready{
			area:     area{part.area.x + left, y, length * 8 / pixelBits, count},
			samples:  layout.ready(raw[:count*length], reader.parser.file.order, extra),
			row:      layout.readyBytes(length),
			together: layout.readyTogether(),
		})
	}
	return nil
}
