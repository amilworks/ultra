package tiff

import "context"

const (
	// maxRun is how many strips or tiles are looked up at once.
	maxRun = 1024
	// minKept is how much is unpacked and kept at once, if there is as much. Some programs pack
	// each row on its own. To keep track of so little takes longer than to unpack it.
	minKept = 64 << 10
)

// samplesOf names the samples of a plane: those of a page, or others that lie behind them in the
// same way.
type samplesOf struct {
	page   *page
	behind int64 // bytes
}

// block is a strip or tile.
type block struct {
	index      int64 // in the tables of the page
	area       area  // of the page. A tile may reach over the edge
	at, length int64 // where it is in the file. If it was never written, at is 0
}

// keptTogether is how many strips are unpacked and kept as one block. They are counted from the
// first one of a page or channel, so a block is the same whoever asks for it.
func (layout *layout) keptTogether() int64 {
	if !layout.isPacked() || layout.isTiled {
		return 1
	}
	return min(max(minKept/layout.unpackedBytes(layout.blockHeight), 1), maxRun)
}

// samples reads what is wanted of a page, or of one channel of a page that keeps them apart.
func (reader *reader) samples(ctx context.Context, source samplesOf, channel int64, target *target) error {
	layout := source.page.layout
	extra, err := reader.extra(source.page)
	if err != nil {
		return err
	}
	across, down := ceil(layout.width, layout.blockWidth), ceil(layout.height, layout.blockHeight)
	wanted := target.area
	left, right := wanted.x/layout.blockWidth, (wanted.x+wanted.width-1)/layout.blockWidth
	top, bottom := wanted.y/layout.blockHeight, (wanted.y+wanted.height-1)/layout.blockHeight
	together := layout.keptTogether()
	top -= top % together
	bottom = min(bottom-bottom%together+together, down) - 1
	first, count := (channel*down+top)*across+left, right-left+1
	runs := bottom - top + 1
	if count == across {
		count, runs = count*runs, 1 // the rows follow each other in the tables too
	}
	atOnce := maxRun - maxRun%together
	for run := range runs {
		start, end := first+run*across, first+run*across+count
		for ; start < end; start += atOnce {
			blocks, err := reader.list(source, start, min(atOnce, end-start))
			if err != nil {
				return err
			}
			if layout.isPacked() {
				err = reader.packed(ctx, source.page, extra, blocks, target)
			} else {
				err = reader.stored(layout, extra, blocks, target)
			}
			if err != nil {
				return err
			}
		}
	}
	return nil
}

// list looks up where some strips or tiles are.
func (reader *reader) list(source samplesOf, first, count int64) ([]block, error) {
	page, layout, size := source.page, source.page.layout, reader.parser.file.size
	offsets, err := reader.parser.numbers(page.offsets, first, count)
	if err != nil {
		return nil, err
	}
	lengths := make([]int64, count) // 0 where the page does not say it
	if page.lengths.count > 0 {
		if lengths, err = reader.parser.numbers(page.lengths, first, count); err != nil {
			return nil, err
		}
	}
	across, down := ceil(layout.width, layout.blockWidth), ceil(layout.height, layout.blockHeight)
	blocks := make([]block, count)
	for i := range blocks {
		index := first + int64(i)
		block := block{index: index, area: area{
			x: index % across * layout.blockWidth, y: index / across % down * layout.blockHeight,
			width: layout.blockWidth, height: layout.blockHeight,
		}}
		if !layout.isTiled { // the last strip is shorter
			block.area.height = min(layout.blockHeight, layout.height-block.area.y)
		}
		block.length = layout.storedRow() * block.area.height
		if layout.isPacked() && reader.parser.file.isLSM {
			// The file says how long it is when it is unpacked. LZW makes nothing twice as long.
			block.length = min(2*block.length, size-offsets[i])
		} else if layout.isPacked() {
			block.length = lengths[i]
		} else if lengths[i] != 0 && lengths[i] < block.length {
			return nil, damaged("a strip or tile is too short")
		}
		if offsets[i] != 0 && block.length != 0 {
			block.at = offsets[i] + source.behind
			if block.at < 0 || block.length < 0 || block.at > size-block.length {
				return nil, damaged("a strip or tile is not in the file")
			}
		}
		blocks[i] = block
	}
	return blocks, nil
}
