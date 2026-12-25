package tiff

import (
	"context"
	"errors"
	"io"
	"sync"
)

// errKept means that the caller's Blocks gave something else than what was put there.
var errKept = errors.New("a kept strip or tile has another size")

// packed reads strips or tiles that can only be unpacked as a whole. Of strips that are kept
// together there are all.
func (reader *reader) packed(
	ctx context.Context, page *page, extra []byte, blocks []block, target *target,
) error {
	layout, together := page.layout, page.layout.keptTogether()
	ahead := &ahead{source: reader.parser.source.source, blocks: blocks}
	for i := int64(0); i < int64(len(blocks)); i += together {
		kept := blocks[i:min(i+together, int64(len(blocks)))]
		size, isThere := int64(0), false
		for _, block := range kept {
			size += layout.unpackedBytes(block.area.height)
			isThere = isThere || block.at != 0
		}
		if isThere {
			key := BlockKey{page.directory, kept[0].index, layout.photometric == palette}
			samples, err := reader.blocks.Get(ctx, key, size, func(ctx context.Context) ([]byte, error) {
				return reader.parser.file.unpackAll(ctx, layout, extra, ahead, i, size, kept)
			})
			if err != nil {
				return err
			}
			if int64(len(samples)) != size {
				return errKept
			}
			for _, block := range kept {
				part := samples[:layout.unpackedBytes(block.area.height)]
				samples = samples[len(part):]
				target.put(ready{
					block.area, part, layout.readyBytes(layout.storedRow()), layout.readyTogether(),
				})
			}
		}
		for _, block := range kept {
			if block.at == 0 {
				target.fill(block.area, layout.emptyColor(extra))
			}
		}
	}
	return nil
}

// unpackedBytes is the size of so many rows of a strip or tile whose samples are ready.
func (layout *layout) unpackedBytes(rows int64) int64 {
	return layout.readyBytes(layout.storedRow()) * rows
}

// unpackAll unpacks strips or tiles one after the other. One that was never written is zero. The
// first has a number in the list that is read ahead.
func (file *File) unpackAll(
	ctx context.Context, layout *layout, extra []byte, ahead *ahead, first, size int64, blocks []block,
) ([]byte, error) {
	unpack := func(i int, block block) ([]byte, error) {
		packed, err := ahead.block(ctx, int(first)+i, 2*layout.unpackedBytes(block.area.height)+maxRead)
		if err != nil {
			return nil, err
		}
		return file.unpack(layout, extra, packed, block.area)
	}
	if len(blocks) == 1 {
		return unpack(0, blocks[0])
	}
	all := make([]byte, size)
	rest := all
	for i, block := range blocks {
		if block.at != 0 {
			samples, err := unpack(i, block)
			if err != nil {
				return nil, err
			}
			copy(rest, samples)
		}
		rest = rest[layout.unpackedBytes(block.area.height):]
	}
	return all, nil
}

// ahead reads strips or tiles as they are in the file. A plane can have hundreds of small ones
// side by side, so those behind the one that is asked for are read with it.
type ahead struct {
	source io.ReaderAt
	blocks []block

	mutex sync.Mutex
	bytes []byte
	at    int64 // where bytes are in the file
}

// block returns a strip or tile, but not more than a number of bytes. What a file claims beyond
// that cannot belong to it.
func (ahead *ahead) block(ctx context.Context, index int, limit int64) ([]byte, error) {
	ahead.mutex.Lock()
	defer ahead.mutex.Unlock()
	block := ahead.blocks[index]
	length := min(block.length, limit)
	start := block.at - ahead.at
	if start < 0 || start > int64(len(ahead.bytes))-length {
		end := block.at + length
		for _, next := range ahead.blocks[index+1:] {
			if next.at < end || next.at > end+maxGap || next.at+next.length > block.at+maxRead {
				break
			}
			end = next.at + next.length
		}
		buffer := make([]byte, end-block.at)
		if err := (until{ctx, ahead.source}).readFull(buffer, block.at); err != nil {
			return nil, err
		}
		ahead.bytes, ahead.at, start = buffer, block.at, 0
	}
	return ahead.bytes[start : start+length], nil
}
