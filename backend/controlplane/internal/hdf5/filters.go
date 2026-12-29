package hdf5

import (
	"context"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5/filters"
)

// maxFilters is a limit of the library.
const maxFilters = 32

// filters reads the message about what was done to the pieces of a data set before they were written, in
// this order.
func (cursor *cursor) filters() []filters.Filter {
	version := cursor.number(1)
	count := cursor.number(1)
	switch version {
	case 1:
		cursor.take(6)
	case 2:
	default:
		cursor.err = unsupported("filters of a later version")
	}
	if count > maxFilters {
		cursor.err = damaged("too many filters")
	}
	var steps []filters.Filter
	for ; count > 0 && cursor.err == nil; count-- {
		step := filters.Filter{ID: cursor.number(2)}
		name := int64(0)
		if version == 1 || step.ID >= 256 {
			name = cursor.size(2)
		}
		cursor.take(2)
		settings := cursor.size(2)
		cursor.take(name)
		values := cursor.take(4 * settings)
		for ; len(values) >= 4 && len(step.Settings) < filters.MaxSettings; values = values[4:] {
			step.Settings = append(step.Settings, little.Uint32(values))
		}
		if version == 1 && settings%2 != 0 {
			cursor.take(4)
		}
		steps = append(steps, step)
	}
	return steps
}

// unpack undoes the filters of a piece, except those that were skipped. size is how many bytes it has
// then.
func (dataset *Dataset) unpack(ctx context.Context, data []byte, skipped uint32, size int64) ([]byte, error) {
	most := size
	for _, step := range dataset.filters {
		if step.ID == filters.Checksum {
			most += filters.ChecksumBytes
		}
	}
	for i, step := range slices.Backward(dataset.filters) {
		if skipped>>i&1 != 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var err error
		if data, err = step.Undo(data, most); err != nil {
			return nil, damaged(err.Error())
		}
	}
	if int64(len(data)) != size {
		return nil, damaged(filters.ErrBroken.Error())
	}
	return data, nil
}
