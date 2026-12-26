package httpapi

import (
	"context"
	"errors"
	"io"
)

// lensForward reads a packed stream as if it were a file, as long as nobody goes back. The slice in the middle
// of a volume can be read like that, without unpacking the whole of it to the disk.
type lensForward struct {
	// ctx ends the reading when nobody waits for the picture any more.
	ctx    context.Context
	stream io.Reader
	at     int64
	// most is how far it reads.
	most int64
}

// lensForwardStep is how much is unpacked before it looks whether somebody still waits.
const lensForwardStep = 1 << 20

var errLensBack = errors.New("a packed file can only be read forwards")

func (forward *lensForward) ReadAt(into []byte, place int64) (int, error) {
	if place < forward.at {
		return 0, errLensBack
	}
	if place+int64(len(into)) > forward.most {
		return 0, lensUnsupported(lensReasonNoCoarseLevel)
	}
	for forward.at < place {
		if err := forward.ctx.Err(); err != nil {
			return 0, err
		}
		skipped, err := io.CopyN(io.Discard, forward.stream, min(place-forward.at, lensForwardStep))
		forward.at += skipped
		if err != nil {
			return 0, err
		}
	}
	read, err := io.ReadFull(forward.stream, into)
	forward.at += int64(read)
	return read, err
}
