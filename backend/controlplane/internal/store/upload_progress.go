package store

import (
	"fmt"
	"strings"
)

var errVerifiedChunk = fmt.Errorf("%w: verified upload chunk cannot be replaced with different bytes", ErrConflict)

// uploadProgress is what a file or a piece of it adds to the byte counters of
// its upload session.
type uploadProgress struct {
	Received  int64
	Verified  int64
	Committed int64
}

func (p uploadProgress) minus(other uploadProgress) uploadProgress {
	return uploadProgress{p.Received - other.Received, p.Verified - other.Verified, p.Committed - other.Committed}
}

func uploadFileProgress(status string, sizeBytes int64) uploadProgress {
	if strings.TrimSpace(status) == "completed" {
		return uploadProgress{Committed: sizeBytes}
	}
	return uploadProgress{}
}

func uploadChunkProgress(status string, sizeBytes int64) uploadProgress {
	switch strings.TrimSpace(status) {
	case "received":
		return uploadProgress{Received: sizeBytes}
	case "verified":
		return uploadProgress{Received: sizeBytes, Verified: sizeBytes}
	default:
		return uploadProgress{}
	}
}
