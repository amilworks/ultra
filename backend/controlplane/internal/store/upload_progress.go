package store

import (
	"fmt"
	"strings"
)

var (
	errVerifiedChunk       = fmt.Errorf("%w: verified upload chunk cannot be replaced with different bytes", ErrConflict)
	errUploadFileCompleted = fmt.Errorf("%w: a completed file of an upload stays completed", ErrConflict)
	errUploadOver          = fmt.Errorf("%w: an upload that is over stays as it is", ErrConflict)
)

func uploadOver(status string) bool { return status == "completed" || status == "canceled" }

// takesBackUploadFile reports whether a change would undo that a file is completed.
func takesBackUploadFile(before string, after string) bool {
	return before == "completed" && strings.TrimSpace(after) != "completed"
}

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
