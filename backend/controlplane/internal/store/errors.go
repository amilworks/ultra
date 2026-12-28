package store

import "errors"

// The errors both stores answer with. Callers tell them apart with errors.Is.
var (
	ErrNotFound                      = errors.New("not found")
	ErrConflict                      = errors.New("already exists")
	ErrParentNotFolder               = errors.New("parent collection must be a folder")
	ErrNoteRevisionConflict          = errors.New("note revision conflict")
	ErrNoteReadTokenInvalid          = errors.New("note read token is invalid or expired")
	ErrNoteProposalExpired           = errors.New("note append proposal expired")
	ErrNoteUndoConflict              = errors.New("note append can no longer be undone safely")
	ErrNoteRetrievalBudget           = errors.New("note retrieval budget exhausted")
	ErrNoteSearchTimeout             = errors.New("note search timed out")
	ErrNoteAppendIdempotencyConflict = errors.New("note append idempotency key is bound to another request")
	ErrNoteAppendNotCommitted        = errors.New("note append request was not committed")
	ErrNoteCreateIdempotencyConflict = errors.New("note create idempotency key is bound to another request")
	ErrNoteCreateReplayDeleted       = errors.New("note create replay target was deleted")
)
