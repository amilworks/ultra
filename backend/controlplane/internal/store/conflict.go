package store

import "fmt"

// conflictError is an ErrConflict that reads as its reason alone. Handlers
// still answer it with 409 (errors.Is matches ErrConflict), and the client
// sees "the training job lease is no longer held" rather than
// "already exists: the training job lease is no longer held".
type conflictError string

func (e conflictError) Error() string { return string(e) }

func (e conflictError) Unwrap() error { return ErrConflict }

// Conflictf returns a conflict whose message is only the formatted reason.
func Conflictf(format string, args ...any) error {
	return conflictError(fmt.Sprintf(format, args...))
}
