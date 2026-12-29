package raster

import (
	"errors"
	"fmt"
)

// Every error is one of these two, or the one of the reader or the context as it came.
var (
	// ErrDamaged means that the file breaks the rules of its format, or ends too early.
	ErrDamaged = errors.New("the picture is damaged")
	// ErrUnsupported means that the file may be fine, but is not read by this package. The text
	// of the error names the reason.
	ErrUnsupported = errors.New("the picture is not supported")
)

func damaged(why string) error {
	return fmt.Errorf("%w: %s", ErrDamaged, why)
}

func unsupported(what string) error {
	return fmt.Errorf("%w: %s", ErrUnsupported, what)
}
