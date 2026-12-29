package raster

import (
	"context"
	"errors"
	"image/jpeg"
	"image/png"
	"io"
)

// input gives a decoder the bytes of a file from the first one on, until the context ends. It
// keeps the error of the disk, because the decoders put some of them into their own words.
type input struct {
	ctx  context.Context
	file io.Reader
	err  error
}

func newInput(ctx context.Context, content *io.SectionReader) *input {
	return &input{ctx: ctx, file: io.NewSectionReader(content, 0, content.Size())}
}

func (in *input) Read(p []byte) (int, error) {
	if in.err == nil {
		in.err = in.ctx.Err()
	}
	if in.err != nil {
		return 0, in.err
	}
	n, err := in.file.Read(p)
	if err != nil && err != io.EOF {
		in.err = err
	}
	return n, err
}

// explain tells what the error of a decoder means. If there is none, or one of this package, it
// asks only whether the disk failed.
func (in *input) explain(err error) error {
	var ofPNG png.UnsupportedError
	var ofJPEG jpeg.UnsupportedError
	switch {
	case in.err != nil:
		return in.err
	case err == nil, errors.Is(err, ErrDamaged), errors.Is(err, ErrUnsupported):
		return err
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		return damaged("the file ends too early")
	case errors.As(err, &ofPNG):
		return unsupported(string(ofPNG))
	case errors.As(err, &ofJPEG):
		return unsupported(string(ofJPEG))
	default:
		return damaged(err.Error())
	}
}
