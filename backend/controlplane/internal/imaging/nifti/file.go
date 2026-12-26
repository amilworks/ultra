package nifti

import (
	"compress/gzip"
	"io"
	"os"
	"strings"
)

// IsGzip reports whether the name says that the file is packed.
func IsGzip(path string) bool {
	return strings.HasSuffix(strings.ToLower(strings.TrimSpace(path)), ".gz")
}

// content is what is in a file once it is unpacked.
type content interface {
	io.ReaderAt
	io.Closer
}

func open(path string) (content, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if !IsGzip(path) {
		return file, nil
	}
	reader, err := gzip.NewReader(file)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	return &unpacker{file: file, reader: reader}, nil
}

// unpacker reads a packed file, which only goes forwards: to go back, it starts again at the beginning. Unlike other
// io.ReaderAt it is for one goroutine.
type unpacker struct {
	file   *os.File
	reader *gzip.Reader
	next   int64 // where in the content reader is
}

func (u *unpacker) ReadAt(data []byte, offset int64) (int, error) {
	if offset < u.next {
		if _, err := u.file.Seek(0, io.SeekStart); err != nil {
			return 0, err
		}
		if err := u.reader.Reset(u.file); err != nil {
			return 0, err
		}
		u.next = 0
	}
	skipped, err := io.CopyN(io.Discard, u.reader, offset-u.next)
	u.next += skipped
	if err != nil {
		return 0, err
	}
	read, err := io.ReadFull(u.reader, data)
	u.next += int64(read)
	return read, err
}

func (u *unpacker) Close() error { return u.file.Close() }
