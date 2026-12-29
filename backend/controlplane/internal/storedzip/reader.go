package storedzip

import (
	"context"
	"errors"
	"hash/crc32"
	"io"
)

// Content is a file that is being read.
type Content interface {
	io.ReaderAt
	io.Closer
}

// Open opens a file. It fails if the file no longer has its size.
type Open func(file File) (Content, error)

// bufferSize is how much of a file is read at once. A file that fits is read only once.
const bufferSize = 1 << 20

// Reader reads an archive from any place on.
type Reader struct {
	archive *Archive
	ctx     context.Context
	open    Open
	// at is the place of the next byte.
	at int64
	// step is the part of the archive that is being read, start its place, and place that of the file
	// which it belongs to. A step is a file with its header, an entry of the list, or the end.
	step         int
	start, place int64
	header       []byte // of the step, once it is known

	content Content
	opened  int // which file content is
	buffer  []byte
	isHeld  bool // whether the buffer has all of the opened file
	failure error
}

// Read begins at the start of the archive. The context ends the reading, also between two files.
func (archive *Archive) Read(ctx context.Context, open Open) *Reader {
	return &Reader{archive: archive, ctx: ctx, open: open, opened: -1}
}

// Err is what ended the reading, and nil if nothing did. Somebody who leaves is no error of the files,
// but one of the context.
func (reader *Reader) Err() error {
	return reader.failure
}

// Close closes the file that is being read.
func (reader *Reader) Close() error {
	content := reader.content
	reader.content, reader.opened, reader.isHeld = nil, -1, false
	if content == nil {
		return nil
	}
	return content.Close()
}

// Seek goes to another place. Nothing is read for that.
func (reader *Reader) Seek(offset int64, whence int) (int64, error) {
	switch whence {
	case io.SeekCurrent:
		offset += reader.at
	case io.SeekEnd:
		offset += reader.archive.size
	}
	if offset < 0 {
		return 0, errors.New("a place in front of the archive")
	}
	if offset < reader.start {
		reader.step, reader.start, reader.place, reader.header = 0, 0, 0, nil
	}
	reader.at = offset
	return offset, nil
}

func (reader *Reader) Read(to []byte) (read int, err error) {
	for read < len(to) && reader.at < reader.archive.size && reader.failure == nil {
		count, err := reader.readStep(to[read:])
		read += count
		reader.at += int64(count)
		reader.failure = err
	}
	if read == 0 && len(to) > 0 && reader.failure == nil {
		return 0, io.EOF
	}
	return read, reader.failure
}

// readStep reads from the step that has the next byte.
func (reader *Reader) readStep(to []byte) (int, error) {
	for {
		length := reader.length()
		if reader.at < reader.start+length {
			break
		}
		reader.next(length)
	}
	if err := reader.ctx.Err(); err != nil {
		return 0, err
	}
	within := reader.at - reader.start
	if reader.header == nil {
		header, err := reader.headerOf()
		if err != nil {
			return 0, err
		}
		reader.header = header
	}
	if within < int64(len(reader.header)) {
		return copy(to, reader.header[within:]), nil
	}
	return reader.readFile(to, within-int64(len(reader.header)))
}

// length is that of the step.
func (reader *Reader) length() int64 {
	files := reader.archive.files
	switch step := reader.step; {
	case step < len(files):
		return localLength(files[step]) + files[step].Size
	case step < 2*len(files):
		return directoryLength(files[step-len(files)], reader.place)
	}
	return reader.archive.size - reader.start
}

func (reader *Reader) next(length int64) {
	files := reader.archive.files
	if reader.step >= len(files) && reader.step < 2*len(files) {
		file := files[reader.step-len(files)]
		reader.place += localLength(file) + file.Size
	}
	reader.start += length
	reader.step++
	reader.header = nil
}

func (reader *Reader) headerOf() ([]byte, error) {
	archive := reader.archive
	files := archive.files
	step := reader.step
	if step >= 2*len(files) {
		return archive.end(), nil
	}
	index := step % len(files)
	sum, err := reader.sum(index)
	if err != nil {
		return nil, err
	}
	if step < len(files) {
		return archive.local(files[index], sum), nil
	}
	return archive.entry(files[index], sum, reader.place), nil
}

// readFile reads from the file of the step.
func (reader *Reader) readFile(to []byte, at int64) (int, error) {
	index, size := reader.step, reader.archive.files[reader.step].Size
	to = to[:min(int64(len(to)), size-at)]
	if size <= bufferSize {
		if err := reader.hold(index); err != nil {
			return 0, err
		}
		return copy(to, reader.buffer[at:size]), nil
	}
	if err := reader.openFile(index); err != nil {
		return 0, err
	}
	return readFull(reader.content, to, at)
}

// hold reads a small file whole.
func (reader *Reader) hold(index int) error {
	if reader.opened == index && reader.isHeld {
		return nil
	}
	if err := reader.openFile(index); err != nil {
		return err
	}
	if _, err := readFull(reader.content, reader.buffer[:reader.archive.files[index].Size], 0); err != nil {
		return err
	}
	reader.isHeld = true
	return nil
}

func (reader *Reader) openFile(index int) error {
	if reader.opened == index {
		return nil
	}
	if err := reader.Close(); err != nil {
		return err
	}
	content, err := reader.open(reader.archive.files[index])
	if err != nil {
		return err
	}
	if reader.buffer == nil {
		reader.buffer = make([]byte, bufferSize)
	}
	reader.content, reader.opened = content, index
	return nil
}

// sum gives the CRC-32 of a file, and reads what nobody has read yet for it. What a reader has found out
// stays, also if it stops in the middle, so that the next one goes on there.
func (reader *Reader) sum(index int) (uint32, error) {
	archive := reader.archive
	size := archive.files[index].Size
	archive.mu.Lock()
	known := archive.sums[index]
	archive.mu.Unlock()
	if known.upTo == size {
		return known.value, nil
	}
	if size <= bufferSize {
		if err := reader.hold(index); err != nil {
			return 0, err
		}
		known = sum{value: crc32.ChecksumIEEE(reader.buffer[:size]), upTo: size}
		archive.learn(index, known)
		return known.value, nil
	}
	if err := reader.openFile(index); err != nil {
		return 0, err
	}
	for known.upTo < size {
		if err := reader.ctx.Err(); err != nil {
			return 0, err
		}
		piece := reader.buffer[:min(bufferSize, size-known.upTo)]
		if _, err := readFull(reader.content, piece, known.upTo); err != nil {
			return 0, err
		}
		known.value = crc32.Update(known.value, crc32.IEEETable, piece)
		known.upTo += int64(len(piece))
		archive.learn(index, known)
	}
	return known.value, nil
}

func (archive *Archive) learn(index int, known sum) {
	archive.mu.Lock()
	defer archive.mu.Unlock()
	if known.upTo > archive.sums[index].upTo {
		archive.sums[index] = known
	}
}

func readFull(from io.ReaderAt, to []byte, at int64) (int, error) {
	count, err := from.ReadAt(to, at)
	if count == len(to) {
		return count, nil
	}
	if err == nil || errors.Is(err, io.EOF) {
		err = io.ErrUnexpectedEOF
	}
	return count, err
}
