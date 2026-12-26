// Package hdf5 reads HDF5 files: which groups and data sets they have, what is attached to these, and any
// box of the numbers in a data set.
//
// HDF5 is a file system inside a file, with several generations of structures for the same things. Which
// one a file has depends on the program that wrote it, so all of them are read. Nothing leads out of the
// file: links to other files and data in other files are not followed. What the package does not know it
// refuses.
//
// The names in the comments are those of the description of the format, version 3.0, and of the C library.
package hdf5

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"
)

// Errors that are answered differently. Any other error comes from the reader of the file, the
// context or the caller's Blocks, and is passed on as it is.
var (
	// ErrDamaged means that a part of the file is wrong or missing.
	ErrDamaged = errors.New("the file is damaged")
	// ErrUnsupported means that the file is in order, but has something that is not read. The text of the
	// error says what it is.
	ErrUnsupported = errors.New("this is not supported")
)

func damaged(what string) error { return fmt.Errorf("%w: %s", ErrDamaged, what) }

func unsupported(what string) error { return fmt.Errorf("%w: %s", ErrUnsupported, what) }

// isAbout reports whether an error is about what is in the file, and not about the reader or the context.
func isAbout(err error) bool { return errors.Is(err, ErrDamaged) || errors.Is(err, ErrUnsupported) }

const (
	// maxStructure is the most bytes that are read, kept or compared to learn what is in a file.
	maxStructure = 128 << 20
	// maxChunks is the most pieces that the data sets of a file may be cut into together. The place of
	// each stays in memory, in 16 bytes.
	maxChunks = 1 << 20
	// maxRank is a limit of the format.
	maxRank = 32
)

const signature = "\x89HDF\r\n\x1a\n"

// nowhere is the place of something that is not in the file.
const nowhere = -1

// little is the order of the bytes in all structures.
var little = binary.LittleEndian

// File reads the structure of a file. It belongs to one goroutine and one call.
type File struct {
	source until
	size   int64
	// base is where the file begins. All places are counted from there. Anything may stand before it.
	base int64
	// placeBytes and lengthBytes are how many bytes a place and a length have.
	placeBytes, lengthBytes int64
	// root is where the header of the first group is.
	root int64
	// spent is how many bytes of structure have been read, kept or compared, and chunks how many pieces found.
	spent, chunks int64
	// groups are the links in the groups that were read, by the places of their headers.
	groups map[int64][]link
	// ignoresChecksums is for tests, which could not get past them with broken files.
	ignoresChecksums bool
}

// Open finds out whether something is an HDF5 file, and where its first group is.
func Open(ctx context.Context, source io.ReaderAt, size int64) (*File, error) {
	file := &File{source: until{ctx, source}, size: size, groups: map[int64][]link{}}
	return file, file.open()
}

// open looks for the superblock at the beginning, and then at 512, 1024 and so on.
func (file *File) open() error {
	const most = 128 // bytes of a superblock
	for at := int64(0); at <= file.size-int64(len(signature)); at = max(2*at, 512) {
		start, err := file.bytes(at, min(most, file.size-at))
		if err != nil {
			return err
		}
		if string(start[:len(signature)]) == signature {
			file.base = at
			return file.superblock(start)
		}
	}
	return unsupported("it is no HDF5 file")
}

func (file *File) superblock(start []byte) error {
	cursor := &cursor{file: file, data: start[len(signature):]}
	version := cursor.number(1)
	switch version {
	case 0, 1:
		cursor.take(4) // versions of other structures, which have one of their own today
	case 2, 3:
	default:
		return unsupported("a file of a later version")
	}
	file.placeBytes, file.lengthBytes = int64(cursor.number(1)), int64(cursor.number(1))
	for _, bytes := range []int64{file.placeBytes, file.lengthBytes} {
		if bytes != 2 && bytes != 4 && bytes != 8 {
			return damaged("it has places of a size that is not known")
		}
	}
	switch version {
	case 0:
		cursor.take(1 + 2 + 2 + 4)
	case 1:
		cursor.take(1 + 2 + 2 + 4 + 2 + 2)
	default:
		cursor.take(1)
	}
	base := cursor.size(file.placeBytes)
	cursor.place() // of the free space, or of the extension of the superblock
	end := cursor.size(file.placeBytes)
	if version < 2 {
		cursor.place() // of the information about the driver
		cursor.place() // of the name of the first group
	}
	file.root = cursor.place()
	if version >= 2 {
		cursor.take(checksumBytes)
	}
	if cursor.err != nil || end < base || file.root == nowhere {
		return damaged("its beginning is wrong")
	}
	if version >= 2 {
		if err := file.verify(start[:len(start)-len(cursor.data)]); err != nil {
			return err
		}
	}
	// Something may have been put in front of the file, or taken away. The library allows for that, too.
	if end-base > file.size-file.base {
		return damaged("it ends too early")
	}
	return nil
}

// until is a reader that stops when its context ends.
type until struct {
	ctx    context.Context
	source io.ReaderAt
}

// readFull fills a buffer from a place of the file.
func (until until) readFull(buffer []byte, at int64) error {
	if err := until.ctx.Err(); err != nil {
		return err
	}
	if at < 0 {
		return damaged("a part is not where it should be")
	}
	if count, err := until.source.ReadAt(buffer, at); count < len(buffer) {
		if errors.Is(err, io.EOF) {
			return damaged("it ends too early")
		}
		return err
	}
	return nil
}

// bytes returns a part of the structure of the file.
func (file *File) bytes(at, count int64) ([]byte, error) {
	if at < 0 || count < 0 || at > file.size-count {
		return nil, damaged("it ends too early")
	}
	// Going to a place costs as much as some bytes. So a tree whose nodes lead to each other ends soon.
	const least = 256
	if err := file.spend(max(count, least)); err != nil {
		return nil, err
	}
	buffer := make([]byte, count)
	return buffer, file.source.readFull(buffer, at)
}

// spend counts bytes that are about to be read, kept or compared. If they are too many, it returns an error.
// So a small file cannot ask for much by leading to the same place again and again.
func (file *File) spend(bytes int64) error {
	if bytes > maxStructure-file.spent {
		return unsupported("more than 128 MiB of structure")
	}
	file.spent += bytes
	return nil
}

// some returns a part of the structure whose length is not known yet, up to the end of the file.
func (file *File) some(at, count int64) ([]byte, error) {
	if at < 0 || at > file.size {
		return nil, damaged("a part is not where it should be")
	}
	return file.bytes(at, min(count, file.size-at))
}

// block returns what is in a structure that begins with a name of four letters and ends with a checksum,
// which has been compared.
func (file *File) block(at, count int64, name string) (*cursor, error) {
	data, err := file.bytes(at, count)
	if err != nil {
		return nil, err
	}
	if len(data) < len(name)+checksumBytes || string(data[:len(name)]) != name {
		return nil, damaged("a structure is not where it should be")
	}
	if err := file.verify(data); err != nil {
		return nil, err
	}
	return &cursor{file: file, data: data[len(name) : len(data)-checksumBytes]}, nil
}

// verify compares the checksum at the end of a structure.
func (file *File) verify(data []byte) error {
	end := len(data) - checksumBytes
	if end < 0 || !file.ignoresChecksums && little.Uint32(data[end:]) != checksum(data[:end]) {
		return damaged("a checksum is wrong")
	}
	return nil
}

// cursor takes the parts of a structure one after the other. Once something is missing, everything is 0,
// and err says so.
type cursor struct {
	file *File
	data []byte
	err  error
}

func (cursor *cursor) take(count int64) []byte {
	if count < 0 || count > int64(len(cursor.data)) {
		cursor.data = nil
		if cursor.err == nil {
			cursor.err = damaged("a structure ends too early")
		}
		return nil
	}
	part := cursor.data[:count:count]
	cursor.data = cursor.data[count:]
	return part
}

// expect takes the version of a structure, of which only one is known.
func (cursor *cursor) expect(version uint64) {
	if cursor.number(1) != version && cursor.err == nil {
		cursor.err = unsupported("a structure of a later version")
	}
}

// number takes a whole number that has up to 8 bytes.
func (cursor *cursor) number(bytes int64) uint64 {
	var number uint64
	for i, part := range cursor.take(bytes) {
		number |= uint64(part) << (8 * i)
	}
	return number
}

// size takes a number that counts something. It is never negative.
func (cursor *cursor) size(bytes int64) int64 {
	number := cursor.number(bytes)
	if number > 1<<60 {
		cursor.err = damaged("a number is too large")
		return 0
	}
	return int64(number)
}

// sizeOrNone takes such a number, which is -1 if all its bits are set.
func (cursor *cursor) sizeOrNone(bytes int64) int64 {
	if bytes <= int64(len(cursor.data)) && !slices.ContainsFunc(cursor.data[:bytes], func(part byte) bool { return part != 0xff }) {
		cursor.take(bytes)
		return -1
	}
	return cursor.size(bytes)
}

// length takes a number that has the size that lengths have in this file. It is -1 if there is no limit.
func (cursor *cursor) length() int64 { return cursor.sizeOrNone(cursor.file.lengthBytes) }

// place takes a place in the file, or nowhere.
func (cursor *cursor) place() int64 {
	if at := cursor.sizeOrNone(cursor.file.placeBytes); at >= 0 {
		return at + cursor.file.base
	}
	return nowhere
}

// product multiplies sizes from a file. It reports whether the result stays far from the largest number
// there is.
func product(factors ...int64) (int64, bool) {
	product := int64(1)
	for _, factor := range factors {
		if factor < 0 || factor > 0 && product > (1<<60)/factor {
			return 0, false
		}
		product *= factor
	}
	return product, true
}

// parts is how many parts of one length are needed for another one.
func parts(length, part int64) int64 { return (length + part - 1) / part }
