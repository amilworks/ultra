// Package storedzip lays files out as a ZIP archive that is never written anywhere. The files go in
// as they are, so the length of the archive is known before any of them is read, and a reader can
// begin at every byte of it.
package storedzip

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

// File is one entry. Its name has "/" between folders.
type File struct {
	Name string
	Size int64
}

// Archive knows where everything lies. Readers of the same archive share what they find out about the
// files.
type Archive struct {
	files []File
	// stamp is one time for all entries, as MS-DOS wrote it.
	stamp uint32
	// directory is where the list at the end of the archive begins, and size is where the archive ends.
	directory, size int64

	mu   sync.Mutex
	sums []sum
}

// sum is the CRC-32 of the first bytes of a file. An archive has that of each file in front of it, and
// again at the end.
type sum struct {
	value uint32
	upTo  int64
}

const (
	localHeaderLength    = 30
	directoryEntryLength = 46
	// Sizes that need 64 bits lie behind the name, two of them in front of a file, three at the end.
	localSizesLength     = 4 + 2*8
	directorySizesLength = 4 + 3*8

	inBehindName  = math.MaxUint32
	versionPlain  = 10
	version64     = 45
	flagUTF8      = 1 << 11
	madeByUnix    = 3 << 8
	regularFile   = 0o100644 << 16
	mostEntries16 = math.MaxUint16
)

var errTooLarge = errors.New("the files are too large for one archive")

// New lays an archive out. The order of the files is that of the archive.
func New(files []File, modified time.Time) (*Archive, error) {
	archive := &Archive{files: files, stamp: stampOf(modified), sums: make([]sum, len(files))}
	var directory, size int64
	for _, file := range files {
		if file.Name == "" || len(file.Name) > math.MaxUint16 || file.Size < 0 {
			return nil, fmt.Errorf("%q cannot be an entry of an archive", file.Name)
		}
		directory += directoryLength(file, size)
		size += localLength(file) + file.Size
		if size < 0 || directory < 0 {
			return nil, errTooLarge
		}
	}
	archive.directory = size
	archive.size = size + directory + int64(len(archive.end()))
	if archive.size < size {
		return nil, errTooLarge
	}
	return archive, nil
}

// Size is the length of the archive in bytes.
func (archive *Archive) Size() int64 {
	return archive.size
}

// stampOf turns a time into that of MS-DOS, which counts in steps of two seconds from 1980 on.
func stampOf(modified time.Time) uint32 {
	at := modified.UTC()
	if at.Year() < 1980 {
		return 1<<21 | 1<<16
	}
	day := uint32(min(at.Year()-1980, 127))<<9 | uint32(at.Month())<<5 | uint32(at.Day())
	return day<<16 | uint32(at.Hour())<<11 | uint32(at.Minute())<<5 | uint32(at.Second()/2)
}

func isLarge(size int64) bool {
	return size >= inBehindName
}

func localLength(file File) int64 {
	length := localHeaderLength + len(file.Name)
	if isLarge(file.Size) {
		length += localSizesLength
	}
	return int64(length)
}

func directoryLength(file File, at int64) int64 {
	length := directoryEntryLength + len(file.Name)
	if isLarge(file.Size) || isLarge(at) {
		length += directorySizesLength
	}
	return int64(length)
}

func flagsOf(name string) uint16 {
	for index := range len(name) {
		if name[index] >= 0x80 {
			return flagUTF8
		}
	}
	return 0
}

// local is what stands in front of a file.
func (archive *Archive) local(file File, sum uint32) []byte {
	order := binary.LittleEndian
	header := make([]byte, 0, localLength(file))
	version, size, behind := uint16(versionPlain), uint32(inBehindName), 0
	if isLarge(file.Size) {
		version, behind = version64, localSizesLength
	} else {
		size = uint32(file.Size)
	}
	header = append(header, "PK\x03\x04"...)
	header = order.AppendUint16(header, version)
	header = order.AppendUint16(header, flagsOf(file.Name))
	header = order.AppendUint16(header, 0) // stored
	header = order.AppendUint32(header, archive.stamp)
	header = order.AppendUint32(header, sum)
	header = order.AppendUint32(header, size)
	header = order.AppendUint32(header, size)
	header = order.AppendUint16(header, uint16(len(file.Name)))
	header = order.AppendUint16(header, uint16(behind))
	header = append(header, file.Name...)
	if behind > 0 {
		header = order.AppendUint16(header, 1)
		header = order.AppendUint16(header, 2*8)
		header = order.AppendUint64(header, uint64(file.Size))
		header = order.AppendUint64(header, uint64(file.Size))
	}
	return header
}

// entry is what the list at the end says about a file.
func (archive *Archive) entry(file File, sum uint32, at int64) []byte {
	order := binary.LittleEndian
	header := make([]byte, 0, directoryLength(file, at))
	version, size, place, behind := uint16(versionPlain), uint32(inBehindName), uint32(inBehindName), 0
	if isLarge(file.Size) || isLarge(at) {
		version, behind = version64, directorySizesLength
	} else {
		size, place = uint32(file.Size), uint32(at)
	}
	header = append(header, "PK\x01\x02"...)
	header = order.AppendUint16(header, madeByUnix|version64)
	header = order.AppendUint16(header, version)
	header = order.AppendUint16(header, flagsOf(file.Name))
	header = order.AppendUint16(header, 0) // stored
	header = order.AppendUint32(header, archive.stamp)
	header = order.AppendUint32(header, sum)
	header = order.AppendUint32(header, size)
	header = order.AppendUint32(header, size)
	header = order.AppendUint16(header, uint16(len(file.Name)))
	header = order.AppendUint16(header, uint16(behind))
	header = append(header, 0, 0, 0, 0, 0, 0) // no comment, the first disk, binary
	header = order.AppendUint32(header, regularFile)
	header = order.AppendUint32(header, place)
	header = append(header, file.Name...)
	if behind > 0 {
		header = order.AppendUint16(header, 1)
		header = order.AppendUint16(header, 3*8)
		header = order.AppendUint64(header, uint64(file.Size))
		header = order.AppendUint64(header, uint64(file.Size))
		header = order.AppendUint64(header, uint64(at))
	}
	return header
}

// end says where the list is.
func (archive *Archive) end() []byte {
	order := binary.LittleEndian
	count, length := uint64(len(archive.files)), uint64(0)
	var at int64
	for _, file := range archive.files {
		length += uint64(directoryLength(file, at))
		at += localLength(file) + file.Size
	}
	directory := uint64(at)
	var end []byte
	if count >= mostEntries16 || length >= inBehindName || directory >= inBehindName {
		end = append(end, "PK\x06\x06"...)
		end = order.AppendUint64(end, 56-12)
		end = order.AppendUint16(end, madeByUnix|version64)
		end = order.AppendUint16(end, version64)
		end = order.AppendUint32(end, 0)
		end = order.AppendUint32(end, 0)
		end = order.AppendUint64(end, count)
		end = order.AppendUint64(end, count)
		end = order.AppendUint64(end, length)
		end = order.AppendUint64(end, directory)
		end = append(end, "PK\x06\x07"...)
		end = order.AppendUint32(end, 0)
		end = order.AppendUint64(end, directory+length)
		end = order.AppendUint32(end, 1)
		count, length, directory = mostEntries16, inBehindName, inBehindName
	}
	end = append(end, "PK\x05\x06"...)
	end = order.AppendUint16(end, 0)
	end = order.AppendUint16(end, 0)
	end = order.AppendUint16(end, uint16(count))
	end = order.AppendUint16(end, uint16(count))
	end = order.AppendUint32(end, uint32(length))
	end = order.AppendUint32(end, uint32(directory))
	return order.AppendUint16(end, 0)
}
