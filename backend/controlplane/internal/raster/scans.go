package raster

import (
	"bytes"
	"io"
	"slices"
)

// JPEG turns each block of 8 x 8 samples into 64 coefficients, divides them by the steps of a
// table, and stores what is left as whole numbers. They come in scans. Most files have a single
// scan with everything. Others have one for each channel. In a progressive file every scan has
// only some of the coefficients, or some of their bits.

// mostScans is several times what programs write. A scan can go over a whole picture in a few
// bytes, so a small file with thousands of them would keep the decoder busy for minutes.
const mostScans = 100

// allBits are more than a scan can leave to later ones. They mean that none has come yet.
const allBits = 16

// jpegChannel is a channel of a JPEG file, and what the scans have brought of it so far.
type jpegChannel struct {
	name         byte
	across, down byte   // blocks in each unit of the picture
	table        byte   // the number of its table
	steps        []byte // what its first scan finds in that table. nil before that
	missing      []byte // how many bits of each coefficient have not come yet
}

// scanCheck knows how a JPEG file is put together, as far as it was read.
type scanCheck struct {
	progressive  bool
	across, down byte // the most blocks that a channel has
	channels     []*jpegChannel
	tables       [4][]byte      // as the file has defined them so far
	scan         []*jpegChannel // the channels of the present scan
	scans        int
}

// CheckScans refuses JPEG files that the decoder gets wrong without a word, also those that are strips
// or tiles of a TIFF. If a table or a scan is missing, it shows wrong samples. If a scan has only one
// of several channels, it can lose its place among the blocks: then it shows wrong samples too, or
// calls an intact file damaged. What the decoder finds out by itself is left to it.
//
// The standard allows a progressive file to leave out details for good. No program is known to do
// that, but a file whose last scans are lost looks the same.
func CheckScans(in io.Reader) error {
	var check scanCheck
	for segments := newSegments(in); segments.next(); {
		var err error
		switch marker := segments.marker; {
		case jpegHeader <= marker && marker <= jpegProgressive:
			check.header(marker, segments.content)
		case marker == jpegTable:
			check.define(segments.content)
		case marker == jpegScan:
			err = check.begin(segments.content)
		case jpegRestart <= marker && marker < jpegStart:
			err = check.restart()
		}
		if err != nil {
			return err
		}
		if !check.progressive && len(check.scan) > 0 && len(check.scan) == len(check.channels) {
			break // One scan has everything.
		}
	}
	return check.end()
}

func (check *scanCheck) header(marker byte, content []byte) {
	if check.channels != nil || len(content) < 6 || len(content) != 6+3*int(content[5]) {
		return // The decoder refuses a second header, and one whose length does not fit.
	}
	check.progressive = marker == jpegProgressive
	for channel := range slices.Chunk(content[6:], 3) {
		across, down := channel[1]>>4, channel[1]&15
		check.across, check.down = max(check.across, across), max(check.down, down)
		check.channels = append(check.channels, &jpegChannel{
			name: channel[0], across: across, down: down, table: channel[2] & 3,
			missing: bytes.Repeat([]byte{allBits}, 64),
		})
	}
}

func (check *scanCheck) define(content []byte) {
	for len(content) > 0 {
		size := 1 + 64<<(content[0]>>4&1) // the number of the table, and 64 steps of one or two bytes
		if len(content) < size {
			return
		}
		check.tables[content[0]&3] = bytes.Clone(content[1:size])
		content = content[size:]
	}
}

// begin reads what stands before the samples of a scan: the number of its channels, two bytes for
// each of them, the first and the last coefficient, and a byte with the bits that they lacked
// until now and will lack after this scan.
func (check *scanCheck) begin(content []byte) error {
	if check.scans++; check.scans > mostScans {
		return unsupported("very many scans")
	}
	check.scan = check.scan[:0]
	if len(content) < 4 {
		return nil
	}
	names, rest := content[1:len(content)-3], content[len(content)-3:]
	for name := range slices.Chunk(names, 2) {
		for _, channel := range check.channels {
			if channel.name == name[0] {
				check.scan = append(check.scan, channel)
			}
		}
	}
	first, last, before, after := rest[0], min(rest[1], 63), rest[2]>>4, rest[2]&15
	if !check.progressive {
		first, last, before, after = 0, 63, 0, 0 // The decoder does not look at them either.
	}
	if before == 0 {
		before = allBits // This is how a file says that the coefficients are new.
	}
	for _, channel := range check.scan {
		if channel.steps == nil {
			// The first scan of a channel has to find its table, and to bring the first coefficient.
			channel.steps = check.tables[channel.table]
			if channel.steps == nil || first != 0 {
				return damaged("a scan or a table is missing")
			}
		}
		for i := first; i <= last; i++ {
			if channel.missing[i] != before {
				return damaged("a scan is missing or comes twice")
			}
			channel.missing[i] = after
		}
	}
	if alone := check.alone(); alone != nil &&
		(1 < alone.across && alone.across < check.across || 1 < alone.down && alone.down < check.down) {
		// If a channel has two blocks where another one has four, the decoder can read too many.
		return unsupported("a scan of one channel with this subsampling")
	}
	return nil
}

// alone returns the channel of a scan that has only one of several.
func (check *scanCheck) alone() *jpegChannel {
	if len(check.scan) == 1 && len(check.channels) > 1 {
		return check.scan[0]
	}
	return nil
}

// restart is called at the marks after which the samples begin anew. In a scan of one channel they
// come after a certain number of its blocks. The decoder takes that number for units of the picture.
func (check *scanCheck) restart() error {
	if alone := check.alone(); alone != nil && alone.across*alone.down > 1 {
		return unsupported("restart marks in a scan of one channel")
	}
	return nil
}

func (check *scanCheck) end() error {
	for _, channel := range check.channels {
		if slices.Max(channel.missing) > 0 {
			return damaged("a scan is missing")
		}
		// The decoder uses the tables of a progressive file only at its end.
		if check.progressive && !bytes.Equal(channel.steps, check.tables[channel.table]) {
			return unsupported("a table that changes between scans")
		}
	}
	return nil
}
