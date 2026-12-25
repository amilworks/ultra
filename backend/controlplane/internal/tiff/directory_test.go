package tiff

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
)

func TestATagThatCannotBeReadIsNotTakenForAMissingOne(t *testing.T) {
	// Without these tags the samples would be single bits, whole numbers and not packed.
	page := grey(1, 0).with(map[uint16]any{
		tagSamples: uint16(3), tagCompression: uint16(uncompressed),
		tagBits: []uint16{32, 32, 32}, tagFormat: []uint16{3, 3, 3},
	})
	page.blocks = [][]byte{make([]byte, 12)}
	for _, tag := range []uint16{tagBits, tagFormat, tagCompression} {
		for name, change := range map[string]func(entry []byte){
			"of the kind 0":              func(entry []byte) { little.PutUint16(entry[2:], 0) },
			"of the kind 14":             func(entry []byte) { little.PutUint16(entry[2:], 14) },
			"of the kind 19":             func(entry []byte) { little.PutUint16(entry[2:], uint16(len(kindBytes))) },
			"of the kind 65535":          func(entry []byte) { little.PutUint16(entry[2:], 1<<16-1) },
			"without values":             func(entry []byte) { little.PutUint32(entry[4:], 0) },
			"with more than fit":         func(entry []byte) { little.PutUint32(entry[4:], 1<<20) },
			"with values behind the end": func(entry []byte) { little.PutUint32(entry[4:], 3); little.PutUint32(entry[8:], 1<<20) },
		} {
			file := plain.file(page)
			change(entryOf(t, file, 0, tag))
			_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
			if !errors.Is(err, ErrDamaged) {
				t.Errorf("the tag %d %s: %v", tag, name, err)
			}
		}
	}
}

func TestABrokenTagThatNobodyNeedsDoesNoHarm(t *testing.T) {
	const date = 306
	file := plain.file(grey(1, 7).with(map[uint16]any{date: "2026:12:22 10:00:00"}))
	for _, kind := range []uint16{0, 14, 99} {
		little.PutUint16(entryOf(t, file, 0, date)[2:], kind)
		is(t, "the sample", all(t, only(t, file), 0), []byte{7})
	}
}

func TestAFewValuesStandInTheTagItself(t *testing.T) {
	for name, form := range forms {
		for _, count := range []int{1, 4, 5, 8, 9} {
			stored := []byte{1, 2, 3, 4, 5, 6, 7, 8, 9}[:count]
			page := pixel(blackIsZero, stored...).with(map[uint16]any{tagBits: bytes.Repeat([]byte{8}, count)})
			is(t, name+": the samples", all(t, only(t, form.file(page)), 0), stored)
		}
	}
}

func TestAPageWithFarTooManyTagsIsDamaged(t *testing.T) {
	file := append(plain.file(grey(1, 7)), make([]byte, 12*maxEntries)...)
	little.PutUint16(directoryOf(file, 0), maxEntries+1)
	_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if !errors.Is(err, ErrDamaged) || !strings.Contains(err.Error(), "tags") {
		t.Error(err)
	}
}

func TestALaterPageWithABrokenNumberIsDamaged(t *testing.T) {
	file := plain.file(grey(1, 7), grey(1, 7).with(map[uint16]any{tagWidth: [2]uint32{1, 1}}))
	if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrDamaged) {
		t.Error(err)
	}
}

func TestAFileWithoutPagesIsDamaged(t *testing.T) {
	file := plain.file()
	_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if !errors.Is(err, ErrDamaged) || !strings.Contains(err.Error(), "no page") {
		t.Error(err)
	}
}

// nextOf returns where a plain file says which page comes after one of its pages.
func nextOf(file []byte, page int) []byte {
	directory := directoryOf(file, page)
	return directory[len(directory)-4:]
}

func TestPagesThatRunInACircleAreDamaged(t *testing.T) {
	for _, circle := range [][2]int{{0, 0}, {1, 0}, {4, 0}, {4, 2}, {4, 4}} { // from the page, to the page
		file := plain.file(grey(1, 1), grey(1, 2), grey(1, 3), grey(1, 4), grey(1, 5))
		target := little.Uint32(file[4:])
		if circle[1] > 0 {
			target = little.Uint32(nextOf(file, circle[1]-1))
		}
		little.PutUint32(nextOf(file, circle[0]), target)
		// Behind the file there are bytes enough for a million pages.
		file = append(file, make([]byte, 100_000)...)
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrDamaged) || !strings.Contains(err.Error(), "circle") {
			t.Errorf("from page %d to page %d: %v", circle[0], circle[1], err)
		}
	}
}

func TestPagesThatOverlapAreDamaged(t *testing.T) {
	file := plain.file(grey(1, 7))
	little.PutUint32(nextOf(file, 0), uint32(len(file)))
	// A page without tags has two bytes that say so, and four with the place of the next page. The
	// upper two of these are 0 and serve as the first two of the next page.
	for range 1000 {
		file = little.AppendUint16(append(file, 0, 0), uint16(len(file)+4))
	}
	file = append(file, make([]byte, 6)...)
	_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if !errors.Is(err, ErrDamaged) || !strings.Contains(err.Error(), "overlap") {
		t.Error(err)
	}
}
