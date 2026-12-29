package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"strings"
	"testing"
)

// forms are all ways to write a file.
var forms = map[string]form{
	"little-endian":     {order: binary.LittleEndian},
	"big-endian":        {order: binary.BigEndian},
	"little-endian Big": {order: binary.LittleEndian, isBig: true},
	"big-endian Big":    {order: binary.BigEndian, isBig: true},
}

func TestAllFormsOfAFileGiveTheSameSamples(t *testing.T) {
	for name, form := range forms {
		page := func(number uint16) sheet {
			page := grey(1, 0, 0)
			page.blocks = [][]byte{form.order.AppendUint16(form.order.AppendUint16(nil, number), number+1)}
			return page.with(map[uint16]any{tagBits: uint16(16)})
		}
		picture := only(t, form.file(page(0x0102), page(0x0304)))
		is(t, name+": the size", picture.Size, [5]int64{1, 1, 2, 2, 1})
		is(t, name+": what is read", all(t, picture, 0), []byte{2, 1, 3, 1, 4, 3, 5, 3})
	}
}

func TestAFileThatDoesNotBeginLikeATIFFIsDamaged(t *testing.T) {
	otherPlaces := string(forms["little-endian Big"].file(grey(1, 7)))
	otherPlaces = otherPlaces[:4] + "\x04" + otherPlaces[5:] // with places of 4 bytes
	for _, file := range []string{
		"", "II", "II\x2a\x00", "GIF89a, or so", "MM\x2a\x00\x00\x00\x00\x08",
		"II\x2b\x00\x08\x00\x00\x00\x10\x00\x00", otherPlaces,
	} {
		_, err := Open(context.Background(), strings.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrDamaged) {
			t.Errorf("%.20q: %v", file, err)
		}
	}
}

func TestAFileThatEndsWithinItsPagesIsDamaged(t *testing.T) {
	whole := plain.file(grey(1, 1), grey(1, 2))
	for end := range len(whole) {
		if _, err := Open(context.Background(), bytes.NewReader(whole[:end]), int64(end)); !errors.Is(err, ErrDamaged) {
			t.Fatalf("with %d of %d bytes: %v", end, len(whole), err)
		}
	}
}

// punctual is a reader that reports the end of the file together with its last bytes, as readers
// may do.
type punctual struct{ *bytes.Reader }

func (punctual punctual) ReadAt(buffer []byte, at int64) (int, error) {
	count, err := punctual.Reader.ReadAt(buffer, at)
	if at+int64(count) == punctual.Size() {
		err = io.EOF
	}
	return count, err
}

func TestTheEndOfTheFileIsNoErrorIfAllIsThere(t *testing.T) {
	file := plain.file(grey(1, 7))
	made, err := Open(context.Background(), punctual{bytes.NewReader(file)}, int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	is(t, "the sample", all(t, made.Pictures[0], 0), []byte{7})
}

func TestNothingIsReadAfterTheContextHasEnded(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	picture := only(t, plain.file(grey(1, 7)))
	cancel()
	if err := picture.Read(ctx, 0, [5]int64{}, picture.Size, make([]byte, 1), nil); !errors.Is(err, context.Canceled) {
		t.Errorf("Read: %v", err)
	}
	if _, err := Open(ctx, bytes.NewReader(plain.file(grey(1, 7))), 100); !errors.Is(err, context.Canceled) {
		t.Errorf("Open: %v", err)
	}
	if _, err := Image(ctx, bytes.NewReader(plain.file(grey(1, 7))), 100, 0); !errors.Is(err, context.Canceled) {
		t.Errorf("Image: %v", err)
	}
}

func TestAPictureCanBeReadAfterTheContextOfOpenHasEnded(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	file := plain.file(grey(1, 7))
	made, err := Open(ctx, bytes.NewReader(file), int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	is(t, "the sample", all(t, made.Pictures[0], 0), []byte{7})
}

func TestAPictureHasThePlanesOfItsSize(t *testing.T) {
	picture := only(t, plain.file(pixel(rgb, 1, 2, 3), pixel(rgb, 4, 5, 6)))
	for _, plane := range []struct {
		t, c, z int64
		want    bool
	}{
		{0, 0, 0, true}, {0, 2, 1, true},
		{1, 0, 0, false}, {0, 3, 0, false}, {0, 0, 2, false}, {-1, 0, 0, false}, {0, -1, 0, false}, {0, 0, -1, false},
	} {
		if picture.Has(plane.t, plane.c, plane.z) != plane.want {
			t.Errorf("the plane %v", plane)
		}
	}
}

func TestAHundredThousandPagesNeedLittleMemory(t *testing.T) {
	const count = 100_000
	pages := make([]sheet, count)
	for i := range pages {
		pages[i] = grey(1, byte(i), byte(i>>8), byte(i>>16))
	}
	file := plain.file(pages...)
	var picture *Picture
	if used := allocated(func() { picture = only(t, file) }); used > 100_000_000 {
		t.Errorf("opening allocated %d bytes", used)
	}
	is(t, "the size", picture.Size, [5]int64{1, 1, count, 3, 1})
	last, err := box(picture, 0, [5]int64{0, 0, count - 1, 0, 0}, [5]int64{1, 1, 1, 3, 1})
	if err != nil {
		t.Fatal(err)
	}
	is(t, "the last slice", last, []byte{0x9f, 0x86, 0x01})
}
