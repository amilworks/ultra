package tiff

import (
	"bytes"
	"context"
	"errors"
	"testing"
)

func described(t testing.TB, file []byte) *Picture {
	t.Helper()
	made, err := Describe(context.Background(), bytes.NewReader(file), int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	return made.Pictures[0]
}

// facts returns what a picture says about itself, without what it takes to read it.
func facts(picture *Picture) Picture {
	facts := *picture
	facts.Levels, facts.file, facts.source, facts.planes, facts.levels = nil, nil, nil, planes{}, nil
	return facts
}

func TestAFileSaysWhatItIsHoweverItIsPacked(t *testing.T) {
	const lerc, jpeg2000 = uint16(34887), uint16(33003) // Nothing here unpacks them.
	screen := map[uint16]any{tagXResolution: [2]uint32{72, 1}, tagYResolution: [2]uint32{72, 1}, tagResolutionUnit: uint16(2)}
	zero := 0.0
	for name, test := range map[string]struct {
		page sheet
		want Picture
	}{
		"a slide": {
			flat(8, 4, 7).with(screen).described("Aperio Image Library v11.2.1\r\n8x4 (256x256) J2K/KDU Q=70|MPP = 0.4990|"),
			Picture{Spacing: &Spacing{[3]float64{0.499, 0.499, 0}, [3]string{"micrometer", "micrometer", ""}}},
		},
		"a map": {
			flat(8, 4, 7).with(screen).with(map[uint16]any{
				tagMapScale: []uint32{30, 30, 0}, tagNoData: "0", tagGDAL: `<GDALMetadata><Item role="scale" ` +
					`sample="0">0.01</Item><Item role="unittype" sample="0">K</Item></GDALMetadata>`,
			}),
			Picture{Scale: &Scale{Slope: 0.01, Unit: "K"}, NoData: &zero, Notes: []string{"space:ignored"}},
		},
		"half of a picture": {
			flat(8, 4, 7).with(screen).described(ome(`SizeX="16" SizeY="8" SizeZ="1" SizeC="1" SizeT="1" `+
				`DimensionOrder="XYZCT" PhysicalSizeX="0.5" PhysicalSizeY="0.5"`, `<TiffData/>`)),
			Picture{Notes: []string{"metadata:ignored"}},
		},
		"a scan": {
			flat(8, 4, 7).with(screen).with(map[uint16]any{tagPhotometric: uint16(whiteIsZero)}),
			Picture{IsNegative: true},
		},
	} {
		file := plain.file(test.page.with(map[uint16]any{tagCompression: lerc}))
		if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("%s: opened with %v", name, err)
		}
		picture := described(t, file)
		is(t, name, facts(picture), facts(only(t, plain.file(test.page))))
		is(t, name+": the distances", picture.Spacing, test.want.Spacing)
		is(t, name+": the scale", picture.Scale, test.want.Scale)
		is(t, name+": the sample for none", picture.NoData, test.want.NoData)
		is(t, name+": the colour of 0", picture.IsNegative, test.want.IsNegative)
		is(t, name+": the notes", picture.Notes, test.want.Notes)
		if _, err := box(picture, 0, [5]int64{}, picture.Size); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: read with %v", name, err)
		}
	}
	// The scanners of Aperio let four pixels share a colour.
	colours := pixel(yCbCr, 1, 2, 3).with(map[uint16]any{tagCompression: jpeg2000})
	is(t, "whether a slide has colours", described(t, plain.file(colours)).IsColor, true)
	older := packed(3, 2, lzwCompressed, []byte{0, 15, 2, 3}, nil)
	is(t, "the size in LZW of before 1992", described(t, plain.file(older)).Size, [5]int64{1, 1, 1, 2, 3})
	for name := range written {
		file := testFile(t, name)
		is(t, name, facts(described(t, file)), facts(opened(t, file).Pictures[0]))
	}
}

func TestAFileIsOnlyDescribedIfItsSamplesAreKnown(t *testing.T) {
	for name, tags := range map[string]map[uint16]any{
		"12 bits":           {tagBits: uint16(12)},
		"colours for paper": {tagPhotometric: uint16(5)},
		"LSM":               {tagLSM: make([]byte, 500)},
	} {
		file := plain.file(flat(4, 4, 1).with(tags))
		if _, err := Describe(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
