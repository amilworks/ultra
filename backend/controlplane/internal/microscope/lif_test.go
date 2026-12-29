package microscope

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// counted returns the bytes 0, 1, 2 and so on.
func counted(count int) []byte {
	made := make([]byte, count)
	for i := range made {
		made[i] = byte(i)
	}
	return made
}

func TestAxesOfALIFPictureLieAsItsStepsSay(t *testing.T) {
	grey := lifChannelAt(0, 8, "Gray")
	x := lifAxisOf(1, 2, 1)
	for name, test := range map[string]struct {
		channels, axes string
		size           [5]int64
		first          []byte // sample of each plane
	}{
		"a plane":                     {grey, x + lifAxisOf(2, 3, 2), [5]int64{1, 1, 1, 3, 2}, []byte{0}},
		"channels behind each other":  {grey + lifChannelAt(6, 8, ""), x + lifAxisOf(2, 3, 2), [5]int64{1, 2, 1, 3, 2}, []byte{0, 6}},
		"channels side by side":       {grey + lifChannelAt(1, 8, ""), lifAxisOf(1, 2, 2) + lifAxisOf(2, 3, 4), [5]int64{1, 2, 1, 3, 2}, []byte{0, 1}},
		"slices inside of time":       {grey, x + lifAxisOf(2, 1, 2) + lifAxisOf(3, 3, 2) + lifAxisOf(4, 2, 6), [5]int64{2, 1, 3, 1, 2}, []byte{0, 2, 4, 6, 8, 10}},
		"time inside of slices":       {grey, x + lifAxisOf(2, 1, 2) + lifAxisOf(3, 3, 4) + lifAxisOf(4, 2, 2), [5]int64{2, 1, 3, 1, 2}, []byte{0, 4, 8, 2, 6, 10}},
		"in another order":            {grey, lifAxisOf(4, 2, 6) + lifAxisOf(3, 3, 2) + lifAxisOf(2, 1, 2) + x, [5]int64{2, 1, 3, 1, 2}, []byte{0, 2, 4, 6, 8, 10}},
		"wavelengths of two channels": {grey + lifChannelAt(2, 8, ""), x + lifAxisOf(2, 1, 2) + lifAxisOf(5, 3, 4), [5]int64{1, 6, 1, 1, 2}, []byte{0, 2, 4, 6, 8, 10}},
		"rows below each other":       {grey, x + lifAxisOf(3, 3, 2) + lifAxisOf(2, 2, 6), [5]int64{1, 1, 2, 3, 2}, []byte{0, 6}},
		"rows after each other":       {grey, x + lifAxisOf(4, 3, 2) + lifAxisOf(3, 2, 6), [5]int64{1, 1, 2, 3, 2}, []byte{0, 6}},
		"a single row":                {grey, x + lifAxisOf(2, 1, 0) + lifAxisOf(3, 1, 0), [5]int64{1, 1, 1, 1, 2}, []byte{0}},
		"axes with a single place":    {grey, x + lifAxisOf(3, 1, 0) + lifAxisOf(2, 3, 2) + lifAxisOf(10, 1, 0) + lifAxisOf(77, 1, 0), [5]int64{1, 1, 1, 3, 2}, []byte{0}},
	} {
		picture := only(t, lifOf("2", lifImage("one", 0, test.channels, test.axes), counted(12)))
		is(t, name+": the size", picture.Size, test.size)
		is(t, name+": the planes", firsts(t, picture), test.first)
		is(t, name+": the name", picture.Name, "")
	}
	side := only(t, lifOf("2", lifImage("one", 0, grey+lifChannelAt(1, 8, ""), lifAxisOf(1, 2, 2)+lifAxisOf(2, 3, 4)), counted(12)))
	is(t, "the samples of channels side by side", all(t, side, 0), []byte{0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11})
}

func TestSamplesOfALIFFile(t *testing.T) {
	for bits, want := range map[int]samples.Number{1: samples.Uint8, 8: samples.Uint8, 12: samples.Uint16, 16: samples.Uint16, 32: samples.Uint32} {
		bytes := int(want.Bytes())
		picture := only(t, lifOf("2", lifImage("one", 0, lifChannelAt(0, bits, ""), lifAxisOf(1, 2, bytes)+lifAxisOf(2, 1, 2*bytes)), counted(2*bytes)))
		is(t, "the kind of samples", picture.Number, want)
		is(t, "the samples", all(t, picture, 0), counted(2*bytes))
	}
	float := strings.Replace(lifChannelAt(0, 32, ""), `DataType="0"`, `DataType="1"`, 1)
	picture := only(t, lifOf("2", lifImage("one", 0, float, lifAxisOf(1, 1, 4)+lifAxisOf(2, 1, 4)), add(nil, float32(0.5))))
	is(t, "the kind of floating point numbers", picture.Number, samples.Float32)
}

func TestPicturesOfALIFFileAreCalledAfterTheirFolders(t *testing.T) {
	channel, axes := lifChannelAt(0, 8, ""), lifAxisOf(1, 1, 1)+lifAxisOf(2, 1, 1)
	folder := func(name, inside string) string {
		return `<Element Name="` + name + `"><Children>` + inside + `</Children></Element>`
	}
	elements := lifImage("one", 2, channel, axes) + folder("plate", lifImage("two", 1, channel, axes)+folder("A &amp; B", lifImage("three", 0, channel, axes)))
	for _, version := range []string{"1", "2"} { // whose blocks begin in another way
		pictures := opened(t, lifOf(version, elements, []byte{3}, []byte{2}, []byte{1}))
		var names []string
		var first []byte
		for _, picture := range pictures {
			names, first = append(names, picture.Name), append(first, firsts(t, picture)...)
		}
		is(t, "the names", names, []string{"one", "plate/two", "plate/A & B/three"})
		is(t, "the samples", first, []byte{1, 2, 3})
	}
	inside := strings.Replace(lifImage("one", 0, channel, axes), "<Children/>", "<Children>"+lifImage("more", 1, channel, axes)+"</Children>", 1)
	pictures := opened(t, lifOf("2", inside, []byte{1}, []byte{2}))
	is(t, "the names", [2]string{pictures[0].Name, pictures[1].Name}, [2]string{"one", "one/more"})
}

func TestTilesOfALIFFileArePictures(t *testing.T) {
	file := lifOf("2", lifImage("scan", 0, lifChannelAt(0, 8, ""), lifAxisOf(1, 2, 1)+lifAxisOf(2, 2, 2)+lifAxisOf(10, 3, 4)), counted(12))
	var names []string
	for i, picture := range opened(t, file) {
		names = append(names, picture.Name)
		is(t, "the samples", all(t, picture, 0), counted(12)[4*i:4*i+4])
	}
	is(t, "the names", names, []string{"scan, tile 1", "scan, tile 2", "scan, tile 3"})
}

func TestWhatALIFFileSaysAboutItsPicture(t *testing.T) {
	axis := func(kind, count, step int, origin, length string) string {
		return strings.NewReplacer(`Origin="0"`, `Origin="`+origin+`"`, `Length="`, `Length="`+length+`" Old="`).Replace(lifAxisOf(kind, count, step))
	}
	axes := axis(1, 5, 1, "1e-3", "2e-06") + axis(2, 3, 5, "0", "-1e-06")
	channels := lifChannelAt(0, 8, "Green") + lifChannelAt(15, 8, "Fire")
	picture := only(t, lifOf("2", lifImage("one", 0, channels, axes+axis(3, 2, 30, "0", "3e-06")+axis(4, 2, 60, "0", "2.5")), counted(120)))
	is(t, "the distances", *picture.Spacing, tiff.Spacing{
		Step: [3]float64{0.5, 0.5, 3}, Unit: [3]string{"micrometer", "micrometer", "micrometer"},
	})
	is(t, "the interval", *picture.Interval, tiff.Interval{Step: 2.5, Unit: "second"})
	is(t, "the channels", picture.Channels, []tiff.Channel{{Color: "#00ff00"}, {}})

	picture = only(t, lifOf("2", lifImage("one", 0, lifChannelAt(0, 8, "Red"), axes+axis(5, 3, 15, "5.35e-07", "4e-08")), counted(45)))
	is(t, "the wavelengths", picture.Channels, []tiff.Channel{
		{Name: "535 nm", Color: "#ff0000"}, {Name: "555 nm", Color: "#ff0000"}, {Name: "575 nm", Color: "#ff0000"},
	})
	picture = only(t, lifOf("2", lifImage("one", 0, lifChannelAt(0, 8, ""), axis(1, 5, 1, "0", "2e-06")+axis(4, 3, 5, "0", "6")), counted(15)))
	is(t, "the distance of rows in time", picture.Spacing.Step, [3]float64{0.5, 0, 0})
	is(t, "the interval of rows in time", picture.Interval, (*tiff.Interval)(nil))

	colors := ""
	for place := range 3 {
		colors += strings.Replace(lifChannelAt(place, 8, ""), `ChannelTag="0"`, `ChannelTag="`+string(rune('1'+place))+`"`, 1)
	}
	picture = only(t, lifOf("2", lifImage("one", 0, colors, lifAxisOf(1, 2, 3)+lifAxisOf(2, 2, 6)), counted(12)))
	is(t, "whether a camera's picture has colours", picture.IsColor, true)
	is(t, "the colours", all(t, picture, 0), []byte{0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11})
}

func TestAPictureThatCannotBeReadIsLeftOutOfALIFFile(t *testing.T) {
	grey := lifChannelAt(0, 8, "")
	small, large := lifAxisOf(1, 1, 1)+lifAxisOf(2, 1, 1), lifAxisOf(1, 2, 1)+lifAxisOf(2, 2, 2)
	unknown := large + lifAxisOf(6, 2, 4)
	pictures := opened(t, lifOf("2", lifImage("broken", 7, grey, small)+lifImage("whole", 0, grey, large), counted(4)))
	is(t, "the number of pictures", len(pictures), 1)
	is(t, "the notes", pictures[0].Notes, []string{"pages:ignored"})
	if err := refusal(lifOf("2", lifImage("whole", 0, grey, large)+lifImage("larger", 1, grey, unknown), counted(4), counted(8))); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("without its largest picture the file is opened with %v", err)
	}
}

func TestLIFFilesThatAreNotRead(t *testing.T) {
	grey, plane := lifChannelAt(0, 8, ""), lifAxisOf(1, 2, 1)+lifAxisOf(2, 2, 2)
	of := func(channels, axes string) []byte { return lifOf("2", lifImage("one", 0, channels, axes), counted(4)) }
	whole := of(grey, plane)
	for name, test := range map[string]struct {
		file []byte
		want error
	}{
		"without pictures":            {lifOf("2", ""), ErrUnsupported},
		"without a row":               {of(grey, lifAxisOf(2, 2, 1)+lifAxisOf(1, 2, 2)), ErrUnsupported},
		"with two axes for depth":     {of(grey, plane+lifAxisOf(3, 1, 4)+lifAxisOf(3, 2, 4)+lifAxisOf(3, 2, 8)), ErrUnsupported},
		"with samples of 64 bits":     {of(lifChannelAt(0, 64, ""), plane), ErrNumbers},
		"with two kinds of samples":   {of(grey+lifChannelAt(4, 16, ""), plane), ErrNumbers},
		"without channels":            {of("", plane), ErrDamaged},
		"with a channel nowhere":      {of(lifChannelAt(-1, 8, ""), plane), ErrDamaged},
		"with fewer samples":          {of(grey, plane+lifAxisOf(3, 2, 4)), ErrDamaged},
		"with rows inside of others":  {of(grey, lifAxisOf(1, 3, 1)+lifAxisOf(2, 2, 1)), ErrDamaged},
		"with samples on top of each": {of(lifChannelAt(0, 16, ""), plane), ErrDamaged},
		"with an axis of no length":   {of(grey, lifAxisOf(1, 0, 1)+lifAxisOf(2, 2, 2)), ErrDamaged},
		"with planes without an end":  {of(grey, plane+lifAxisOf(3, 1<<40, 0)), ErrUnsupported},
		"that is no text":             {bytes.Replace(whole, twoBytes("<Children>"), twoBytes("< Children"), 1), ErrDamaged},
		"that ends in its text":       {whole[:200], ErrDamaged},
		"that ends in its samples":    {whole[:len(whole)-1], ErrDamaged},
	} {
		if err := refusal(test.file); !errors.Is(err, test.want) {
			t.Errorf("%s: the error is %v, not %v", name, err, test.want)
		}
	}
}
