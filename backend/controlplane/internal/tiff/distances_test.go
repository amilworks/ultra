package tiff

import "testing"

// The resolution of a page is mostly about paper. Only a microscope sees more than 2540 dots in an inch.
func TestAFineResolutionIsADistance(t *testing.T) {
	const inch, centimetre = uint16(2), uint16(3)
	slide := func(x, y float64) *Spacing {
		return &Spacing{[3]float64{x, y, 0}, [3]string{"micrometer", "micrometer", ""}}
	}
	for name, test := range map[string]struct {
		x, y [2]uint32
		unit any
		want *Spacing
	}{
		"of a slide":                {[2]uint32{40000, 1}, [2]uint32{20000, 1}, centimetre, slide(0.25, 0.5)},
		"of a slide, for an inch":   {[2]uint32{101600, 1}, [2]uint32{101600, 1}, inch, slide(0.25, 0.25)},
		"of a slide seen from afar": {[2]uint32{1250, 1}, [2]uint32{1250, 1}, centimetre, slide(8, 8)},
		"of a screen":               {[2]uint32{72, 1}, [2]uint32{72, 1}, inch, nil},
		"of a printer":              {[2]uint32{2400, 1}, [2]uint32{2400, 1}, inch, nil},
		"of the finest printer":     {[2]uint32{1000, 1}, [2]uint32{1000, 1}, centimetre, nil},
		"of a printer along y":      {[2]uint32{40000, 1}, [2]uint32{118, 1}, centimetre, nil},
		"without a unit":            {[2]uint32{40000, 1}, [2]uint32{40000, 1}, uint16(1), nil},
		"without a word about it":   {[2]uint32{40000, 1}, [2]uint32{40000, 1}, nil, nil},
		"of nothing":                {[2]uint32{0, 1}, [2]uint32{0, 1}, centimetre, nil},
		"divided by nothing":        {[2]uint32{40000, 0}, [2]uint32{40000, 0}, centimetre, nil},
	} {
		tags := map[uint16]any{tagXResolution: test.x, tagYResolution: test.y, tagResolutionUnit: test.unit}
		for _, page := range []sheet{grey(1, 7), pixel(rgb, 1, 2, 3)} {
			picture := only(t, plain.file(page.with(tags)))
			is(t, name, picture.Spacing, test.want)
			is(t, name+": the notes", len(picture.Notes), 0)
		}
	}
	// Nothing else is wrong with a file whose resolution cannot be read.
	file := plain.file(grey(1, 7).with(map[uint16]any{
		tagXResolution: [2]uint32{40000, 1}, tagYResolution: [2]uint32{40000, 1}, tagResolutionUnit: centimetre,
	}))
	copy(entryOf(t, file, 0, tagYResolution)[8:], little.AppendUint32(nil, uint32(len(file))))
	picture := only(t, file)
	is(t, "that is not in the file", picture.Spacing, (*Spacing)(nil))
	is(t, "that is not in the file: the notes", picture.Notes, []string{"metadata:ignored"})
}

// Programs that make a picture smaller mostly leave its description and its tags as they were. Half a
// micrometre was the distance of a sample that is not there any more.
func TestTagsAreAsOldAsADescriptionThatIsWrong(t *testing.T) {
	half := &Spacing{[3]float64{0.5, 0.5, 0}, [3]string{"micrometer", "micrometer", ""}}
	image := func(size, distance string) string {
		return ome(size+` SizeT="1" SizeC="1" SizeZ="1" DimensionOrder="XYZCT" `+distance, `<TiffData/>`)
	}
	const small, large = `SizeX="2" SizeY="2"`, `SizeX="4" SizeY="4"`
	metadata, space := []string{"metadata:ignored"}, []string{"space:ignored"}
	for name, test := range map[string]struct {
		description string
		want        *Spacing
		notes       []string
	}{
		"none":                         {"a text of the user", half, nil},
		"OME":                          {image(small, ""), half, nil},
		"OME with another number type": {image(small, `Type="uint16"`), half, metadata},
		"OME for a larger page":        {image(large, `PhysicalSizeX="0.5" PhysicalSizeY="0.5"`), nil, metadata},
		"OME for a larger page, without distances": {image(large, ""), nil, metadata},
		"OME with a unit that nobody knows": {
			image(small, `PhysicalSizeX="7" PhysicalSizeXUnit="reference frame"`), nil, space,
		},
		"an array":                  {`{"shape": [2, 2]}`, half, nil},
		"an array of a larger page": {`{"shape": [4, 4]}`, nil, metadata},
	} {
		picture := only(t, plain.file(grey(2, 1, 2, 3, 4).described(test.description).with(map[uint16]any{
			tagXResolution: [2]uint32{20000, 1}, tagYResolution: [2]uint32{20000, 1}, tagResolutionUnit: uint16(3),
		})))
		is(t, name, picture.Spacing, test.want)
		is(t, name+": the notes", picture.Notes, test.notes)
	}
}

func TestAScannerOfAperioSaysTheDistanceInWords(t *testing.T) {
	const slide, facts = "Aperio Image Library v11.2.1\r\n46000x32914 [42673,5576 8x4] (256x256) JPEG/RGB Q=30", "|AppMag = 20"
	step := func(step float64) *Spacing {
		return &Spacing{[3]float64{step, step, 0}, [3]string{"micrometer", "micrometer", ""}}
	}
	page := flat(8, 4, 7)
	for text, want := range map[string]*Spacing{
		slide + facts + "|MPP = 0.4990|Left = 25.7": step(0.499),
		slide + facts + "|MPP = 0.4990":             step(0.499),
		slide + facts + "|MPP = 0,4990|Left = 25,7": step(0.499),
		slide + facts:               nil,
		slide:                       nil,
		slide + facts + "|MPP = ":   nil,
		slide + facts + "|MPP = -1": nil,
		// Some programs write the words so that others read the distance.
		"Aperio Image Library Fake\nABC " + facts + "|MPP = 0.4990|": step(0.499),
		"by somebody else|MPP = 0.4990|":                             nil,
	} {
		picture := only(t, plain.file(page.described(text)))
		is(t, text, picture.Spacing, want)
		is(t, text+": the notes", len(picture.Notes), 0)
	}
	// It goes before the resolution, which may be made up.
	screen := map[uint16]any{tagXResolution: [2]uint32{72, 1}, tagYResolution: [2]uint32{72, 1}, tagResolutionUnit: uint16(2)}
	page = page.with(screen).described(slide + facts + "|MPP = 0.4990|Left = 25.7")
	is(t, "with a resolution", only(t, plain.file(page)).Spacing, step(0.499))
}

func TestTheDistanceOfASlideIsNotThatOfASmallerPicture(t *testing.T) {
	const slide, facts = "Aperio Image Library v11.2.1\r\n46000x32914", "|AppMag = 20|MPP = 0.4990|Left = 25.7"
	overview := flat(4, 3, 7).described(slide + " -> 4x3 - " + facts)
	level := flat(4, 3, 7).described(slide + " [0,100 8x4] (256x256) -> 4x3 JPEG/RGB Q=30" + facts)
	label := flat(3, 3, 7).described("Aperio Image Library v11.2.1\r\nlabel 3x3" + facts)
	file := plain.file(flat(8, 4, 7).described(slide+" [0,100 8x4] (256x256) JPEG/RGB Q=30"+facts), overview, label)
	pictures := opened(t, file).Pictures
	is(t, "the number of pictures", len(pictures), 3)
	is(t, "of the slide", pictures[0].Spacing.Step[0], 0.499)
	is(t, "of its overview", pictures[1].Spacing, (*Spacing)(nil))
	is(t, "of its label", pictures[2].Spacing, (*Spacing)(nil))
	// Programs like tiffsplit make files of the pages.
	for name, page := range map[string]sheet{"of an overview alone": overview, "of a level alone": level} {
		picture := only(t, plain.file(page))
		is(t, name, picture.Spacing, (*Spacing)(nil))
		is(t, name+": the notes", len(picture.Notes), 0)
	}
	// Others make the slide smaller and keep what is said about it, in the tags too.
	halved := flat(4, 2, 7).described(slide + " [0,100 8x4] (256x256) JPEG/RGB Q=30" + facts).with(map[uint16]any{
		tagXResolution: [2]uint32{20000, 1}, tagYResolution: [2]uint32{20000, 1}, tagResolutionUnit: uint16(3),
	})
	picture := only(t, plain.file(halved))
	is(t, "of half a slide", picture.Spacing, (*Spacing)(nil))
	is(t, "of half a slide: the notes", picture.Notes, []string{"metadata:ignored"})
}
