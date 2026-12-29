package tiff

import (
	"strings"
	"testing"
)

func TestATextOfAnotherKindIsNoDescription(t *testing.T) {
	inOME := ome(twoByTwo, `<TiffData/>`)
	for _, text := range []string{
		"a text of the user", "", "<", "{}", `{"a": 1}`, `[4, 1, 1]`, `the "shape" of a cell`,
		"see " + inOME, strings.ReplaceAll(inOME, "OME", "SVG"), "<html><Image></body>",
		"ImageJ\nimages=4\nchannels=4\n", "written by ImageJ=1.53t\nimages=4\nchannels=4\n",
	} {
		picture := only(t, counted(4, text))
		if picture.Size != [5]int64{1, 1, 4, 1, 1} || len(picture.Notes) > 0 {
			t.Errorf("%.40q: the size is %v and the notes are %v", text, picture.Size, picture.Notes)
		}
	}
}

func TestADescriptionThatIsNotInTheFileIsIgnored(t *testing.T) {
	for name, change := range map[string]func(entry []byte){
		"behind the end": func(entry []byte) { little.PutUint32(entry[8:], 1<<20) },
		"across the end": func(entry []byte) { little.PutUint32(entry[4:], 300) },
		"without a kind": func(entry []byte) { little.PutUint16(entry[2:], 0) },
	} {
		file := counted(2, "ImageJ=1.53t\nimages=2\nchannels=2\n")
		change(entryOf(t, file, 0, tagDescription))
		picture := only(t, file)
		is(t, name+": the size", picture.Size, [5]int64{1, 1, 2, 1, 1})
		is(t, name+": the notes", picture.Notes, []string{"metadata:ignored"})
	}
}
