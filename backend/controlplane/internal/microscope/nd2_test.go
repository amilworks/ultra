package microscope

import (
	"bytes"
	"errors"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// firsts returns the first sample of every plane, in the order t c z.
func firsts(t testing.TB, picture *Picture) []byte {
	t.Helper()
	size := picture.Size
	size[3], size[4] = 1, 1
	samples, err := box(picture, 0, [5]int64{}, size)
	if err != nil && !errors.Is(err, ErrAbsent) {
		t.Fatal(err)
	}
	return samples
}

func TestFramesOfAnND2FileAreCountedThroughItsLoops(t *testing.T) {
	time := func(length int, inside ...[]item) []item { return loop(1, []item{count(length)}, inside...) }
	depth := func(length int, inside ...[]item) []item { return loop(4, []item{count(length)}, inside...) }
	places := func(names ...string) []item { return loop(2, positions(names...)) }
	for name, test := range map[string]struct {
		experiment []item
		frames     int
		size       [3]int64 // t c z
		planes     [][]byte // of each picture
	}{
		"a single frame":      {nil, 1, [3]int64{1, 1, 1}, [][]byte{{0}}},
		"slices":              {depth(3), 3, [3]int64{1, 1, 3}, [][]byte{{0, 10, 20}}},
		"time points":         {time(3), 3, [3]int64{3, 1, 1}, [][]byte{{0, 10, 20}}},
		"slices inside":       {time(2, depth(3)), 6, [3]int64{2, 1, 3}, [][]byte{{0, 10, 20, 30, 40, 50}}},
		"time points inside":  {depth(3, time(2)), 6, [3]int64{2, 1, 3}, [][]byte{{0, 20, 40, 10, 30, 50}}},
		"positions":           {places("a", "b"), 2, [3]int64{1, 1, 1}, [][]byte{{0}, {10}}},
		"positions in time":   {time(2, places("a", "b")), 4, [3]int64{2, 1, 1}, [][]byte{{0, 20}, {10, 30}}},
		"channels":            {time(2, loop(6, []item{count(4)}, depth(2))), 4, [3]int64{2, 1, 2}, [][]byte{{0, 10, 20, 30}}},
		"a loop without runs": {time(0, depth(3)), 1, [3]int64{1, 1, 1}, [][]byte{{0}}},
		"ended in the second": {time(9, depth(3)), 5, [3]int64{2, 1, 3}, [][]byte{{0, 10, 20, 30, 40, 0}}},
		"loops of their own":  {time(2, depth(2), depth(3), depth(1)), 6, [3]int64{2, 1, 3}, [][]byte{{0, 10, 20, 30, 40, 50}}},
	} {
		var planes [][]byte
		for _, picture := range opened(t, recording{experiment: test.experiment, frames: frames(test.frames, 2)}.file()) {
			is(t, name+": the size", [3]int64(picture.Size[:3]), test.size)
			planes = append(planes, firsts(t, picture))
		}
		is(t, name+": the planes", planes, test.planes)
	}
}

func TestPositionsOfTheStageArePictures(t *testing.T) {
	names := func(experiment []item, count int) []string {
		var names []string
		for _, picture := range opened(t, recording{experiment: experiment, frames: frames(count, 2)}.file()) {
			names = append(names, picture.Name)
		}
		return names
	}
	is(t, "the names", names(loop(2, positions("A1", "", "B7")), 3), []string{"A1", "Position 2", "B7"})
	is(t, "the name of a single one", names(loop(2, positions("A1")), 1), []string{""})
	is(t, "the names of those before the end", names(loop(2, positions("A1", "A2", "A3")), 2), []string{"A1", "A2"})
	some := loop(2, positions("A1", "A2", "A3"))
	is(t, "the names of those that were chosen", names(append(some, item{"pItemValid", []byte{1, 0, 1}}), 2), []string{"A1", "A3"})
	some = append(some[:len(some):len(some)], item{"pItemValid", []item{{"", false}, {"", true}, {"", true}}})
	is(t, "the names of others", names(some, 2), []string{"A2", "A3"})
}

func TestAFrameThatIsMissingIsNoted(t *testing.T) {
	some := frames(6, 2)
	delete(some, 2)
	picture := only(t, recording{experiment: loop(1, []item{count(6)}), frames: some}.file())
	is(t, "whether there is a frame", [2]bool{picture.Has(1, 0, 0), picture.Has(2, 0, 0)}, [2]bool{true, false})
	samples, err := box(picture, 0, [5]int64{}, picture.Size)
	is(t, "the error", err, ErrAbsent)
	is(t, "the samples", samples, []byte{0, 1, 10, 11, 0, 0, 30, 31, 40, 41, 50, 51})
}

func TestChannelsOfAnND2FileLieSideBySide(t *testing.T) {
	// Two rows of three pixels with two channels. Behind each row are bytes that belong to nothing.
	rows := []uint16{1, 101, 2, 102, 3, 103, 0xffff, 4, 104, 5, 105, 6, 106, 0xffff}
	want := []uint16{1, 2, 3, 4, 5, 6, 101, 102, 103, 104, 105, 106}
	attributes := map[string]any{
		"uiWidth": uint32(3), "uiHeight": uint32(2), "uiWidthBytes": uint32(14), "uiComp": uint32(2), "uiBpcInMemory": uint32(16),
	}
	for name, frame := range map[string][]byte{
		"as they are": add(nil, rows), "without a word about it": add(nil, rows), "packed": deflate(add(nil, rows)),
	} {
		attributes["eCompression"] = map[string]any{"as they are": int32(2), "packed": int32(0)}[name]
		picture := only(t, recording{attributes: attributes, frames: map[int][]byte{0: frame}}.file())
		is(t, name+": the size", picture.Size, [5]int64{1, 2, 1, 2, 3})
		is(t, name+": the kind of samples", picture.Number, samples.Uint16)
		is(t, name+": the samples", all(t, picture, 0), add(nil, want))
		corner, err := box(picture, 0, [5]int64{0, 1, 0, 1, 1}, [5]int64{1, 1, 1, 1, 2})
		is(t, name+": a corner", []any{corner, err}, []any{add(nil, want[10:]), error(nil)})
	}
	attributes["eCompression"] = int32(2)
	for missing, want := range map[int]error{2: nil, 3: ErrDamaged} { // Nothing has to follow the last sample.
		raw := add(nil, rows)
		err := refusal(recording{attributes: attributes, frames: map[int][]byte{0: raw[:len(raw)-missing]}}.file())
		if !errors.Is(err, want) {
			t.Errorf("if %d bytes are missing at the end, the error is %v", missing, err)
		}
	}
	floats := recording{frames: map[int][]byte{0: add(nil, float32(0.5), float32(-7))}, attributes: map[string]any{
		"uiWidthBytes": uint32(0), "uiBpcInMemory": uint32(32),
	}, gap: 1}
	picture := only(t, floats.file())
	is(t, "the kind of floating point numbers", picture.Number, samples.Float32)
	is(t, "the floating point numbers", all(t, picture, 0), add(nil, float32(0.5), float32(-7)))
}

func TestWhatAnND2FileSaysAboutItsPicture(t *testing.T) {
	planes := func(name string) item {
		return item{"sPicturePlanes", []item{{"uiCount", uint32(2)}, {name, []item{
			{"a0", []item{{"uiCompCount", uint32(1)}, {"uiColor", uint32(0x0000ff)}, {"sDescription", "TRITC "}}},
			{"a1", []item{{"uiCompCount", uint32(1)}, {"uiColor", uint32(0xff8000)}, {"sDescription", "DAPI"}}},
		}}}}
	}
	calibrated := []item{{"bCalibrated", true}, {"dCalibration", 0.65}}
	depth := func(more ...item) []item { return loop(4, append([]item{count(3)}, more...)) }
	two := map[string]any{"uiComp": uint32(2), "uiWidthBytes": uint32(4)}
	for name, test := range map[string]struct {
		picture    []item
		experiment []item
		step       [3]float64
		interval   float64
	}{
		"in all directions":                    {calibrated, loop(1, []item{count(1), {"dPeriod", 500.0}}, depth(item{"dZStep", 1.5})), [3]float64{0.65, 0.65, 1.5}, 0.5},
		"measured in time":                     {calibrated, loop(1, []item{count(1), {"dPeriod", 500.0}, {"dAvgPeriodDiff", 750.0}}, depth()), [3]float64{0.65, 0.65, 0}, 0.75},
		"from the top to the bottom":           {nil, depth(item{"dZStep", 0.0}, item{"dZLow", 9.0}, item{"dZHigh", 5.0}), [3]float64{0, 0, 2}, 0},
		"without a measure":                    {[]item{{"bCalibrated", false}, {"dCalibration", 1.0}}, depth(item{"dZStep", -3.0}), [3]float64{0, 0, 3}, 0},
		"where rows follow each other in time": {append(calibrated[:2:2], item{"ePictureYAxis", uint32(2)}), depth(), [3]float64{0.65, 0, 0}, 0},
	} {
		for _, list := range []string{"sPlaneNew", "sPlane"} {
			made := recording{attributes: two, picture: append(test.picture[:len(test.picture):len(test.picture)], planes(list)), experiment: test.experiment, frames: frames(3, 4)}
			picture := only(t, made.file())
			is(t, name+": the channels", picture.Channels, []tiff.Channel{{Name: "TRITC", Color: "#ff0000"}, {Name: "DAPI", Color: "#0080ff"}})
			is(t, name+": the distances", picture.Spacing.Step, test.step)
			if test.interval == 0 {
				is(t, name+": the interval", picture.Interval, (*tiff.Interval)(nil))
			} else {
				is(t, name+": the interval", *picture.Interval, tiff.Interval{Step: test.interval, Unit: "second"})
			}
		}
	}
	picture := only(t, recording{picture: []item{planes("sPlaneNew")}, frames: frames(1, 2)}.file())
	is(t, "channels that a frame does not have", len(picture.Channels), 0)
}

func TestLoopsOverTimeThatFollowEachOther(t *testing.T) {
	phases := func(isValid any, periods ...float64) []item {
		var list []item
		for _, period := range periods {
			list = append(list, item{"", []item{count(2), {"dPeriod", period}}})
		}
		return loop(8, []item{count(99), {"pPeriod", list}, {"pPeriodValid", isValid}})
	}
	for name, test := range map[string]struct {
		experiment []item
		times      int64
		interval   *tiff.Interval
	}{
		"as fast as each other":  {phases([]byte{1, 1}, 1000, 1000), 4, &tiff.Interval{Step: 1, Unit: "second"}},
		"at different speeds":    {phases([]byte{1, 1, 1}, 1000, 5000, 1000), 6, nil},
		"some of them left out":  {phases([]byte{0, 1, 0}, 1000, 5000, 1000), 2, &tiff.Interval{Step: 5, Unit: "second"}},
		"as others write a list": {phases([]item{{"", true}, {"", false}}, 1000, 5000), 2, &tiff.Interval{Step: 1, Unit: "second"}},
	} {
		picture := only(t, recording{experiment: test.experiment, frames: frames(int(test.times), 2)}.file())
		is(t, name+": the time points", picture.Size[0], test.times)
		is(t, name+": the interval", picture.Interval, test.interval)
	}
}

func TestMetadataOfAnND2FileCanBePacked(t *testing.T) {
	packed := deflate(encoded(item{"group", []item{{"number", int64(-3)}, {"text", "caf\u00e9 \U0001f52c"}, {"list", []item{{"", 1.5}, {"", 2.5}}}}}))
	decoder := nd2Decoder{count: new(int64)}
	values, err := decoder.values(append([]byte{nd2Compressed, 0, 0, 0, 0, 0, 0, 0, 0, 0}, packed...), 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	group := values.get("group").group
	is(t, "the number", group.get("number").number, -3.0)
	is(t, "the text", group.text("text"), "caf\u00e9 \U0001f52c")
	is(t, "the second in the list", group.get("list").group[1].number, 2.5)
}

func TestND2FilesThatAreNotRead(t *testing.T) {
	with := func(name string, value any) []byte {
		return recording{attributes: map[string]any{name: value}, frames: frames(1, 2)}.file()
	}
	usual := recording{frames: frames(1, 2)}.file()
	color := []item{{"sPicturePlanes", []item{{"sPlane", []item{{"a0", []item{{"uiCompCount", uint32(3)}}}}}}}}
	three := frames(3, 2)
	for name, test := range map[string]struct {
		file []byte
		want error
	}{
		"of before version 3":         {bytes.Replace(usual, []byte("Ver3.0"), []byte("Ver2.1"), 1), ErrUnsupported},
		"of no version":               {bytes.Replace(usual, []byte("Ver3.0"), []byte("Version"), 1), ErrUnsupported},
		"with lossy frames":           {with("eCompression", int32(1)), ErrUnsupported},
		"with samples of 12 bits":     {with("uiBpcInMemory", uint32(12)), ErrNumbers},
		"of a camera for colours":     {recording{picture: color, frames: frames(1, 2)}.file(), ErrUnsupported},
		"with a loop of another kind": {recording{experiment: loop(7, []item{count(3)}), frames: three}.file(), ErrUnsupported},
		"with more frames":            {recording{experiment: loop(1, []item{count(2)}), frames: three}.file(), ErrUnsupported},
		"with two loops in time": {
			recording{experiment: loop(1, []item{count(2)}, loop(4, []item{count(2)}, loop(1, []item{count(2)}))), frames: frames(8, 2)}.file(), ErrUnsupported,
		},
		"with frames without an end":      {recording{frames: map[int][]byte{1 << 30: {1, 2}}}.file(), ErrUnsupported},
		"without frames":                  {recording{}.file(), ErrDamaged},
		"with frames of no size":          {with("uiWidth", uint32(0)), ErrDamaged},
		"with rows that are too short":    {with("uiWidthBytes", uint32(1)), ErrDamaged},
		"with fewer samples than it says": {with("uiHeight", uint32(1<<10)), ErrDamaged},
		"with frames that are too short":  {recording{frames: map[int][]byte{0: {1}}}.file(), ErrDamaged},
		"that broke off":                  {usual[:len(usual)-50], ErrDamaged},
		"without what its frames are":     {bytes.ReplaceAll(usual, []byte(nd2Attributes), []byte("ImageAttributesXX!")), ErrDamaged},
	} {
		if err := refusal(test.file); !errors.Is(err, test.want) {
			t.Errorf("%s: the error is %v, not %v", name, err, test.want)
		}
	}
}
