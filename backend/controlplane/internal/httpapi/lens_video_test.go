package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/video"
)

// lensTestVideo is one of the files with which the reader of videos is tested.
func lensTestVideo(t *testing.T, name string) []byte {
	t.Helper()
	content, err := os.ReadFile("../video/testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return content
}

// lensTestListed is a row of the list of the pictures.
type lensTestListed struct {
	offset uint64
	size   uint32
	isKey  bool
	shown  int32
}

func lensTestVideoList(t *testing.T, list []byte) (rows []lensTestListed) {
	t.Helper()
	if len(list)%lensVideoFrame != 0 {
		t.Fatalf("a list of %d bytes", len(list))
	}
	for ; len(list) > 0; list = list[lensVideoFrame:] {
		size := binary.LittleEndian.Uint32(list[8:])
		rows = append(rows, lensTestListed{
			binary.LittleEndian.Uint64(list), size &^ (1 << 31), size>>31 == 1, int32(binary.LittleEndian.Uint32(list[12:])),
		})
	}
	return rows
}

func TestLensHandsOutWhatADecoderNeeds(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	for _, test := range []struct {
		name, codec string
		shape       [5]int64
		turned      int
		// aspect is how much wider than high a pixel is.
		aspect float64
	}{
		{"h264.mp4", "avc1.64000b", [5]int64{24, 3, 1, 62, 90}, 0, 1},
		{"hevc.mp4", "hvc1.1.6.L60.B0", [5]int64{24, 3, 1, 62, 90}, 0, 1},
		{"vp8.webm", "vp8", [5]int64{24, 3, 1, 62, 90}, 0, 1},
		{"av1.webm", "av01.0.00M.08", [5]int64{24, 3, 1, 62, 90}, 0, 1},
		{"turned.mov", "avc1.64000b", [5]int64{24, 3, 1, 90, 62}, 3, 135.0 / 124},
	} {
		content := lensTestVideo(t, test.name)
		id := server.upload(test.name, content)
		document := server.document(id)
		_, levels := server.levels(document)
		facts := document.Ultra.Video
		if facts == nil || facts.Codec != test.codec || facts.Turned != test.turned || facts.Width != 90 || facts.Height != 62 {
			t.Fatalf("%s: %+v", test.name, facts)
		}
		if levels[0].shape != test.shape || document.Ultra.Semantics != lensColour {
			t.Errorf("%s: %v is %q", test.name, levels[0].shape, document.Ultra.Semantics)
		}
		if step := document.Ultra.Time; step == nil || max(step.Step-0.1, 0.1-step.Step) > 1e-4 || step.At != nil {
			t.Errorf("%s: time %+v", test.name, step)
		}
		if metadata := document.Metadata["zarr.json"]; !strings.Contains(metadata, fmt.Sprintf("[%v,1,1,1,%v]", document.Ultra.Time.Step, test.aspect)) {
			t.Errorf("%s: the pixels are not %v wide in %s", test.name, test.aspect, metadata)
		}

		// The parts are the file.
		var whole []byte
		for part := 0; int64(len(whole)) < facts.Bytes; part++ {
			whole = append(whole, server.object(id, document, fmt.Sprint(facts.Parts, part))...)
		}
		if !bytes.Equal(whole, content) {
			t.Errorf("%s: the parts are not the file", test.name)
		}
		// And the list is that of the reader.
		file, err := video.Open(t.Context(), bytes.NewReader(content), int64(len(content)))
		if err != nil {
			t.Fatal(err)
		}
		for i, row := range lensTestVideoList(t, server.object(id, document, facts.Index)) {
			frame := file.Frames[i]
			if want := (lensTestListed{uint64(frame.Offset), uint32(frame.Size), frame.IsKey, frame.Shown}); row != want {
				t.Errorf("%s: picture %d is %+v, want %+v", test.name, i, row, want)
			}
		}
		for _, path := range []string{"0/c/0/0/0/0/0", "video/parts/1", "video/parts/01", "video/parts/", "video/other"} {
			if answer := server.get(id, document.Store+path); answer.Code != http.StatusNotFound || answer.Header().Get(lensStateHeader) != "" {
				t.Errorf("%s: %s = %d %s", test.name, path, answer.Code, answer.Body)
			}
		}
	}
}

func TestLensSaysWhenThePicturesOfAnUnevenVideoCome(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	time := server.document(server.upload("uneven.mp4", lensTestVideo(t, "uneven.mp4"))).Ultra.Time
	if time == nil || len(time.At) != 24 || time.At[0] != 0 || time.At[11] != 1.1 || time.At[23] != 4.5 {
		t.Errorf("%+v", time)
	}
}

// The levels of a video are made in the browser, in one way: the server computes none of them, and
// nobody can ask for other ones.
func TestAVideoHasOnlyTheLevelsThatTheBrowserMakes(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	content := lensTestVideo(t, "vp8.webm")
	// The first picture says that it is large. The server does not decode it.
	size := content[bytes.Index(content, []byte{0x9d, 0x01, 0x2a})+3:]
	binary.LittleEndian.PutUint16(size, 1800)
	binary.LittleEndian.PutUint16(size[2:], 1240)
	id := server.upload("large.webm", content)
	for _, path := range []string{"lens", "lens?semantics=intensity", "lens?semantics=labels"} {
		document := server.picture(id, path)
		_, levels := server.levels(document)
		if len(levels) < 2 || levels[1].path != "mean/1" || document.Ultra.Semantics != lensColour {
			t.Errorf("%s: %q with %+v", path, document.Ultra.Semantics, levels)
		}
		if document.Ultra.ComputedFrom != 0 {
			t.Errorf("%s: the server says that it computes levels from %d on", path, document.Ultra.ComputedFrom)
		}
	}
}

// The parts of a large file are asked for one after the other, and a browser keeps each of them.
func TestLensHandsOutALargeVideoInParts(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	content := lensTestVideo(t, "h264.mp4")
	// Whatever is behind the last box belongs to the file.
	content = append(content, 0, 0, 16, 0, 'f', 'r', 'e', 'e')
	content = append(content, bytes.Repeat([]byte{7}, 4088+2*lensVideoPart)...)
	binary.BigEndian.PutUint32(content[len(content)-4096-2*lensVideoPart:], 4096+2*lensVideoPart)
	id := server.upload("long.mp4", content)
	document := server.document(id)
	for part, size := range []int{lensVideoPart, lensVideoPart, len(content) - 2*lensVideoPart} {
		answer := server.get(id, document.Store+fmt.Sprint(document.Ultra.Video.Parts, part))
		if !bytes.Equal(answer.Body.Bytes(), content[part*lensVideoPart:][:size]) || answer.Header().Get("Cache-Control") != lensImmutable {
			t.Errorf("part %d has %d bytes, want %d, %v", part, answer.Body.Len(), size, answer.Header())
		}
	}
}

// Pictures that no browser plays are samples like any others.
func TestLensShowsStills(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	open := func(name string) (lensTestLevel, []byte) {
		id := server.upload(name, lensTestVideo(t, name))
		document := server.document(id)
		if document.Ultra.Video != nil {
			t.Errorf("%s: a browser cannot decode it", name)
		}
		if step := document.Ultra.Time; step == nil || max(step.Step-0.1, 0.1-step.Step) > 1e-9 {
			t.Errorf("%s: time %+v", name, step)
		}
		if answer := server.get(id, document.Store+lensVideoIndex); answer.Code != http.StatusNotFound {
			t.Errorf("%s: the list = %d", name, answer.Code)
		}
		return server.finest(id, document, 1)
	}
	level, raw := open("raw.avi")
	if level.shape != [5]int64{5, 3, 1, 31, 45} {
		t.Fatal(level.shape)
	}
	for _, name := range []string{"raw.mov", "png.mov"} {
		if other, samples := open(name); other.shape != level.shape || !bytes.Equal(samples, raw) {
			t.Errorf("%s has not the samples of raw.avi", name)
		}
	}
	if grey, _ := open("grey.avi"); grey.shape != [5]int64{5, 1, 1, 31, 45} {
		t.Error(grey.shape)
	}
	if photos, samples := open("jpeg.avi"); photos.shape != [5]int64{12, 3, 1, 62, 90} || slices.Max(samples) < 200 {
		t.Error(photos.shape)
	}
	// The pictures differ, so one is not shown in place of the others.
	if first := raw[:3*31*45]; bytes.Equal(first, raw[3*31*45:2*3*31*45]) {
		t.Error("all time points are the same")
	}
}

// Some cameras write plain samples as they come, and how the camera was held beside them.
func TestLensTurnsStills(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	const width, height, one = 45, 31, 1 << 16
	for _, name := range []string{"raw.mov", "png.mov"} {
		upright := lensTestVideo(t, name)
		id := server.upload(name, upright)
		_, raw := server.finest(id, server.document(id), 1)
		for turned, matrix := range map[int][4]int32{1: {0, one, -one, 0}, 2: {-one, 0, 0, -one}, 3: {0, -one, one, 0}} {
			content := bytes.Clone(upright)
			// The matrix is 40 bytes behind the beginning of the content.
			rows := content[bytes.Index(content, []byte("tkhd"))+4+40:]
			for i, at := range []int{0, 4, 12, 16} {
				binary.BigEndian.PutUint32(rows[at:], uint32(matrix[i]))
			}
			id := server.upload(fmt.Sprint(turned, name), content)
			level, samples := server.finest(id, server.document(id), 1)
			wide, high := int64(width), int64(height)
			if turned != 2 {
				wide, high = high, wide
			}
			if level.shape != [5]int64{5, 3, 1, high, wide} {
				t.Fatalf("%s: %v", name, level.shape)
			}
			for place := range samples {
				// Where the sample was before: it is read from the corner that is on the upper left now.
				x, y := int64(place)%wide, int64(place)/wide%high
				switch turned {
				case 1:
					x, y = y, height-1-x
				case 2:
					x, y = width-1-x, height-1-y
				case 3:
					x, y = width-1-y, x
				}
				if plane := int64(place) / (width * height); samples[place] != raw[(plane*height+y)*width+x] {
					t.Fatalf("%s, turned %d times: sample %d is another one", name, turned, place)
				}
			}
		}
	}
}

// What a request needs is counted before it is taken. So no more is read than is counted.
func TestLensReadsNoMoreOfAStillThanItNeeds(t *testing.T) {
	content := lensTestVideo(t, "raw.avi")
	file, err := video.Open(t.Context(), bytes.NewReader(content), int64(len(content)))
	if err != nil {
		t.Fatal(err)
	}
	needed := file.Frames[0].Size
	file.Frames[0].Size = int64(len(content)) - file.Frames[0].Offset
	coded, err := lensStillBytes(bytes.NewReader(content), file, 0)
	if err != nil || int64(len(coded)) != needed || needed < 3*45*31 || needed > 3*48*31 {
		t.Errorf("%d bytes, %v", len(coded), err)
	}
	packed := &video.File{Stills: &video.Stills{IsPacked: true}, Frames: []video.Frame{{Size: lensMaxStillBytes + 1}}}
	var refusal lensRefusal
	if _, err := lensStillBytes(bytes.NewReader(nil), packed, 0); !errors.As(err, &refusal) {
		t.Error("a photo with far too many bytes:", err)
	}
}

func TestLensRefusesVideosThatItWouldShowWrongly(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	phone := lensTestVideo(t, "hevc.mp4")
	for name, test := range map[string]struct {
		content []byte
		want    string
	}{
		"old.mp4":   {lensTestVideo(t, "old.mp4"), `415 {"error":"lens_unsupported","reason":"format"}`},
		"cut.mp4":   {phone[:len(phone)/2], `422 {"error":"lens_unreadable","reason":"damaged"}`},
		"other.avi": {[]byte("a text that somebody has called a video"), `415 {"error":"lens_unsupported","reason":"format"}`},
	} {
		id := server.upload(name, test.content)
		if got := server.answer(id, "lens"); got != test.want {
			t.Errorf("%s: %s", name, got)
		}
		if _, descriptor := server.viewer(id); strings.Contains(lensTestJSON(t, descriptor["lens"]), "true") {
			t.Errorf("%s: %v", name, descriptor["lens"])
		}
	}
	for name, colour := range map[string]video.Colour{
		"a bright one":  {Bits: 8, Transfer: 18, Matrix: 9, Across: 2, Down: 2},
		"a deep one":    {Bits: 10, Matrix: 1, Across: 2, Down: 2},
		"a grey one":    {Bits: 8, Matrix: 1},
		"one with rgb":  {Bits: 8, IsRGB: true, Across: 1, Down: 1},
		"one with more": {Bits: 8, Matrix: 14, Across: 2, Down: 2},
	} {
		if err := checkLensVideo(&video.File{Codec: "vp8", Colour: colour}); err == nil {
			t.Errorf("%s is shown", name)
		}
	}
	if err := checkLensVideo(&video.File{Codec: "vp8", Colour: video.Colour{Bits: 8, Across: 2, Down: 2}}); err != nil {
		t.Error(err)
	}
}

func TestTheInterfaceLearnsWhetherAVideoHasSound(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	for name, want := range map[string]string{
		"turned.mov": `{"supported": true, "format": "video", "has_sound": true}`,
		"h264.mp4":   `{"supported": true, "format": "video"}`,
		"old.mp4":    `{"supported": false, "reason": "format"}`,
	} {
		status, descriptor := server.viewer(server.upload(name, lensTestVideo(t, name)))
		if status != http.StatusOK {
			t.Errorf("%s: %d", name, status)
		}
		checkLensJSON(t, name, lensTestJSON(t, descriptor["lens"]), want)
	}
	without := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	_, descriptor := without.viewer(without.upload("h264.mp4", lensTestVideo(t, "h264.mp4")))
	checkLensJSON(t, "switched off", lensTestJSON(t, descriptor["lens"]), lensTestDisabled)
}

// Files of DeltaVision microscopes have the same ending as the tapes of camcorders, and the systems of the
// uploaders think of those.
func TestAFileOfAMicroscopeIsNoVideoWhateverItsType(t *testing.T) {
	for _, test := range []struct {
		name, kind string
		want       bool
	}{
		{"cells.dv", "video/x-dv", false},
		{"cells.r3d", "video/x-r3d", false},
		{"film.mp4", "application/octet-stream", true},
		{"film.MOV", "", true},
		{"scan.lif_15.mp4", "video/mp4", true},
		{"recording", " Video/WebM", true},
		{"photo.png", "image/png", false},
	} {
		if got := isVideoUpload(test.name, test.kind); got != test.want {
			t.Errorf("%s of the type %q: %v", test.name, test.kind, got)
		}
	}
}

// The previous viewer had copies made of some videos. The engine shows one in place of a video that it refuses.
func TestTheInterfaceLearnsOfTheCopyOfAVideo(t *testing.T) {
	const refused = `{"supported": false, "reason": "format"}`
	info, tiff, _ := lensTestCopy(t)
	for name, test := range map[string]struct {
		formats []string
		want    string
	}{
		"with copies":    {[]string{lensFormatVideo, lensFormatConverted}, `{"supported": true, "format": "converted"}`},
		"without copies": {[]string{lensFormatVideo}, refused},
	} {
		server := newLensTestServer(t, withLensTestFormats(test.formats...))
		id := server.upload("old.mp4", lensTestVideo(t, "old.mp4"))
		_, descriptor := server.viewer(id)
		checkLensJSON(t, name+", before there is one", lensTestJSON(t, descriptor["lens"]), refused)
		server.copied(id, "libbioimage", "uint16", info, tiff)
		_, descriptor = server.viewer(id)
		checkLensJSON(t, name, lensTestJSON(t, descriptor["lens"]), test.want)
		if test.want != refused {
			server.finest(id, server.document(id), 2)
		}
	}
}

// stuckReader is a file on a disk that never answers.
type stuckReader struct{ ctx context.Context }

func (file stuckReader) ReadAt([]byte, int64) (int, error) {
	<-file.ctx.Done()
	return 0, file.ctx.Err()
}

func TestNobodyWaitsTwiceForAVideoThatTakesTooLong(t *testing.T) {
	within, cancel := context.WithTimeout(t.Context(), time.Millisecond)
	defer cancel()
	content, err := readLensVideo(t.Context(), stuckReader{within}, 100, time.Millisecond)
	if err != nil || content.refusal == nil {
		t.Errorf("%+v, %v", content, err)
	}
	// If whoever asked has gone, nothing is known about the file.
	gone, cancel := context.WithCancel(t.Context())
	cancel()
	if content, err := readLensVideo(gone, stuckReader{gone}, 100, time.Hour); err == nil {
		t.Errorf("%+v", content)
	}
}

// The page asks for the viewer before it shows anything. While others are reading long files, it learns
// that the engine will open the video.
func TestThePageDoesNotWaitForTheListOfAVideo(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	id := server.upload("turned.mov", lensTestVideo(t, "turned.mov"))
	record := uploadedResourceRecordForTest(t, server.memory, id)
	deps := ServerDeps{UploadRoot: server.root, LensEngineEnabled: true, LensEngineFormats: []string{lensFormatVideo}}
	source := func() *lensSource {
		found, err := deps.lensSourceOf(record, uploadedSourcePathForTest(t, server.root, id))
		if err != nil {
			t.Fatal(err)
		}
		return found
	}
	slots := server.engine.videos.slots
	if err := slots.Acquire(t.Context(), lensLayoutsAtOnce); err != nil {
		t.Fatal(err)
	}
	if hasSound, err := server.engine.lookAtVideo(source(), time.Millisecond); hasSound || err != nil {
		t.Error(hasSound, err)
	}
	slots.Release(lensLayoutsAtOnce)
	if hasSound, err := server.engine.lookAtVideo(source(), time.Minute); !hasSound || err != nil {
		t.Error(hasSound, err)
	}
}

// Phones do not take their pictures evenly, and a film may be long.
func TestThePageLearnsTheTimesOfALongVideo(t *testing.T) {
	const count = 300_000
	file := &video.File{Scale: 1000, Times: make([]int64, count)}
	for i := range file.Times {
		file.Times[i] = int64(i) * 33
		if i > count/2 {
			file.Times[i] += 5000
		}
	}
	time := lensVideoTime(file)
	if len(time.At) != count || time.At[1] != 0.033 || time.At[count-1] != (count-1)*0.033+5 {
		t.Errorf("%d times", len(time.At))
	}
}

// Two films of many hours are looked at in turn. Each keeps its list.
func TestTheListsOfTwoLongVideosAreKept(t *testing.T) {
	videos := newLensLayouts(lensVideoPlanes)
	for _, version := range []string{"one", "other"} {
		videos.put(version, &lensVideo{File: &video.File{Frames: make([]video.Frame, 1<<20)}})
	}
	if videos.get("one") == nil || videos.get("other") == nil {
		t.Error("one has pushed out the other")
	}
}

// To read the list of a long recording takes a while, and every part asks for it.
func TestTheListOfAVideoIsReadOnce(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatVideo))
	for _, name := range []string{"h264.mkv", "old.mp4"} {
		id := server.upload(name, lensTestVideo(t, name))
		server.get(id, "lens")
		if len(server.engine.videos.kept) == 0 || server.engine.videos.kept[0].planes < lensFilePlanes {
			t.Fatalf("%s: nothing is kept", name)
		}
		first := server.engine.videos.kept[0].content
		server.get(id, "lens")
		server.viewer(id)
		if server.engine.videos.kept[0].content != first {
			t.Errorf("%s was read again", name)
		}
	}
}
