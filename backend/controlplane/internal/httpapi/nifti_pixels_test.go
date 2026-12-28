package httpapi

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/hex"
	"flag"
	"fmt"
	"image"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

var updateNiftiPixels = flag.Bool("update-nifti-pixels", false, "write testdata/nifti_pixels.txt anew")

// niftiPixelFixture is a volume of 7 x 5 x 4 voxels.
type niftiPixelFixture struct {
	name            string
	datatype        int // the NIfTI code: 2 uint8, 4 int16, 16 float32, 512 uint16
	times, channels int
	slope, inter    float32
	order           binary.ByteOrder
	value           func(voxel int) float64
}

func (fixture niftiPixelFixture) bytes() []byte {
	order := fixture.order
	if order == nil {
		order = binary.LittleEndian
	}
	size := map[int]int{2: 1, 4: 2, 16: 4, 512: 2}[fixture.datatype]
	times, channels := max(fixture.times, 1), max(fixture.channels, 1)
	dimensions := []int{3, 7, 5, 4, times, channels}
	if channels > 1 {
		dimensions[0] = 5
	} else if times > 1 {
		dimensions[0] = 4
	}
	voxels := 7 * 5 * 4 * times * channels
	file := make([]byte, 352+voxels*size)
	order.PutUint32(file, 348)
	for index, dimension := range dimensions {
		order.PutUint16(file[40+index*2:], uint16(dimension))
	}
	order.PutUint16(file[70:], uint16(fixture.datatype))
	for axis := 1; axis <= 3; axis++ {
		order.PutUint32(file[76+axis*4:], math.Float32bits(1))
	}
	order.PutUint32(file[108:], math.Float32bits(352))
	order.PutUint32(file[112:], math.Float32bits(fixture.slope))
	order.PutUint32(file[116:], math.Float32bits(fixture.inter))
	copy(file[344:], "n+1\x00")
	for voxel := 0; voxel < voxels; voxel++ {
		value, at := fixture.value(voxel), file[352+voxel*size:]
		switch fixture.datatype {
		case 2:
			at[0] = uint8(value)
		case 4:
			order.PutUint16(at, uint16(int16(value)))
		case 512:
			order.PutUint16(at, uint16(value))
		case 16:
			order.PutUint32(at, math.Float32bits(float32(value)))
		}
	}
	return file
}

// The values have no pattern, so that a wrong voxel shows.
func scatteredValue(voxel, span int) float64 {
	return float64((voxel*7919 + voxel*voxel*31 + 17) % span)
}

func niftiPixelFixtures() []niftiPixelFixture {
	int16Value := func(voxel int) float64 { return scatteredValue(voxel, 1800) - 200 }
	uint8Value := func(voxel int) float64 { return scatteredValue(voxel, 251) }
	floatValue := func(voxel int) float64 { return (scatteredValue(voxel, 2048) - 700) / 7 }
	return []niftiPixelFixture{
		{name: "int16", datatype: 4, value: int16Value},
		{name: "int16-4d", datatype: 4, times: 3, value: int16Value},
		{name: "int16-5d", datatype: 4, times: 2, channels: 3, value: int16Value},
		{name: "int16-big-endian", datatype: 4, order: binary.BigEndian, value: int16Value},
		{name: "int16-scaled", datatype: 4, slope: 0.1, inter: 2.5, value: int16Value},
		{name: "uint16-ct", datatype: 512, slope: 1, inter: -1024, value: func(voxel int) float64 { return scatteredValue(voxel, 2048) }},
		{name: "uint8", datatype: 2, value: uint8Value},
		{name: "uint8-4d", datatype: 2, times: 2, value: uint8Value},
		{name: "float32", datatype: 16, value: floatValue},
		{name: "float32-4d", datatype: 16, times: 3, value: floatValue},
	}
}

func niftiPixelRequests(fixture niftiPixelFixture) []string {
	requests := []string{
		"slice?axis=z&z=0", "slice?axis=z&z=3", "slice?axis=y&y=0", "slice?axis=y&y=4", "slice?axis=x&x=0", "slice?axis=x&x=6",
		"slice?axis=z&z=1&enhancement=f", "slice?axis=y&y=2&enhancement=f&negative=true",
		"slice?axis=z&z=1&enhancement=hounsfield:40:80", "slice?axis=x&x=3&enhancement=hounsfield:-20.5:301",
		"slice?axis=z&z=1&window_min=10&window_max=100", "slice?axis=z&z=1&window_min=0&window_max=510", "slice?axis=y&y=1&window_min=10.5&window_max=90.25",
		"slice?axis=z&z=1&negative=true", "slice?axis=z&z=1&gamma=2.2", "slice?axis=z&z=1&gamma=0.4&negative=true",
		"preview", "display", "preview?axis=y", "preview?axis=x&x=2&enhancement=f", "preview?z=99",
		"thumbnail", "thumbnail?enhancement=hounsfield:40:80", "thumbnail?negative=true&gamma=2",
	}
	for t := 1; t < fixture.times; t++ {
		requests = append(requests, fmt.Sprintf("slice?axis=z&z=2&t=%d", t), fmt.Sprintf("slice?axis=y&y=3&t=%d", t), fmt.Sprintf("preview?z=1&t=%d", t))
	}
	for c := 1; c < fixture.channels; c++ {
		requests = append(requests, fmt.Sprintf("slice?axis=x&x=5&t=1&channel=%d", c), fmt.Sprintf("preview?z=1&t=1&c=%d", c))
	}
	return requests
}

// Every plane of a NIfTI volume keeps its pixels, whether the file is compressed or not.
func TestNiftiPixelsMatchTheRecording(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE", "0")
	recording := filepath.Join("testdata", "nifti_pixels.txt")
	recorded := map[string]string{}
	if !*updateNiftiPixels {
		content, err := os.ReadFile(recording)
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range strings.Split(strings.TrimSpace(string(content)), "\n") {
			request, pixels, _ := strings.Cut(line, " = ")
			recorded[request] = pixels
		}
	}
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version: "test-version", Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: t.TempDir(),
	})
	var lines []string
	for _, fixture := range niftiPixelFixtures() {
		plain := fixture.bytes()
		var packed bytes.Buffer
		writer := gzip.NewWriter(&packed)
		if _, err := writer.Write(plain); err != nil {
			t.Fatal(err)
		}
		if err := writer.Close(); err != nil {
			t.Fatal(err)
		}
		plainID := uploadNamedFileForProxyTest(t, router, fixture.name+".nii", plain)
		packedID := uploadNamedFileForProxyTest(t, router, fixture.name+".nii.gz", packed.Bytes())
		for _, request := range niftiPixelRequests(fixture) {
			name := fixture.name + " " + request
			pixels := niftiPixels(t, router, plainID, request)
			if fromPacked := niftiPixels(t, router, packedID, request); fromPacked != pixels {
				t.Errorf("%s: the compressed file gives\n%s, the plain one\n%s", name, fromPacked, pixels)
			}
			if *updateNiftiPixels {
				lines = append(lines, name+" = "+pixels)
			} else if want, known := recorded[name]; !known || pixels != want {
				t.Errorf("%s: got\n%s, recorded is\n%s", name, pixels, want)
			}
		}
	}
	if *updateNiftiPixels {
		if err := os.WriteFile(recording, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// Two files with the same physical values look the same, also when a negative slope turns the order of the stored
// codes around.
func TestANegativeSlopeDoesNotTurnThePictureAround(t *testing.T) {
	t.Parallel()
	control := newImagingTest(t, "", "")
	value := func(voxel int) float64 { return scatteredValue(voxel, 1800) - 200 }
	rising := niftiPixelFixture{name: "rising", datatype: 4, times: 2, slope: 0.5, inter: -80, value: value}
	falling := niftiPixelFixture{
		name: "falling", datatype: 4, times: 2, slope: -0.5, inter: -80, value: func(voxel int) float64 { return -value(voxel) },
	}
	risingID := uploadNamedFileForProxyTest(t, control.router, "rising.nii", rising.bytes())
	fallingID := uploadNamedFileForProxyTest(t, control.router, "falling.nii", falling.bytes())
	compare := func(ofRising, ofFalling string) {
		want := niftiPixels(t, control.router, risingID, ofRising)
		if got := niftiPixels(t, control.router, fallingID, ofFalling); got != want {
			t.Errorf("%s: with a negative slope\n%s, with a positive one\n%s", ofFalling, got, want)
		}
	}
	for _, request := range niftiPixelRequests(rising) {
		if !strings.Contains(request, "window_min") {
			compare(request, request)
		}
	}
	// These windows are stored codes.
	compare("slice?axis=z&z=1&window_min=-90.5&window_max=700", "slice?axis=z&z=1&window_min=-700&window_max=90.5")
}

func niftiPixels(t *testing.T, router http.Handler, fileID, request string) string {
	t.Helper()
	target := "/v2/uploads/" + fileID + "/" + request
	if strings.HasPrefix(request, "thumbnail") {
		target = "/v2/resources/" + fileID + "/" + request
	}
	req := httptest.NewRequest(http.MethodGet, target, nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("%s: status %d, %s", request, rec.Code, rec.Body)
	}
	decoded, err := png.Decode(rec.Body)
	if err != nil {
		t.Fatalf("%s: %v", request, err)
	}
	gray, ok := decoded.(*image.Gray)
	if !ok {
		t.Fatalf("%s: a %T is not a gray image", request, decoded)
	}
	return fmt.Sprintf("%dx%d %s", gray.Rect.Dx(), gray.Rect.Dy(), hex.EncodeToString(gray.Pix))
}
