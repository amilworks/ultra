package httpapi

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"image"
	"net/http"
	"os"
	"runtime"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"golang.org/x/image/tiff"
)

// claimSize makes the header of a small picture say that it is larger.
func claimSize(t *testing.T, content []byte, width, height uint32) []byte {
	t.Helper()
	claimed := bytes.Clone(content)
	if bytes.HasPrefix(claimed, []byte("\x89PNG")) {
		binary.BigEndian.PutUint32(claimed[16:], width)
		binary.BigEndian.PutUint32(claimed[20:], height)
		binary.BigEndian.PutUint32(claimed[29:], crc32.ChecksumIEEE(claimed[12:29]))
		return claimed
	}
	directory := binary.LittleEndian.Uint32(claimed[4:])
	for entry := range uint32(binary.LittleEndian.Uint16(claimed[directory:])) {
		field := claimed[directory+2+entry*12:]
		switch binary.LittleEndian.Uint16(field) {
		case 256: // ImageWidth
			binary.LittleEndian.PutUint32(field[8:], width)
		case 257: // ImageLength
			binary.LittleEndian.PutUint32(field[8:], height)
		}
	}
	return claimed
}

// The header says how much memory a picture needs. It is decoded only when that fits beside the pictures in use.
func TestAPictureIsDecodedOnlyWhenItFits(t *testing.T) {
	control := newImagingTest(t, "", "")
	var page bytes.Buffer
	if err := tiff.Encode(&page, image.NewGray(image.Rect(0, 0, 40, 30)), nil); err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string][]byte{
		"page.tif":  page.Bytes(),
		"stack.tif": testOmeTIFFStackBytes(t, 40, 30, 1, 1, []string{"A"}, make([]uint16, 40*30)),
		"photo.png": testPNGBytes(t, 40, 30),
	} {
		for _, route := range []string{"/preview?negative=true", "/display?negative=true", "/histogram"} {
			small := uploadNamedFileForProxyTest(t, control.router, name, content)
			if answer := getAsOwner(t, control.router, "/v2/uploads/"+small+route, nil); answer.Code != http.StatusOK {
				t.Errorf("%s%s: status = %d, body = %s", name, route, answer.Code, answer.Body)
			}
			large := uploadNamedFileForProxyTest(t, control.router, name, claimSize(t, content, 20_000, 20_000))
			if answer := getAsOwner(t, control.router, "/v2/uploads/"+large+route, nil); answer.Code != http.StatusRequestEntityTooLarge {
				t.Errorf("%s%s, claiming 20,000 x 20,000: status = %d, body = %s", name, route, answer.Code, answer.Body)
			}

			broken := uploadNamedFileForProxyTest(t, control.router, name, claimSize(t, content, 400, 300))
			if answer := getAsOwner(t, control.router, "/v2/uploads/"+broken+route, nil); answer.Code != http.StatusUnsupportedMediaType {
				t.Errorf("%s%s, with missing pixels: status = %d, body = %s", name, route, answer.Code, answer.Body)
			}

			release, err := previewInFlightBudget.admit(defaultPreviewInFlightBytes)
			if err != nil {
				t.Fatalf("%s%s kept its memory: %v", name, route, err)
			}
			answer := getAsOwner(t, control.router, "/v2/uploads/"+small+route, nil)
			release()
			if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
				t.Errorf("%s%s, while all memory is in use: status = %d, body = %s", name, route, answer.Code, answer.Body)
			}
		}
	}
}

// The header of a JPEG file may say that it has no rows, and it is then decoded to nothing.
func TestAPictureWithoutPixelsIsRefused(t *testing.T) {
	control := newImagingTest(t, "", "")
	content := testJPEGBytes(t, 40, 30)
	binary.BigEndian.PutUint16(content[bytes.Index(content, []byte{0xff, 0xc0})+5:], 0)
	empty := uploadNamedFileForProxyTest(t, control.router, "photo.jpg", content)
	for _, route := range []string{"/preview?negative=true", "/display?negative=true", "/histogram"} {
		if answer := getAsOwner(t, control.router, "/v2/uploads/"+empty+route, nil); answer.Code != http.StatusUnsupportedMediaType {
			t.Errorf("%s: status = %d, body = %s", route, answer.Code, answer.Body)
		}
	}
}

// Many TIFF files have their directory behind the pixels.
func TestTheHeaderOfATIFFFileIsReadWithoutItsPixels(t *testing.T) {
	const pixels = 64 << 20
	var page bytes.Buffer
	if err := tiff.Encode(&page, image.NewGray(image.Rect(0, 0, 40, 30)), nil); err != nil {
		t.Fatal(err)
	}
	content := page.Bytes()
	directory := binary.LittleEndian.Uint32(content[4:])
	binary.LittleEndian.PutUint32(content[4:], pixels)
	path := t.TempDir() + "/scan.tif"
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = file.Close() }()
	for offset, part := range map[int64][]byte{0: content[:directory], pixels: content[directory:]} {
		if _, err := file.WriteAt(part, offset); err != nil {
			t.Fatal(err)
		}
	}
	for name, read := range map[string]func() bool{
		"catalog": func() bool {
			descriptor, err := uploadImageDescriptorForPath(path, "image/tiff")
			return err == nil && descriptor.Width == 40
		},
		"check": func() bool { return validatePreviewSource(path) == nil },
	} {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		ok := read()
		runtime.ReadMemStats(&after)
		if used := after.TotalAlloc - before.TotalAlloc; !ok || used > pixels/16 {
			t.Errorf("%s: readable = %t, %d bytes of memory for a header", name, ok, used)
		}
	}
}

// A slice needs its plane in memory, and the viewer and the histogram go through the volume in small pieces.
func TestTheVoxelsOfANiftiFileStayInTheFile(t *testing.T) {
	control := newImagingTest(t, "", "")
	upload := func(width, height, depth uint16) string {
		header := imagingtest.Nifti1{}.Bytes()
		for index, length := range []uint16{width, height, depth} {
			binary.LittleEndian.PutUint16(header[42+index*2:], length)
		}
		fileID := uploadNamedFileForProxyTest(t, control.router, "volume.nii", header)
		size := 352 + 2*int64(width)*int64(height)*int64(depth)
		if err := os.Truncate(uploadedSourcePathForTest(t, control.root, fileID), size); err != nil {
			t.Fatal(err)
		}
		return fileID
	}
	volume := upload(512, 512, 128)
	for _, route := range []string{"/slice?axis=x&x=9", "/slice?axis=y&y=9", "/slice?axis=z&z=9", "/preview", "/viewer", "/histogram"} {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		answer := getAsOwner(t, control.router, "/v2/uploads/"+volume+route, nil)
		runtime.ReadMemStats(&after)
		if used := after.TotalAlloc - before.TotalAlloc; answer.Code != http.StatusOK || used > 8<<20 {
			t.Errorf("%s: status = %d, %d bytes of memory for a volume of %d", route, answer.Code, used, 512*512*128*2)
		}
	}

	large := upload(20_000, 20_000, 1)
	for _, route := range []string{"/slice?axis=z&z=0", "/preview", "/display"} {
		if answer := getAsOwner(t, control.router, "/v2/uploads/"+large+route, nil); answer.Code != http.StatusRequestEntityTooLarge {
			t.Errorf("%s, 20,000 x 20,000: status = %d, body = %s", route, answer.Code, answer.Body)
		}
	}
	release, err := previewInFlightBudget.admit(defaultPreviewInFlightBytes)
	if err != nil {
		t.Fatalf("a slice kept its memory: %v", err)
	}
	answer := getAsOwner(t, control.router, "/v2/uploads/"+volume+"/slice?axis=z&z=9", nil)
	release()
	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
		t.Errorf("while all memory is in use: status = %d, body = %s", answer.Code, answer.Body)
	}
}
