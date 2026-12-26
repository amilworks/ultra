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
		"catalog": func() bool { return uploadImageDescriptorForPath(path, "image/tiff").Width == 40 },
		"check":   func() bool { return validatePreviewSource(path) == nil },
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
