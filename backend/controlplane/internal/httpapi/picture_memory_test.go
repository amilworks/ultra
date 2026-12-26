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

// claimSize makes the header of a small PNG file say that the picture is larger.
func claimSize(content []byte, width, height uint32) []byte {
	claimed := bytes.Clone(content)
	binary.BigEndian.PutUint32(claimed[16:], width)
	binary.BigEndian.PutUint32(claimed[20:], height)
	binary.BigEndian.PutUint32(claimed[29:], crc32.ChecksumIEEE(claimed[12:29]))
	return claimed
}

// The header says how much memory a picture needs. It is decoded only when that fits beside the pictures in use.
func TestAPictureIsDecodedOnlyWhenItFits(t *testing.T) {
	control := newImagingTest(t, "", "")
	content := testPNGBytes(t, 40, 30)
	small := uploadNamedFileForProxyTest(t, control.router, "photo.png", content)
	large := uploadNamedFileForProxyTest(t, control.router, "photo.png", claimSize(content, 20_000, 20_000))
	broken := uploadNamedFileForProxyTest(t, control.router, "photo.png", claimSize(content, 400, 300))
	for _, route := range []string{"/preview?negative=true", "/display?negative=true", "/histogram"} {
		if answer := getAsOwner(t, control.router, "/v2/uploads/"+small+route, nil); answer.Code != http.StatusOK {
			t.Errorf("%s: status = %d, body = %s", route, answer.Code, answer.Body)
		}
		if answer := getAsOwner(t, control.router, "/v2/uploads/"+large+route, nil); answer.Code != http.StatusRequestEntityTooLarge {
			t.Errorf("%s, claiming 20,000 x 20,000: status = %d, body = %s", route, answer.Code, answer.Body)
		}
		if answer := getAsOwner(t, control.router, "/v2/uploads/"+broken+route, nil); answer.Code != http.StatusUnsupportedMediaType {
			t.Errorf("%s, with missing pixels: status = %d, body = %s", route, answer.Code, answer.Body)
		}

		release, err := previewInFlightBudget.admit(defaultPreviewInFlightBytes)
		if err != nil {
			t.Fatalf("%s kept its memory: %v", route, err)
		}
		answer := getAsOwner(t, control.router, "/v2/uploads/"+small+route, nil)
		release()
		if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
			t.Errorf("%s, while all memory is in use: status = %d, body = %s", route, answer.Code, answer.Body)
		}
	}
}

// The header of a JPEG file may say that it has no rows, and it is then decoded to nothing. TIFF files are for the
// image service, also those with the name of a photo.
func TestWhatIsNoPhotoIsRefused(t *testing.T) {
	control := newImagingTest(t, "", "")
	empty := testJPEGBytes(t, 40, 30)
	binary.BigEndian.PutUint16(empty[bytes.Index(empty, []byte{0xff, 0xc0})+5:], 0)
	for name, content := range map[string][]byte{"empty.jpg": empty, "scan.png": testGray16TIFFBytes(t, 40, 30, nil)} {
		fileID := uploadNamedFileForProxyTest(t, control.router, name, content)
		for _, route := range []string{"/preview?negative=true", "/display?negative=true", "/histogram"} {
			if answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+route, nil); answer.Code != http.StatusUnsupportedMediaType {
				t.Errorf("%s%s: status = %d, body = %s", name, route, answer.Code, answer.Body)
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
