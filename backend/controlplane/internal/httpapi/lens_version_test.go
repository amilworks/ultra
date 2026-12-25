package httpapi

import (
	"bytes"
	"net/http"
	"os"
	"testing"
	"time"
)

// Two files of the same layout have their strips at the same places, and their levels at the same paths.
func TestLensKeepsTwoFilesApart(t *testing.T) {
	const width, height = 1300, 1100
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG))
	for _, grey := range []byte{3, 200} {
		page := lensTestPage{width: width, height: height, samples: bytes.Repeat([]byte{grey}, width*height), isPacked: true}
		for name, content := range map[string][]byte{
			"scan.tif": lensTestTIFF(page), "scan.png": lensTestGreyPNG(t, width, height, grey),
		} {
			id := server.upload(name, content)
			document := server.document(id)
			if _, got := server.finest(id, document, 1); !bytes.Equal(got, page.samples) {
				t.Errorf("%s of %d shows %d", name, grey, got[0])
			}
			if chunk := server.object(id, document, "mean/1/c/0/0/0/0/0"); chunk[0] != grey {
				t.Errorf("the coarser level of %s of %d shows %d", name, grey, chunk[0])
			}
		}
	}
}

// Nothing changes a stored file after its upload. A restored backup or a broken disk can. Then level 0
// must not show the new numbers and the coarser levels the old ones.
func TestLensDoesNotMixTwoVersionsOfAFile(t *testing.T) {
	const width, height = 1300, 1100
	first, second := bytes.Repeat([]byte{40}, width*height), bytes.Repeat([]byte{90}, width*height)
	page := func(samples []byte, isPacked bool) []byte {
		return lensTestTIFF(lensTestPage{width: width, height: height, samples: samples, isPacked: isPacked})
	}
	scan := func(samples []byte) []byte {
		return lensTestNifti{datatype: 2, dims: []int64{width, height, 1}, samples: samples}.write(t, 1)
	}
	for name, versions := range map[string][2][]byte{
		"scan.tif":   {page(first, false), page(second, false)},
		"packed.tif": {page(first, true), page(second, true)},
		"scan.png":   {lensTestGreyPNG(t, width, height, 40), lensTestGreyPNG(t, width, height, 90)},
		"scan.nii":   {scan(first), scan(second)},
	} {
		t.Run(name, func(t *testing.T) {
			if len(versions[0]) != len(versions[1]) {
				t.Fatal("the versions have different sizes")
			}
			server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatNIfTI))
			id := server.upload(name, versions[0])
			document := server.document(id)
			finest, coarser := document.Store+"0/c/0/0/0/0/0", document.Store+"mean/1/c/0/0/0/0/0"
			moment := time.Now()
			replace := func(content []byte) {
				server.writeFile(server.stored(id), content)
				// Two writes in the same moment would look like one.
				moment = moment.Add(time.Minute)
				if err := os.Chtimes(server.stored(id), moment, moment); err != nil {
					t.Fatal(err)
				}
			}
			expect := func(sample byte) {
				t.Helper()
				for _, path := range []string{finest, coarser} {
					answer := server.get(id, path)
					if answer.Code != http.StatusOK || answer.Body.Bytes()[0] != sample {
						t.Errorf("%s = %d with samples of %d, want %d", path, answer.Code, answer.Body.Bytes()[0], sample)
					}
				}
			}
			expect(40)
			replace(versions[1])
			expect(90)
			replace(versions[1][:len(versions[1])/2])
			if got := server.answer(id, "lens"); got != `422 {"error":"lens_unreadable","reason":"damaged"}` {
				t.Errorf("the document of half a file: %s", got)
			}
			for _, path := range []string{finest, coarser} {
				// The browser asks again after this, and says that it is a problem of the server.
				if answer := server.get(id, path); answer.Code != http.StatusInternalServerError {
					t.Errorf("%s of half a file = %d", path, answer.Code)
				}
			}
			replace(versions[0])
			expect(40)
		})
	}
}
