package httpapi

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"math/rand/v2"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// lensTestDamage changes a file the way that broken disks, broken programs and lost connections
// do: some bytes are other ones, or the end is missing.
func lensTestDamage(random *rand.Rand, whole []byte) []byte {
	file := slices.Clone(whole)
	// What a file says about itself is mostly at its beginning or at its end.
	places := []int{len(file), min(len(file), 400)}
	for range 1 + random.IntN(4) {
		at := random.IntN(places[random.IntN(2)])
		if random.IntN(3) == 0 {
			at = len(file) - 1 - random.IntN(min(len(file), 200))
		}
		switch random.IntN(4) {
		case 0:
			file[at] ^= 1 << random.IntN(8)
		case 1:
			file[at] = byte(random.UintN(256))
		case 2:
			file[at] = []byte{0, 1, 127, 128, 255}[random.IntN(5)]
		case 3:
			for i := at; i < min(at+4, len(file)); i++ {
				file[i] = []byte{0, 255}[random.IntN(2)]
			}
		}
	}
	if random.IntN(5) == 0 {
		file = file[:1+random.IntN(len(file))]
	}
	return file
}

// lensTestFiles are small valid files of all formats that the server reads itself.
func lensTestFiles(t *testing.T) map[string][]byte {
	t.Helper()
	_, stack, _ := lensTestCopy(t)
	raw := make([]byte, 2*24*18*5*2)
	for i := range raw {
		raw[i] = byte(i * 7919 >> 4)
	}
	volume := lensTestNifti{
		order: binary.BigEndian, datatype: 4, dims: []int64{24, 18, 5, 2},
		pixdim: [8]float64{1, 0.5, 0.5, 2}, units: 2, samples: raw,
	}
	grey := image.NewGray16(image.Rect(0, 0, 31, 23))
	copy(grey.Pix, lensTestSamples(len(grey.Pix)))
	var figure bytes.Buffer
	if err := png.Encode(&figure, grey); err != nil {
		t.Fatal(err)
	}
	return map[string][]byte{
		"pages.tif":     lensTestTIFF(newLensTestPage(40, 30), newLensTestPage(40, 30), newLensTestPage(9, 9)),
		"stack.ome.tif": stack,
		"photo.jpg":     testJPEGBytes(t, 60, 45),
		"figure.png":    testPNGBytes(t, 60, 45),
		"grey.png":      figure.Bytes(),
		"scan.nii":      volume.write(t, 1),
		"scan2.nii":     volume.write(t, 2),
		"scan.nii.gz":   lensTestGzip(t, volume.write(t, 1)),
		"cells.dream3d": lensTestHDF5(t, "cells"),
		"stack.h5":      lensTestHDF5(t, "stack"),
		"views.h5":      lensTestHDF5(t, "views"),
		"cells.ims":     lensTestHDF5(t, "imaris"),
	}
}

func TestLensRefusesADamagedFileOrShowsAllOfIt(t *testing.T) {
	rounds := 40
	if text := os.Getenv("LENS_TEST_ROUNDS"); text != "" {
		rounds, _ = strconv.Atoi(text)
	}
	formats := withLensTestFormats(
		lensFormatNIfTI, lensFormatTIFF, lensFormatPNG, lensFormatJPEG, lensFormatHDF5, lensFormatIMS,
	)
	for name, whole := range lensTestFiles(t) {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			random := rand.New(rand.NewPCG(uint64(len(name)), 7))
			server := newLensTestServer(t, formats)
			statuses := map[int]int{}
			for round := range rounds {
				content := whole
				if round > 0 {
					content = lensTestDamage(random, whole)
				}
				id := server.upload(name, content)
				answer := server.get(id, "lens")
				statuses[answer.Code]++
				switch answer.Code {
				case http.StatusUnsupportedMediaType, http.StatusUnprocessableEntity:
					continue
				case http.StatusOK:
				default:
					t.Fatalf("round %d: %d %s\n%x", round, answer.Code, answer.Body, content)
				}
				var document lensDocument
				if err := json.Unmarshal(answer.Body.Bytes(), &document); err != nil {
					t.Fatal(err)
				}
				server.expectItsChunks(id, document, func(format string, about ...any) {
					t.Fatalf("round %d: %s\n%x", round, fmt.Sprintf(format, about...), content)
				})
			}
			if statuses[http.StatusOK] == 0 || rounds > 20 && len(statuses) < 2 {
				t.Errorf("answers = %v, want some files that are shown and some that are not", statuses)
			}
		})
	}
}

// expectItsChunks asks for the first and the last chunk of each level. Each is there, or is
// known to be empty, or cannot be decoded.
func (server *lensTestServer) expectItsChunks(id string, document lensDocument, fail func(string, ...any)) {
	server.t.Helper()
	_, levels := server.levels(document)
	for _, level := range levels {
		last, bytes := [5]int64{}, int64(1)
		for axis, chunk := range level.chunk {
			last[axis] = (level.shape[axis] - 1) / chunk
			bytes *= chunk
		}
		for _, index := range [][5]int64{{}, last} {
			path := level.path + "/c/" + strings.Trim(strings.ReplaceAll(fmt.Sprint(index), " ", "/"), "[]")
			answer := server.get(id, document.Store+path)
			switch {
			case answer.Code == http.StatusOK && int64(answer.Body.Len())%bytes == 0 && answer.Body.Len() > 0:
			case answer.Code == http.StatusUnprocessableEntity:
			case answer.Code == http.StatusNotFound && answer.Header().Get(lensStateHeader) == "absent":
			default:
				fail("%s of %v = %d with %d bytes", path, level.shape, answer.Code, answer.Body.Len())
			}
		}
	}
}
