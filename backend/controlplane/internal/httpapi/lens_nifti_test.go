package httpapi

import (
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// lensNibabelFiles were written by nibabel 5 and have the same content: 4 x 3 x 2 int16
// samples at 2 time points, counted up from 0, with a slope of 2 and an intercept of -10.
// They are independent evidence that the fields are read from the right places.
var lensNibabelFiles = []struct {
	name, endian, note string
	packed             string
}{
	{"nifti1 little sform", "little", "space:sform", `H4sIAAAAAAAC/8WQxw3CYAyFv0DovXcIvYQiFoAocGAIZkCMwAiMwAgcOCPIXBwwRaBwQNzw0y/bv23Z7y0VfjJV4MQhUO74rEbvfjO1v8Xcnu9n0mSAdhYfh7UJO4O/2Vfyp3d4MJ9fNx4TuFiPfHMUOnL/1vocXunj1w6HKKfiwo0HLz78BAgSIkxEdIuJEAmSpEiTIUuOPAWKlChTQaNKjToNmrRo06FLD50+A4aMuAJmfI/hwAEAAA==`},
	{"nifti1 big sform", "big", "space:sform", `H4sIAAAAAAAC/8WQxw3CAAxFX0LoPfTeayhiARIBB4ZgBsQIjMAIjMCBMwLm4oAVDhAQEjf8Zdnf35Zlg7LiF9MELlSBYuNdjYG5dfpi6eTzA1jSfKnaM/psI3zPP035Jpxf8tnxEU0pTuWO6+3BT5JbctB19zm/NibPHap8TsONBy8+/AQIEiJMhKj8LY5OgiQp0mTIkiNPgSIlylSoUqNOgyYt2nTo0qOPwYAhI8Z3KV35r8ABAAA=`},
	{"nifti2 little sform", "little", "space:sform", `H4sIAAAAAAAC/82SSRLBUBCGvzxBhJjHmGKeqXIBOYGFha0bOIOtU3EER7G0lPKehRSpYuXffNXD31Xd1TUB+8kSy7RNnTQ6Uk+GFIWP2gcG67oK5tH9VHfEyyDV1z1LrlWcd/kjab9bz2+zh61vv5u6z0XysPP5LidJQ/k2j3r2yy2E9wU6YSJEMYhhEieBRZKU9zEZb16OPAWKlChTwaZKjToNmji0aNOhS48+A4aMGDNhyow5C+5WkkAugAIAAA==`},
	{"nifti2 big sform", "big", "space:sform", `H4sIAAAAAAAC/82SuQ3CQBBFH8aAMZjT3JcBc5pDogFcAQEBKR1QAylV4RIohZAQS0xiIyM54ydvNV9/R7szoHQvzg5Db+uolPhIDTEpVEJMRPBL++dvurffvrS1XDl5tuQOQpN/VCJuwIuou6dr8D9fwofkzkH/LnVXE/8YsCux3qD481dJkSaDRhadHHkMChT9jSn7t1UxqVGnQZMWbTp06dFngMWQEWNsJkyZMWfBEocVazZs3zXk3R+AAgAA`},
	{"nifti1 little qform", "little", "space:qform", `H4sIAAAAAAAC/4thZCAKsAAhMwMTEDKCIbqsAJhu2A8kHP4tPWQfv8rBgYHBwwUoZo/AG5xB8gwMCgeBtBADQ4ETA8MCB4YBAjBfnGyst38jWreXgWEL0D1/DjEwTDhEqdl52oZwW5iAIcfCwMrAxsDOwMHAycDFwM3Aw8DLwMfADww3QWBACDOIMIgyiDGIM0gwSDJIMUgzyDDIMsgxyDMoMCgyKDEoM6gwqDKoMagzaDBoMmgxaDPoMOgy6DHoMwAAi4X4pcABAAA=`},
	{"nifti2 big qform", "big", "space:qform", `H4sIAAAAAAAC/2NgYJLJ0zZi4OWS4mJgYRBggAAWNJoZSjOh0Yw4aAyw/wOEdoDy7X+E7N+cfMfSgUPU+1G5qZpDJ1T8A3Yaaq0CTP8BFah5flBahGGwAZSwsH//wVLFuaVi//pDeysatQUcwhog/oiH0kF0dZsQSf5gAsY/CwMrAxsDOwMHAycDFwM3Aw8DLwMfAz8wxQgCTRNmEGEQZRBjEGeQYJBkkGKQZpBhkGWQY5BnUGBQZFBiUGZQYVBlUGNQZ9Bg0GTQYtBm0GHQZdBj0AcAloK2U4ACAAA=`},
}

func TestLensShowsWhatNibabelWrote(t *testing.T) {
	server := newLensTestServer(t)
	for _, file := range lensNibabelFiles {
		t.Run(file.name, func(t *testing.T) {
			id := server.upload("brain.nii", unpackLensTestFile(t, file.packed))
			document := server.document(id)
			if document.Format != "ultra-lens" || document.Version != 1 || document.Image != "" || len(document.Metadata) != 2 {
				t.Errorf("document = %+v", document)
			}

			// What image.affine[:3] and header.get_zooms() give in Python.
			affine := []float64{-2, 0, 0, 90, 0, 1.5, 0.25, -126, 0, -0.25, 3, -72}
			if file.note == "space:qform" {
				affine = []float64{-2, 0, 0, 90, 0, 1.508987, 0.372767, -126, 0, -0.188302, 2.987230, -72}
			}
			checkLensNumbers(t, "index_to_world", document.Ultra.Space.IndexToWorld[:], affine, 1e-6)
			document.Ultra.Space.IndexToWorld = [12]float64{}
			checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), `{
				"name": "brain.nii",
				"space": {"index_to_world": [0,0,0,0, 0,0,0,0, 0,0,0,0], "unit": "millimeter", "frame": "patient"},
				"channels": [{"window": [5, 60], "slope": 2, "intercept": -10}],
				"time": {"step": 800, "unit": "millisecond"},
				"notes": ["`+file.note+`"]
			}`)

			var group struct {
				Attributes struct {
					OME struct {
						Multiscales []struct {
							Datasets []struct {
								CoordinateTransformations []struct{ Scale []float64 }
							}
						}
					}
				}
			}
			if err := json.Unmarshal([]byte(document.Metadata["zarr.json"]), &group); err != nil {
				t.Fatal(err)
			}
			scale := group.Attributes.OME.Multiscales[0].Datasets[0].CoordinateTransformations[0].Scale
			checkLensNumbers(t, "scale", scale, []float64{800, 1, 3.010398644698074, 1.5206906325745548, 2}, 1e-6)

			checkLensJSON(t, "0/zarr.json", document.Metadata["0/zarr.json"], `{
				"zarr_format": 3, "node_type": "array", "attributes": {},
				"shape": [2, 1, 2, 3, 4],
				"data_type": "int16",
				"chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 2, 3, 4]}},
				"chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
				"codecs": [{"name": "bytes", "configuration": {"endian": "`+file.endian+`"}}],
				"fill_value": 0,
				"dimension_names": ["t", "c", "z", "y", "x"]
			}`)
			for path, text := range document.Metadata {
				if got := server.object(id, document, path); string(got) != text {
					t.Errorf("%s in the store differs from the document", path)
				}
			}

			var order binary.ByteOrder = binary.LittleEndian
			if file.endian == "big" {
				order = binary.BigEndian
			}
			for volume := range 2 {
				chunk := server.object(id, document, fmt.Sprintf("0/c/%d/0/0/0/0", volume))
				if len(chunk) != 2*3*4*2 {
					t.Fatalf("chunk of volume %d has %d bytes", volume, len(chunk))
				}
				for i := range 24 {
					if got := order.Uint16(chunk[2*i:]); int(got) != 24*volume+i {
						t.Fatalf("sample %d of volume %d = %d", i, volume, got)
					}
				}
			}
		})
	}
}

func TestLensNiftiGroupIsOMEZarr(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{2, 2, 2, 2}, samples: make([]byte, 16),
		pixdim: [8]float64{1, 0.5, 0.25, 4, 2}, units: 3 | 8,
	}.write(t, 1))
	checkLensJSON(t, "zarr.json", server.document(id).Metadata["zarr.json"], `{
		"zarr_format": 3, "node_type": "group",
		"attributes": {"ome": {"version": "0.5", "multiscales": [{
			"axes": [
				{"name": "t", "type": "time", "unit": "second"},
				{"name": "c", "type": "channel"},
				{"name": "z", "type": "space", "unit": "micrometer"},
				{"name": "y", "type": "space", "unit": "micrometer"},
				{"name": "x", "type": "space", "unit": "micrometer"}
			],
			"datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2, 1, 4, 0.25, 0.5]}]}]
		}]}}
	}`)

	// Without sizes there is nothing to say about the axes but their names.
	id = server.upload("bare.nii", lensTestNifti{
		datatype: 2, dims: []int64{2, 2, 2, 2}, samples: make([]byte, 16), units: 3 | 8,
	}.write(t, 1))
	checkLensJSON(t, "zarr.json", server.document(id).Metadata["zarr.json"], `{
		"zarr_format": 3, "node_type": "group",
		"attributes": {"ome": {"version": "0.5", "multiscales": [{
			"axes": [
				{"name": "t", "type": "time"}, {"name": "c", "type": "channel"},
				{"name": "z", "type": "space"}, {"name": "y", "type": "space"}, {"name": "x", "type": "space"}
			],
			"datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1, 1, 1]}]}]
		}]}}
	}`)
}

func TestLensNiftiFacts(t *testing.T) {
	nan, infinite := math.NaN(), math.Inf(1)
	sizes := [8]float64{1, 2, 3, 4}
	oblique := [12]float64{0, 0, 4, -72, 2, 0, 0, -90, 0, 3, 0, -126}
	const (
		sizesOnly = `"space": {"index_to_world": [2,0,0,0, 0,3,0,0, 0,0,4,0], "frame": "image"}, "notes": ["space:pixdim"]`
		shifted   = `"space": {"index_to_world": [2,0,0,-90, 0,3,0,-126, 0,0,4,-72], "frame": "patient"}, "notes": ["space:qform"]`
	)
	shift := [3]float64{-90, -126, -72}
	for name, test := range map[string]struct {
		file lensTestNifti
		want string
	}{
		"nothing":                  {lensTestNifti{}, ``},
		"voxel sizes":              {lensTestNifti{pixdim: sizes}, sizesOnly},
		"a size of zero":           {lensTestNifti{pixdim: [8]float64{1, 2, 0, 4}}, ``},
		"a negative size":          {lensTestNifti{pixdim: [8]float64{1, 2, -3, 4}}, ``},
		"a size that is no number": {lensTestNifti{pixdim: [8]float64{1, 2, nan, 4}}, ``},
		"an infinite size":         {lensTestNifti{pixdim: [8]float64{1, 2, infinite, 4}}, ``},
		"meter": {lensTestNifti{pixdim: sizes, units: 1},
			`"space": {"index_to_world": [2,0,0,0, 0,3,0,0, 0,0,4,0], "unit": "meter", "frame": "image"}, "notes": ["space:pixdim"]`},
		"millimeter": {lensTestNifti{pixdim: sizes, units: 2},
			`"space": {"index_to_world": [2,0,0,0, 0,3,0,0, 0,0,4,0], "unit": "millimeter", "frame": "image"}, "notes": ["space:pixdim"]`},
		"micrometer": {lensTestNifti{pixdim: sizes, units: 3},
			`"space": {"index_to_world": [2,0,0,0, 0,3,0,0, 0,0,4,0], "unit": "micrometer", "frame": "image"}, "notes": ["space:pixdim"]`},
		"an unknown unit": {lensTestNifti{pixdim: sizes, units: 7}, sizesOnly},

		"sform before qform": {lensTestNifti{pixdim: sizes, sform: 1, srow: oblique, qform: 1, qshift: shift},
			`"space": {"index_to_world": [0,0,4,-72, 2,0,0,-90, 0,3,0,-126], "frame": "patient"}, "notes": ["space:sform"]`},
		"sform without voxel sizes": {lensTestNifti{sform: 4, srow: oblique},
			`"space": {"index_to_world": [0,0,4,-72, 2,0,0,-90, 0,3,0,-126], "frame": "patient"}, "notes": ["space:sform"]`},
		"sform without its code": {lensTestNifti{pixdim: sizes, srow: oblique}, sizesOnly},
		"empty sform":            {lensTestNifti{pixdim: sizes, sform: 1, qform: 1, qshift: shift}, shifted},
		"flat sform": {lensTestNifti{pixdim: sizes, sform: 1, qform: 1, qshift: shift,
			srow: [12]float64{1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0}}, shifted},
		"sform that is no number": {lensTestNifti{pixdim: sizes, sform: 1, qform: 1, qshift: shift,
			srow: [12]float64{1, 0, 0, nan, 0, 1, 0, 0, 0, 0, 1, 0}}, shifted},

		"qform":                          {lensTestNifti{pixdim: sizes, qform: 1, qshift: shift}, shifted},
		"qform without a direction of z": {lensTestNifti{pixdim: [8]float64{0, 2, 3, 4}, qform: 1, qshift: shift}, shifted},
		"qform with z turned": {lensTestNifti{pixdim: [8]float64{-1, 2, 3, 4}, qform: 1, qshift: shift},
			`"space": {"index_to_world": [2,0,0,-90, 0,3,0,-126, 0,0,-4,-72], "frame": "patient"}, "notes": ["space:qform"]`},
		"qform half a turn about y": {lensTestNifti{pixdim: sizes, qform: 1, qshift: shift, quaternion: [3]float64{0, 1, 0}},
			`"space": {"index_to_world": [-2,0,0,-90, 0,3,0,-126, 0,0,-4,-72], "frame": "patient"}, "notes": ["space:qform"]`},
		"qform a quarter turn about z": {lensTestNifti{pixdim: sizes, qform: 1, qshift: shift, quaternion: [3]float64{0, 0, math.Sqrt2 / 2}},
			`"space": {"index_to_world": [0,-3,0,-90, 2,0,0,-126, 0,0,4,-72], "frame": "patient"}, "notes": ["space:qform"]`},
		"qform without its code":  {lensTestNifti{pixdim: sizes, qshift: shift}, sizesOnly},
		"qform that is no number": {lensTestNifti{pixdim: sizes, qform: 1, qshift: [3]float64{nan, 0, 0}}, sizesOnly},
		// The orientation holds, but a length in millimeters would be a guess.
		"qform without voxel sizes": {lensTestNifti{qform: 1, qshift: shift, units: 2},
			`"space": {"index_to_world": [1,0,0,0, 0,1,0,0, 0,0,1,0], "frame": "patient"}, "notes": ["space:qform"]`},
		"turned qform with a negative size": {lensTestNifti{pixdim: [8]float64{-1, 2, -3, 4}, units: 2, qform: 1, qshift: shift,
			quaternion: [3]float64{0, 0, math.Sqrt2 / 2}},
			`"space": {"index_to_world": [0,-1,0,0, 1,0,0,0, 0,0,-1,0], "frame": "patient"}, "notes": ["space:qform"]`},
		"qform that is no number, without voxel sizes": {lensTestNifti{qform: 1, quaternion: [3]float64{nan, 0, 0}}, ``},

		"scaling":                  {lensTestNifti{slope: 1, intercept: -1024}, `"channels": [{"slope": 1, "intercept": -1024}]`},
		"negative scaling":         {lensTestNifti{slope: -0.5}, `"channels": [{"slope": -0.5, "intercept": 0}]`},
		"slope 0":                  {lensTestNifti{slope: 0, intercept: 7}, ``},
		"slope is no number":       {lensTestNifti{slope: nan, intercept: 7}, ``},
		"infinite slope":           {lensTestNifti{slope: infinite}, ``},
		"intercept is no number":   {lensTestNifti{slope: 2, intercept: nan}, ``},
		"window":                   {lensTestNifti{calMin: -160, calMax: 240}, `"channels": [{"window": [-160, 240]}]`},
		"window with equal ends":   {lensTestNifti{calMin: 5, calMax: 5}, ``},
		"window the wrong way":     {lensTestNifti{calMin: 240, calMax: -160}, ``},
		"window that is no number": {lensTestNifti{calMin: nan, calMax: 240}, ``},
		"infinite window":          {lensTestNifti{calMin: 0, calMax: infinite}, ``},
		"window and scaling": {lensTestNifti{calMin: 0, calMax: 80, slope: 2, intercept: 1},
			`"channels": [{"window": [0, 80], "slope": 2, "intercept": 1}]`},
		"one entry for each channel": {lensTestNifti{dims: []int64{2, 2, 2, 1, 3}, slope: 2, intercept: 1},
			`"channels": [{"slope": 2, "intercept": 1}, {"slope": 2, "intercept": 1}, {"slope": 2, "intercept": 1}]`},

		"labels":        {lensTestNifti{intent: 1002}, `"semantics": "labels"`},
		"other intents": {lensTestNifti{intent: 1007}, ``},

		"seconds":             {lensTestNifti{dims: []int64{2, 2, 2, 3}, pixdim: [8]float64{4: 0.5}, units: 8}, `"time": {"step": 0.5, "unit": "second"}`},
		"milliseconds":        {lensTestNifti{dims: []int64{2, 2, 2, 3}, pixdim: [8]float64{4: 500}, units: 16}, `"time": {"step": 500, "unit": "millisecond"}`},
		"microseconds":        {lensTestNifti{dims: []int64{2, 2, 2, 3}, pixdim: [8]float64{4: 500}, units: 24}, `"time": {"step": 500, "unit": "microsecond"}`},
		"a fourth axis in Hz": {lensTestNifti{dims: []int64{2, 2, 2, 3}, pixdim: [8]float64{4: 500}, units: 32}, ``},
		"time without a unit": {lensTestNifti{dims: []int64{2, 2, 2, 3}, pixdim: [8]float64{4: 500}}, ``},
		"time without a step": {lensTestNifti{dims: []int64{2, 2, 2, 3}, units: 8}, ``},
		"a single time point": {lensTestNifti{dims: []int64{2, 2, 2, 1}, pixdim: [8]float64{4: 500}, units: 8}, ``},
		"time and space units": {lensTestNifti{dims: []int64{2, 2, 2, 3}, pixdim: [8]float64{1, 2, 3, 4, 0.5}, units: 2 | 8},
			`"time": {"step": 0.5, "unit": "second"},
			 "space": {"index_to_world": [2,0,0,0, 0,3,0,0, 0,0,4,0], "unit": "millimeter", "frame": "image"}, "notes": ["space:pixdim"]`},
	} {
		for version := 1; version <= 2; version++ {
			t.Run(fmt.Sprintf("%s in version %d", name, version), func(t *testing.T) {
				test.file.datatype = 4
				if test.file.dims == nil {
					test.file.dims = []int64{2, 2, 2}
				}
				test.file.samples = make([]byte, 2*2*2*3*2)
				volume, err := readNiftiVolume(bytes.NewReader(test.file.write(t, version)))
				if err != nil {
					t.Fatal(err)
				}
				picture, err := volume.picture(nil)
				if err != nil {
					t.Fatal(err)
				}
				if space := picture.facts.Space; space != nil {
					for i, value := range space.IndexToWorld {
						// Single precision and the root of 2 leave small errors.
						space.IndexToWorld[i] = math.Round(value*1e4)/1e4 + 0
					}
				}
				checkLensJSON(t, "facts", lensTestJSON(t, picture.facts), `{`+test.want+`}`)
			})
		}
	}
}

func TestLensNiftiSamplesKeepTheirBytes(t *testing.T) {
	server := newLensTestServer(t)
	for code, want := range map[int]struct {
		name  string
		bytes int
	}{
		2: {"uint8", 1}, 4: {"int16", 2}, 8: {"int32", 4}, 16: {"float32", 4}, 64: {"float64", 8},
		256: {"int8", 1}, 512: {"uint16", 2}, 768: {"uint32", 4}, 1024: {"int64", 8}, 1280: {"uint64", 8},
	} {
		for endian, order := range map[string]binary.ByteOrder{"little": binary.LittleEndian, "big": binary.BigEndian} {
			for version := 1; version <= 2; version++ {
				samples := lensTestSamples(5 * 4 * 3 * want.bytes)
				id := server.upload("scan.nii", lensTestNifti{
					order: order, datatype: code, dims: []int64{5, 4, 3}, samples: samples,
				}.write(t, version))
				document := server.document(id)
				var array struct {
					DataType string `json:"data_type"`
					Codecs   []struct {
						Name          string
						Configuration struct{ Endian string }
					}
				}
				if err := json.Unmarshal([]byte(document.Metadata["0/zarr.json"]), &array); err != nil {
					t.Fatal(err)
				}
				if array.DataType != want.name || len(array.Codecs) != 1 || array.Codecs[0].Name != "bytes" || array.Codecs[0].Configuration.Endian != endian {
					t.Errorf("type %d, %s-endian, is described as %+v", code, endian, array)
				}
				chunk := server.object(id, document, "0/c/0/0/0/0/0")
				if !bytes.Equal(chunk[:len(samples)], samples) || len(bytes.Trim(chunk[len(samples):], "\x00")) != 0 {
					t.Errorf("type %d, %s-endian, version %d: the chunk differs from the file", code, endian, version)
				}
			}
		}
	}
}

func TestLensNiftiChunkShape(t *testing.T) {
	for _, test := range []struct {
		name                 string
		z, y, x, sampleBytes int64
		want                 [3]int64 // planes, rows, columns
	}{
		{"many small planes", 36, 64, 64, 2, [3]int64{32, 64, 64}},
		{"a small volume", 30, 64, 64, 2, [3]int64{30, 64, 64}},
		{"two planes fit, not three", 10, 256, 384, 1, [3]int64{2, 256, 384}},
		{"one plane of a CT", 300, 512, 512, 2, [3]int64{1, 512, 512}},
		{"a plane of 1 MiB", 10, 1024, 1024, 1, [3]int64{1, 1024, 1024}},
		{"one row more than 1 MiB", 10, 1025, 1024, 1, [3]int64{1, 513, 1024}},
		{"512 x 666 float32", 10, 666, 512, 4, [3]int64{1, 333, 512}},
		{"8 MiB", 10, 2048, 2048, 2, [3]int64{1, 256, 2048}},
		// 2 parts of 1049 rows would have 1049000 bytes.
		{"rounding up is too much", 10, 2097, 1000, 1, [3]int64{1, 1048, 1000}},
		{"a row of 1 MiB", 10, 3, 1 << 20, 1, [3]int64{1, 1, 1 << 20}},
		{"a row over 1 MiB", 10, 3, 300_000, 8, [3]int64{1, 1, 131_072}},
	} {
		got := lensVolumeChunk(test.z, test.y, test.x, test.sampleBytes)
		if want := [5]int64{1, 1, test.want[0], test.want[1], test.want[2]}; got != want {
			t.Errorf("%s: chunk = %v, want %v", test.name, got, want)
		}
		size := got[2] * got[3] * got[4] * test.sampleBytes
		if size > 1<<20 || (got[2] > 1 && size > 256<<10) {
			t.Errorf("%s: a chunk has %d bytes", test.name, size)
		}
	}
}

// TestLensNiftiChunksAreTheFile puts all chunks together again, as a Zarr reader does.
func TestLensNiftiChunksAreTheFile(t *testing.T) {
	for name, file := range map[string]lensTestNifti{
		"planes together, time and channels": {datatype: 512, dims: []int64{300, 200, 11, 3, 2}},
		"planes in parts":                    {datatype: 16, dims: []int64{512, 666, 2, 1, 2}},
		"a last part of one row":             {datatype: 2, dims: []int64{1000, 2097, 2}},
		"rows in parts":                      {datatype: 64, dims: []int64{300_000, 2, 1, 2}},
		"one sample":                         {datatype: 2, dims: []int64{1}},
		"samples after an extension":         {datatype: 4, dims: []int64{30, 20, 10}, offset: 4096},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			sampleBytes := lensNiftiTypes[file.datatype].Bytes()
			size := sampleBytes
			for _, n := range file.dims {
				size *= n
			}
			file.samples = lensTestSamples(int(size))
			// NIfTI-1 has no room for sizes over 32767. What follows the samples is ignored.
			id := server.upload("scan.nii", append(file.write(t, 2), "something else"...))
			document := server.document(id)
			var array struct {
				Shape     [5]int64
				ChunkGrid struct {
					Configuration struct {
						ChunkShape [5]int64 `json:"chunk_shape"`
					}
				} `json:"chunk_grid"`
			}
			if err := json.Unmarshal([]byte(document.Metadata["0/zarr.json"]), &array); err != nil {
				t.Fatal(err)
			}
			shape, chunkShape := array.Shape, array.ChunkGrid.Configuration.ChunkShape
			assembled := make([]byte, size)
			chunks := 0
			for index := range lensTestIndices(shape, chunkShape) {
				chunk := server.object(id, document, fmt.Sprintf(
					"0/c/%d/%d/%d/%d/%d", index[0], index[1], index[2], index[3], index[4]))
				copyLensTestChunk(t, assembled, chunk, index, shape, chunkShape, sampleBytes)
				chunks++
			}
			if !bytes.Equal(assembled, file.samples) {
				t.Errorf("%d chunks of %v do not give the samples of the file", chunks, chunkShape)
			}
		})
	}
}

// lensTestIndices runs over all chunks of an array.
func lensTestIndices(shape, chunk [5]int64) func(yield func([5]int64) bool) {
	return func(yield func([5]int64) bool) {
		var index [5]int64
		for {
			if !yield(index) {
				return
			}
			axis := 4
			for ; axis >= 0; axis-- {
				index[axis]++
				if index[axis]*chunk[axis] < shape[axis] {
					break
				}
				index[axis] = 0
			}
			if axis < 0 {
				return
			}
		}
	}
}

// copyLensTestChunk puts the rows of a chunk to their place in the array, in which t runs
// faster than c. Samples beyond the ends of the array must be zero.
func copyLensTestChunk(
	t *testing.T, array, chunk []byte, index, shape, chunkShape [5]int64, sampleBytes int64,
) {
	t.Helper()
	rowBytes := chunkShape[4] * sampleBytes
	if want := chunkShape[0] * chunkShape[1] * chunkShape[2] * chunkShape[3] * rowBytes; int64(len(chunk)) != want {
		t.Fatalf("chunk %v has %d bytes, want %d", index, len(chunk), want)
	}
	x := index[4] * chunkShape[4]
	columns := min(chunkShape[4], shape[4]-x)
	for plane := range chunkShape[0] * chunkShape[1] * chunkShape[2] {
		time := index[0]*chunkShape[0] + plane/(chunkShape[1]*chunkShape[2])
		channel := index[1]*chunkShape[1] + plane/chunkShape[2]%chunkShape[1]
		z := index[2]*chunkShape[2] + plane%chunkShape[2]
		for line := range chunkShape[3] {
			row := chunk[(plane*chunkShape[3]+line)*rowBytes:][:rowBytes]
			y := index[3]*chunkShape[3] + line
			inside := int64(0)
			if time < shape[0] && channel < shape[1] && z < shape[2] && y < shape[3] {
				inside = columns * sampleBytes
				volume := time + shape[0]*channel
				copy(array[(x+shape[4]*(y+shape[3]*(z+shape[2]*volume)))*sampleBytes:], row[:inside])
			}
			if len(bytes.Trim(row[inside:], "\x00")) != 0 {
				t.Fatalf("chunk %v is not zero beyond the array", index)
			}
		}
	}
}

func TestLensNiftiReachesTheEndOfALargeFile(t *testing.T) {
	server := newLensTestServer(t)
	file := lensTestNifti{datatype: 2, dims: []int64{1024, 1024, 512, 9}}
	id := server.upload("long.nii", file.write(t, 1))
	// The file grows to 4.5 GiB without taking the place on the disk.
	const size = 352 + 9*512<<20
	stored, err := os.OpenFile(server.stored(id), os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer stored.Close()
	if _, err := stored.WriteAt([]byte("end"), size-3); err != nil {
		t.Fatal(err)
	}
	server.accept(id)
	document := server.document(id)
	chunk := server.object(id, document, "0/c/8/0/511/0/0")
	if len(chunk) != 1<<20 || string(chunk[1<<20-3:]) != "end" {
		t.Errorf("the last chunk ends with %q", chunk[max(0, len(chunk)-3):])
	}
	if got := server.get(id, document.Store+"0/c/8/0/511/0/0", "Range: bytes=-3").Body.String(); got != "end" {
		t.Errorf("the end of the last chunk = %q", got)
	}
}

func TestLensNiftiHasAllItsChunks(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{4, 4, 4, 2}, samples: lensTestSamples(128),
	}.write(t, 1))
	document := server.document(id)
	for _, path := range []string{
		"0/c/2/0/0/0/0", "0/c/0/1/0/0/0", "0/c/0/0/1/0/0", "0/c/0/0/0/1/0", "0/c/0/0/0/0/1",
		"0/c/9223372036854775807/0/0/0/0", "0/c/9223372036854775808/0/0/0/0", "0/c/-1/0/0/0/0", "0/c/00/0/0/0/0",
		"0/c/+0/0/0/0/0", "0/c/0/0/0/0", "0/c/0/0/0/0/0/0", "0/c/0.0.0.0.0", "0/0/0/0/0/0", "0/c", "0", "1/zarr.json",
		"0/.zarray", ".zattrs", ".ultra/tree-manifest.json",
	} {
		answer := server.get(id, document.Store+path)
		if answer.Code != http.StatusNotFound || answer.Header().Get("X-Ultra-Lens") != "" {
			t.Errorf("%s = %d %q, want a plain 404", path, answer.Code, answer.Header().Get("X-Ultra-Lens"))
		}
	}
	if got := server.get(id, "lens?image=0").Code; got != http.StatusNotFound {
		t.Errorf("another picture in a NIfTI file = %d, want 404", got)
	}
}

func TestLensNiftiRefusals(t *testing.T) {
	const (
		format     = `415 {"error":"lens_unsupported","reason":"format"}`
		dataType   = `415 {"error":"lens_unsupported","reason":"data_type"}`
		noCoarse   = `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`
		badHeader  = `422 {"error":"lens_unreadable","reason":"header"}`
		truncated  = `422 {"error":"lens_unreadable","reason":"truncated"}`
		eightBytes = "\x00\x01\x02\x03\x04\x05\x06\x07"
	)
	valid := lensTestNifti{datatype: 2, dims: []int64{2, 2, 2}, samples: []byte(eightBytes)}
	with := func(change func(*lensTestNifti)) lensTestNifti {
		file := valid
		change(&file)
		return file
	}
	files := map[string]struct {
		file lensTestNifti
		want string
	}{
		"six dimensions":              {with(func(f *lensTestNifti) { f.dims = []int64{2, 1, 1, 1, 1, 2} }), format},
		"seven dimensions":            {with(func(f *lensTestNifti) { f.dims = []int64{2, 1, 1, 1, 1, 1, 2} }), format},
		"matrix of CIFTI":             {with(func(f *lensTestNifti) { f.intent = 3006 }), format},
		"complex numbers":             {with(func(f *lensTestNifti) { f.datatype = 32 }), dataType},
		"colours":                     {with(func(f *lensTestNifti) { f.datatype = 128 }), dataType},
		"128 bits":                    {with(func(f *lensTestNifti) { f.datatype = 1536 }), dataType},
		"single bits":                 {with(func(f *lensTestNifti) { f.datatype = 1 }), dataType},
		"no type":                     {with(func(f *lensTestNifti) { f.datatype = 0 }), dataType},
		"another magic":               {with(func(f *lensTestNifti) { f.magic = "abc" }), badHeader},
		"no dimensions":               {with(func(f *lensTestNifti) { f.dims = nil }), badHeader},
		"an empty x axis":             {with(func(f *lensTestNifti) { f.dims = []int64{0, 2, 2} }), badHeader},
		"a negative x axis":           {with(func(f *lensTestNifti) { f.dims = []int64{-2, 2, 2} }), badHeader},
		"a missing byte":              {with(func(f *lensTestNifti) { f.samples = f.samples[1:] }), truncated},
		"no samples":                  {with(func(f *lensTestNifti) { f.samples = nil }), truncated},
		"samples start after the end": {with(func(f *lensTestNifti) { f.offset = 1 << 40 }), truncated},
	}
	for name, test := range files {
		for version := 1; version <= 2; version++ {
			t.Run(fmt.Sprintf("%s in version %d", name, version), func(t *testing.T) {
				server := newLensTestServer(t)
				checkLensRefusal(t, server, server.upload("scan.nii", test.file.write(t, version)), test.want)
			})
		}
	}

	version1, version2 := valid.write(t, 1), valid.write(t, 2)
	changed := func(raw []byte, at int, bytes string) []byte {
		raw = append([]byte(nil), raw...)
		copy(raw[at:], bytes)
		return raw
	}
	sizes := func(dims ...int64) []byte {
		return lensTestNifti{datatype: 2, dims: dims, samples: make([]byte, 4096)}.write(t, 2)
	}
	for name, test := range map[string]struct {
		raw  []byte
		want string
	}{
		"nothing":                       {nil, badHeader},
		"a text":                        {[]byte(strings.Repeat("no picture ", 100)), badHeader},
		"half a header 1":               {version1[:200], badHeader},
		"half a header 2":               {version2[:400], badHeader},
		"header size of version 2 only": {changed(version1, 0, "\x1c\x02\x00\x00"), badHeader},
		"eight dimensions":              {changed(version1, 40, "\x08\x00"), badHeader},
		"negative dimensions":           {changed(version1, 40, "\xff\xff"), badHeader},
		"samples in another file 1":     {changed(version1, 344, "ni1\x00"), format},
		"samples in another file 2":     {changed(version2, 4, "ni2\x00"), format},
		"magic of the other version":    {changed(version1, 344, "n+2\x00"), badHeader},
		"offset that is no number":      {changed(version1, 108, "\x00\x00\xc0\x7f"), truncated},
		"infinite offset":               {changed(version1, 108, "\x00\x00\x80\x7f"), truncated},
		"largest offset":                {changed(version2, 168, "\xff\xff\xff\xff\xff\xff\xff\x7f"), truncated},
		// The product of these sizes is 21 in 64 bits.
		"a product that overflows":       {sizes(252871, 1179713, 61836419), truncated},
		"a product that overflows to 0":  {sizes(1<<32, 1<<32, 1), truncated},
		"time points that overflow":      {sizes(1, 1, 1, 1<<40, 1<<40), truncated},
		"a row of the largest size":      {sizes(math.MaxInt64), truncated},
		"a plane of nearly the largest":  {sizes(math.MaxInt64/2, 2), truncated},
		"the largest size with no space": {sizes(math.MaxInt64 - 543), truncated},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.upload("scan.nii", []byte("placeholder"))
			server.writeFile(server.stored(id), test.raw)
			server.accept(id)
			checkLensRefusal(t, server, id, test.want)
		})
	}

	t.Run("offsets before the end of the header", func(t *testing.T) {
		server := newLensTestServer(t)
		for _, raw := range [][]byte{
			changed(version1, 108, "\x00\x00\x00\xc3"),                 // -128
			changed(version1, 108, "\x00\x00\x80\x43"),                 // 256
			changed(version2, 168, "\xff\xff\xff\xff\xff\xff\xff\xff"), // -1
		} {
			id := server.upload("scan.nii", raw)
			if got := server.object(id, server.document(id), "0/c/0/0/0/0/0")[:8]; string(got) != eightBytes {
				t.Errorf("samples = %q, want those after the header", got)
			}
		}
	})

	t.Run("a volume over 4 GiB", func(t *testing.T) {
		server := newLensTestServer(t)
		for planes, want := range map[int64]string{4096: "", 4097: noCoarse} {
			id := server.upload("large.nii", lensTestNifti{datatype: 2, dims: []int64{1024, 1024, planes}}.write(t, 1))
			if err := os.Truncate(server.stored(id), 352+planes<<20); err != nil {
				t.Fatal(err)
			}
			server.accept(id)
			if want != "" {
				checkLensRefusal(t, server, id, want)
				continue
			}
			server.document(id)
		}
	})
}

// checkLensRefusal expects that neither the document nor the store shows the file. To somebody who
// knows an address of the store, a file that is damaged is something else than one that is not shown.
func checkLensRefusal(t *testing.T, server *lensTestServer, id, want string) {
	t.Helper()
	if got := server.answer(id, "lens"); got != want {
		t.Errorf("document = %s, want %s", got, want)
	}
	authorization := uploadedResourceRecordForTest(t, server.memory, id)
	address := lensContent(authorization.SHA256)
	for _, path := range []string{"zarr.json", "0/c/0/0/0/0/0"} {
		answer := server.get(id, "lens/store/"+address+"/"+path)
		status, state := http.StatusNotFound, "superseded"
		if strings.HasPrefix(want, "422") {
			status, state = http.StatusUnprocessableEntity, ""
		}
		if got := answer.Header().Get("X-Ultra-Lens"); answer.Code != status || got != state {
			t.Errorf("%s of a file that is not shown = %d %q, want %d %q", path, answer.Code, got, status, state)
		}
	}
}

func unpackLensTestFile(t *testing.T, packed string) []byte {
	t.Helper()
	reader, err := gzip.NewReader(base64.NewDecoder(base64.StdEncoding, strings.NewReader(packed)))
	if err != nil {
		t.Fatal(err)
	}
	content, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	return content
}

func lensTestJSON(t *testing.T, value any) string {
	t.Helper()
	text, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return string(text)
}

func checkLensJSON(t *testing.T, what, got, want string) {
	t.Helper()
	var gotValue, wantValue any
	if err := json.Unmarshal([]byte(got), &gotValue); err != nil {
		t.Fatalf("%s: %v in %s", what, err, got)
	}
	if err := json.Unmarshal([]byte(want), &wantValue); err != nil {
		t.Fatalf("the expected %s: %v in %s", what, err, want)
	}
	if !reflect.DeepEqual(gotValue, wantValue) {
		t.Errorf("%s =\n%s\nwant\n%s", what, got, want)
	}
}

func checkLensNumbers(t *testing.T, what string, got, want []float64, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s = %v, want %v", what, got, want)
	}
	for i := range want {
		if !(math.Abs(got[i]-want[i]) <= tolerance) {
			t.Errorf("%s = %v, want %v", what, got, want)
			return
		}
	}
}

// lensTestReads counts how often and how much is read.
type lensTestReads struct{ times, bytes int }

func (reads *lensTestReads) ReadAt(into []byte, _ int64) (int, error) {
	reads.times++
	reads.bytes += len(into)
	return len(into), nil
}

// To read a little more is faster than to ask the disk for every row.
func TestLensReadsAVolumeInFewPieces(t *testing.T) {
	const short, long, most = lensShortRow, 2 * lensShortRow, lensBandBytes / lensShortRow
	for _, test := range []struct {
		shape, size [3]int64 // z y x
		want        lensTestReads
	}{
		{[3]int64{2, 9, short}, [3]int64{2, 8, short}, lensTestReads{2, 2 * 8 * short}},
		// Of long rows a quarter has to be wanted.
		{[3]int64{1, 8, long}, [3]int64{1, 8, long / 4}, lensTestReads{1, 7*long + long/4}},
		{[3]int64{1, 8, long}, [3]int64{1, 8, long/4 - 1}, lensTestReads{8, 8 * (long/4 - 1)}},
		// A slice across the rows has one sample of each.
		{[3]int64{2, 8, short}, [3]int64{2, 8, 1}, lensTestReads{2, 2 * (7*short + 1)}},
		{[3]int64{1, 8, short + 1}, [3]int64{1, 8, 1}, lensTestReads{8, 8}},
		// Planes can be as short.
		{[3]int64{8, 2, short / 2}, [3]int64{8, 2, 1}, lensTestReads{1, 7*short + short/2 + 1}},
		{[3]int64{8, 2, short / 2}, [3]int64{8, 1, short / 2}, lensTestReads{1, 7*short + short/2}},
		{[3]int64{8, 2, short / 2}, [3]int64{8, 2, short / 2}, lensTestReads{1, 8 * short}},
		// No more than lensBandBytes is read at once.
		{[3]int64{1, 2*most + 1, short}, [3]int64{1, 2*most + 1, 1}, lensTestReads{3, 2*((most-1)*short+1) + 1}},
		{[3]int64{1, most + 1, long}, [3]int64{1, most + 1, long / 2}, lensTestReads{3, (most-2)*long + 3*long/2}},
		{[3]int64{2*most + 1, 1, short}, [3]int64{2*most + 1, 1, 1}, lensTestReads{3, 2*((most-1)*short+1) + 1}},
	} {
		var reads lensTestReads
		shape, size := test.shape, [5]int64{1, 1, test.size[0], test.size[1], test.size[2]}
		volume := lensVolume{number: samples.Uint8, shape: [5]int64{1, 1, shape[0], shape[1], shape[2]}}
		if err := volume.read(&reads, [5]int64{}, size, make([]byte, lensBoxSize(size))); err != nil {
			t.Fatal(err)
		}
		if reads != test.want {
			t.Errorf("%v of %v: %+v, want %+v", test.size, test.shape, reads, test.want)
		}
	}
}
