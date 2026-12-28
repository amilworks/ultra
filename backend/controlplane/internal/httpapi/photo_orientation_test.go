package httpapi

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"strings"
	"testing"
)

// EXIF says at which side of the scene the first row and the first column of a photo are.
var photoSides = [...]struct{ row, column string }{
	1: {"top", "left"}, 2: {"top", "right"}, 3: {"bottom", "right"}, 4: {"bottom", "left"},
	5: {"left", "top"}, 6: {"right", "top"}, 7: {"right", "bottom"}, 8: {"left", "bottom"},
}

// photoOf stores a scene as a camera does that is held in one of the eight ways.
func photoOf(t *testing.T, scene image.Image, orientation int) []byte {
	t.Helper()
	size, sides := scene.Bounds().Size(), photoSides[orientation]
	stored := image.NewRGBA(image.Rect(0, 0, size.X, size.Y))
	if orientation >= 5 {
		stored = image.NewRGBA(image.Rect(0, 0, size.Y, size.X))
	}
	for row := range stored.Bounds().Dy() {
		for column := range stored.Bounds().Dx() {
			at := map[string]int{sides.row: row, sides.column: column}
			x, fromLeft := at["left"]
			if !fromLeft {
				x = size.X - 1 - at["right"]
			}
			y, fromTop := at["top"]
			if !fromTop {
				y = size.Y - 1 - at["bottom"]
			}
			stored.Set(column, row, scene.At(x, y))
		}
	}
	var file bytes.Buffer
	if err := jpeg.Encode(&file, stored, &jpeg.Options{Quality: 100}); err != nil {
		t.Fatal(err)
	}
	exif := []byte("Exif\x00\x00MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00")
	exif[25] = byte(orientation)
	segment := binary.BigEndian.AppendUint16([]byte{0xff, 0xe1}, uint16(len(exif)+2))
	return bytes.Join([][]byte{file.Bytes()[:2], segment, exif, file.Bytes()[2:]}, nil)
}

func TestAPhotoIsShownAsItWasTaken(t *testing.T) {
	t.Parallel()
	control := newImagingTest(t, "", "")
	corners := map[image.Point]color.RGBA{
		{X: 0, Y: 0}: {R: 200, A: 255}, {X: 1, Y: 0}: {G: 200, A: 255},
		{X: 0, Y: 1}: {B: 200, A: 255}, {X: 1, Y: 1}: {R: 200, G: 200, B: 200, A: 255},
	}
	alike := func(a, b uint8) bool { return max(a, b)-min(a, b) < 6 }
	for taken, thumbnail := range map[image.Point]image.Point{{X: 48, Y: 32}: {X: 48, Y: 32}, {X: 1200, Y: 800}: {X: 512, Y: 341}} {
		scene := image.NewRGBA(image.Rectangle{Max: taken})
		for y := range taken.Y {
			for x := range taken.X {
				scene.SetRGBA(x, y, corners[image.Pt(2*x/taken.X, 2*y/taken.Y)])
			}
		}
		for orientation := 1; orientation <= 8; orientation++ {
			fileID := uploadNamedFileForProxyTest(t, control.router, "photo.jpg", photoOf(t, scene, orientation))
			for route, want := range map[string]image.Point{
				"/v2/resources/" + fileID + "/thumbnail":              thumbnail,
				"/v2/uploads/" + fileID + "/display?channels=0,1,2":   taken,
				"/v2/uploads/" + fileID + "/display?negative=true":    taken,
				"/v2/uploads/" + fileID + "/preview?enhancement=auto": taken,
			} {
				answer := getAsOwner(t, control.router, route, nil)
				seen, err := png.Decode(bytes.NewReader(answer.Body.Bytes()))
				if err != nil {
					t.Fatalf("%s: status = %d, %v", route, answer.Code, err)
				}
				if got := seen.Bounds().Size(); got != want {
					t.Errorf("%v held in way %d, %s: size = %v, want %v", taken, orientation, route, got, want)
					continue
				}
				for corner, want := range corners {
					size := seen.Bounds().Size()
					got := color.RGBAModel.Convert(seen.At((1+2*corner.X)*size.X/4, (1+2*corner.Y)*size.Y/4)).(color.RGBA)
					if strings.Contains(route, "negative") {
						got = color.RGBA{R: 255 - got.R, G: 255 - got.G, B: 255 - got.B, A: got.A}
					}
					if !alike(got.R, want.R) || !alike(got.G, want.G) || !alike(got.B, want.B) || got.A != want.A {
						t.Errorf("%v held in way %d, %s: corner %v = %v, want %v", taken, orientation, route, corner, got, want)
					}
				}
			}
		}
	}
}
