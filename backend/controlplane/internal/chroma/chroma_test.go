package chroma

import (
	"image"
	"slices"
	"testing"
)

// spread returns the rows of a component whose rows are stored one after the other.
func spread(coarse []byte, stride, width, height int, ratio image.YCbCrSubsampleRatio) (rows [][]byte) {
	picture := &image.YCbCr{
		Cb: coarse, Cr: coarse, CStride: stride, SubsampleRatio: ratio, Rect: image.Rect(0, 0, width, height),
	}
	_, component := Components(picture)
	for y := range height {
		rows = append(rows, make([]byte, width))
		component.Row(y, rows[y])
	}
	return rows
}

func TestCoarseColoursAreSpreadLikeLibjpegDoes(t *testing.T) {
	coarse := []byte{0, 100, 200, 99, 40, 60, 80, 99} // two rows of three. What comes behind is 99
	for name, test := range map[string]struct {
		width, height int
		ratio         image.YCbCrSubsampleRatio
		want          [][]byte
	}{
		// Each value is mixed with the closer neighbour, at three to one.
		"along x": {6, 2, image.YCbCrSubsampleRatio422, [][]byte{
			{0, 25, 75, 125, 175, 200}, {40, 45, 55, 65, 75, 80},
		}},
		"along y": {3, 4, image.YCbCrSubsampleRatio440, [][]byte{
			{0, 100, 200}, {10, 90, 170}, {30, 70, 110}, {40, 60, 80},
		}},
		"along both": {6, 4, image.YCbCrSubsampleRatio420, [][]byte{
			{0, 25, 75, 125, 175, 200}, {10, 30, 70, 110, 150, 170}, {30, 40, 60, 80, 100, 110}, {40, 45, 55, 65, 75, 80},
		}},
		"of a picture with an odd size": {5, 3, image.YCbCrSubsampleRatio420, [][]byte{
			{0, 25, 75, 125, 175}, {10, 30, 70, 110, 150}, {30, 40, 60, 80, 100},
		}},
		// Only the first two columns count here, and so few are not mixed.
		"of a narrow picture": {4, 1, image.YCbCrSubsampleRatio422, [][]byte{{0, 0, 100, 100}}},
		"by four and two": {12, 3, image.YCbCrSubsampleRatio410, [][]byte{
			{0, 0, 0, 0, 100, 100, 100, 100, 200, 200, 200, 200}, {0, 0, 0, 0, 100, 100, 100, 100, 200, 200, 200, 200},
			{40, 40, 40, 40, 60, 60, 60, 60, 80, 80, 80, 80},
		}},
		"by four":    {12, 1, image.YCbCrSubsampleRatio411, [][]byte{{0, 0, 0, 0, 100, 100, 100, 100, 200, 200, 200, 200}}},
		"not at all": {4, 2, image.YCbCrSubsampleRatio444, [][]byte{{0, 100, 200, 99}, {40, 60, 80, 99}}},
	} {
		if got := spread(coarse, 4, test.width, test.height, test.ratio); !slices.EqualFunc(got, test.want, slices.Equal) {
			t.Errorf("%s: got %v, want %v", name, got, test.want)
		}
	}
}

func TestHalvesAreRoundedLikeLibjpegDoes(t *testing.T) {
	for name, test := range map[string]struct {
		coarse        []byte // rows of three
		width, height int
		ratio         image.YCbCrSubsampleRatio
		want          [][]byte
	}{
		// The first half of a value is (3 a + b + 1) / 4, and the second one (3 a + b + 2) / 4.
		"along x": {[]byte{0, 2, 0}, 6, 1, image.YCbCrSubsampleRatio422, [][]byte{{0, 1, 1, 2, 0, 0}}},
		"along y": {[]byte{0, 0, 0, 2, 2, 2, 0, 0, 0}, 3, 6, image.YCbCrSubsampleRatio440, [][]byte{
			{0, 0, 0}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0},
		}},
		// Here a and b are sums of two rows, and it is (3 a + b + 8) / 16 and (3 a + b + 7) / 16.
		"along both": {[]byte{0, 0, 0, 2, 2, 2, 0, 0, 0}, 6, 6, image.YCbCrSubsampleRatio420, [][]byte{
			{0, 0, 0, 0, 0, 0}, {1, 0, 1, 0, 1, 0}, {2, 1, 2, 1, 2, 1}, {2, 1, 2, 1, 2, 1}, {1, 0, 1, 0, 1, 0}, {0, 0, 0, 0, 0, 0},
		}},
		"along both, just below a half": {[]byte{0, 0, 0, 1, 2, 2}, 6, 4, image.YCbCrSubsampleRatio420, [][]byte{
			{0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0}, {1, 1, 1, 1, 2, 1}, {1, 1, 2, 2, 2, 2},
		}},
	} {
		if got := spread(test.coarse, 3, test.width, test.height, test.ratio); !slices.EqualFunc(got, test.want, slices.Equal) {
			t.Errorf("%s: got %v, want %v", name, got, test.want)
		}
	}
}

func TestBrightnessAndColoursBecomeRedGreenAndBlue(t *testing.T) {
	for pixel, want := range map[[3]byte][3]byte{
		{128, 128, 128}: {128, 128, 128}, {76, 85, 255}: {254, 0, 0}, {150, 44, 21}: {0, 255, 1},
		{29, 255, 107}: {0, 0, 254}, {255, 255, 255}: {255, 121, 255}, {0, 0, 0}: {0, 135, 0},
	} {
		if r, g, b := ToRGB(pixel[0], pixel[1], pixel[2]); [3]byte{r, g, b} != want {
			t.Errorf("%v becomes %v, want %v", pixel, [3]byte{r, g, b}, want)
		}
	}
}
