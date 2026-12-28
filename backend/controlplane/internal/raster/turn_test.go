package raster

import (
	"bytes"
	"testing"
)

func TestEverySampleIsSeenInItsPlace(t *testing.T) {
	// Two planes of
	//	1 2 3
	//	4 5 6
	for orientation, want := range map[int][]byte{
		1: {1, 2, 3, 4, 5, 6},
		2: {3, 2, 1, 6, 5, 4},
		3: {6, 5, 4, 3, 2, 1},
		4: {4, 5, 6, 1, 2, 3},
		5: {1, 4, 2, 5, 3, 6},
		6: {4, 1, 5, 2, 6, 3},
		7: {6, 3, 5, 2, 4, 1},
		8: {3, 6, 2, 5, 1, 4},
	} {
		planes := []byte{1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16}
		turn(planes, nil, 3, 2, 1, orientation)
		for i, number := range want {
			if planes[i] != number || planes[6+i] != number+10 {
				t.Errorf("orientation %d: got %v, want %v twice", orientation, planes, want)
				break
			}
		}
	}
}

func TestWideAndHighPicturesAreTurnedWhole(t *testing.T) {
	for _, size := range [][2]int{{1, 1}, {63, 2}, {64, 3}, {65, 2}, {200, 5}, {5, 200}} {
		width, height := size[0], size[1]
		stored := make([]byte, width*height)
		for i := range stored {
			stored[i] = byte(i % 251)
		}
		// A quarter turn to the right, and the three others by repeating it.
		turned := bytes.Clone(stored)
		for quarter, orientation := range []int{6, 3, 8} {
			turned = quarterTurn(turned, []int{width, height}[quarter%2], []int{height, width}[quarter%2])
			got := bytes.Clone(stored)
			// What the decoder leaves is often larger, and full of other numbers.
			turn(got, bytes.Repeat([]byte{99}, width*height+quarter), width, height, 1, orientation)
			if !bytes.Equal(got, turned) {
				t.Errorf("%d x %d, orientation %d is not %d quarter turns", width, height, orientation, quarter+1)
			}
			got = bytes.Clone(stored)
			if Turn(got, width, height, 1, quarter+1); !bytes.Equal(got, turned) {
				t.Errorf("%d x %d is not turned %d times", width, height, quarter+1)
			}
		}
	}
}

// quarterTurn reads every column from the bottom up as a row.
func quarterTurn(plane []byte, width, height int) (turned []byte) {
	for x := range width {
		for y := height - 1; y >= 0; y-- {
			turned = append(turned, plane[y*width+x])
		}
	}
	return turned
}
