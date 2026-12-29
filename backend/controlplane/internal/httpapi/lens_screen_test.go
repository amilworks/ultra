package httpapi

import (
	"strings"
	"testing"
)

// lensTestDirections are the 48 ways in which the axes of a volume can run through a patient. Each
// matrix is a little oblique, as scans are. The name says for each axis to which side it runs.
func lensTestDirections(yield func(name string, affine [12]float64) bool) {
	const ends = "RLAPSI"
	for _, world := range [][3]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}} {
		for signs := range 8 {
			affine, name := [12]float64{}, ""
			for axis, row := range world {
				isFalling := signs >> axis & 1
				name += ends[2*row+isFalling : 2*row+isFalling+1]
				for other := range 3 {
					affine[4*other+axis] = 0.1 * float64(1+axis+other)
				}
				affine[4*row+axis] = 2 - 4*float64(isFalling)
			}
			if !yield(name, affine) {
				return
			}
		}
	}
}

// Whoever goes to the right or up in a slice has to come to certain sides of the patient, whichever way the
// samples run.
func TestASliceIsLaidOutAsTheEngineDoesIt(t *testing.T) {
	opposite := func(end byte) byte { return "LRPAIS"[strings.IndexByte("RLAPSI", end)] }
	// The sides that are on the right and at the top of a slice across an axis.
	sides := map[byte]string{'S': "RA", 'I': "RA", 'A': "RS", 'P': "RS", 'R': "AS", 'L': "AS"}
	stored := [3]lensScreen{
		{lensScreenAxis{axis: 1}, lensScreenAxis{axis: 2}},
		{lensScreenAxis{axis: 0}, lensScreenAxis{axis: 2}},
		{lensScreenAxis{axis: 0}, lensScreenAxis{axis: 1}},
	}
	count := 0
	for name, affine := range lensTestDirections {
		count++
		patient := &lensSpace{IndexToWorld: affine, Frame: "patient"}
		for across := range 3 {
			want := sides[name[across]]
			for convention, want := range map[lensConvention]string{
				lensNeurological: want, lensRadiological: string(opposite(want[0])) + want[1:],
			} {
				screen := patient.onScreen(across, convention)
				// Without a mirror, the samples run to the right and down.
				right, up := name[screen.right.axis], opposite(name[screen.down.axis])
				if screen.right.isMirrored {
					right = opposite(right)
				}
				if screen.down.isMirrored {
					up = opposite(up)
				}
				if got := string([]byte{right, up}); got != want {
					t.Errorf("%s across %d, %s: %s, want %s", name, across, convention, got, want)
				}
			}
			for what, got := range map[string]lensScreen{
				"as stored":    patient.onScreen(across, lensAsStored),
				"no patient":   (&lensSpace{IndexToWorld: affine, Frame: "image"}).onScreen(across, lensNeurological),
				"nothing said": (*lensSpace)(nil).onScreen(across, lensNeurological),
			} {
				if got != stored[across] {
					t.Errorf("%s across %d, %s: %+v, want %+v", name, across, what, got, stored[across])
				}
			}
		}
	}
	if count != 48 {
		t.Fatalf("%d ways", count)
	}
}

func TestTheFirstSliceIsTheOneTheViewerOpens(t *testing.T) {
	across := func(space *lensSpace, size [3]int64, steps [3]float64) int {
		picture := &lensPicture{
			grids:   []lensGrid{{shape: [5]int64{1, 1, size[2], size[1], size[0]}}},
			spacing: steps, facts: lensFacts{Space: space},
		}
		return picture.firstAxis()
	}
	// The axes run to the right, to the front and to the head.
	patient := &lensSpace{IndexToWorld: [12]float64{0: 1, 5: 1, 10: 1}, Frame: "patient"}
	image := &lensSpace{IndexToWorld: [12]float64{0: 1, 5: 1, 10: 1}, Frame: "image"}
	whole, alike := [3]int64{9, 9, 9}, [3]float64{1, 1, 1}
	for what, test := range map[string]struct {
		space *lensSpace
		size  [3]int64
		steps [3]float64
		want  int
	}{
		"alike":                        {patient, whole, alike, 2},
		"thick along x":                {patient, whole, [3]float64{5, 1, 1}, 0},
		"thick along y":                {patient, whole, [3]float64{1, 5, 1}, 1},
		"thick along z":                {patient, whole, [3]float64{1, 1, 5}, 2},
		"thick enough":                 {patient, whole, [3]float64{1.2, 1, 1}, 0},
		"not thick enough":             {patient, whole, [3]float64{1.19, 1, 1}, 2},
		"thicker than only one other":  {patient, whole, [3]float64{5, 5, 1}, 2},
		"thick, but no patient":        {image, whole, [3]float64{5, 1, 1}, 2},
		"thick, but nothing is said":   {nil, whole, [3]float64{5, 1, 1}, 2},
		"flat along x":                 {patient, [3]int64{1, 9, 9}, alike, 0},
		"flat along y, thick along x":  {patient, [3]int64{9, 1, 9}, [3]float64{5, 1, 1}, 1},
		"flat along x, and no patient": {nil, [3]int64{1, 9, 9}, alike, 0},
		"flat along x and z":           {patient, [3]int64{1, 9, 1}, alike, 2},
	} {
		if got := across(test.space, test.size, test.steps); got != test.want {
			t.Errorf("%s: across %d, want %d", what, got, test.want)
		}
	}
	for name, affine := range lensTestDirections {
		want := strings.IndexAny(name, "SI") // Axial
		if got := across(&lensSpace{IndexToWorld: affine, Frame: "patient"}, whole, alike); got != want {
			t.Errorf("%s: across %d, want %d", name, got, want)
		}
	}
}
