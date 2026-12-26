package microscope

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// fixtures are files that other packages test with, and that no library writes: only the programs of the
// microscopes do. So they are made here, and testdata/make.py checks that other readers find in them what
// this package does. The samples are numbered as in the other files there.
func fixtures() map[string][]byte {
	const width, height = 7, 5
	recorded := recording{
		attributes: map[string]any{
			"uiWidth": uint32(width), "uiHeight": uint32(height), "uiWidthBytes": uint32(width*4 + 6), "uiComp": uint32(2),
			"uiBpcInMemory": uint32(16), "uiBpcSignificant": uint32(16),
		},
		picture: []item{{"bCalibrated", true}, {"dCalibration", 0.65}, {"sPicturePlanes", []item{
			{"uiCount", uint32(2)}, {"uiCompCount", uint32(2)}, {"sPlaneNew", []item{
				{"a0", nd2Plane("DAPI", 0xff8000)}, {"a1", nd2Plane("GFP", 0x00ff00)},
			}},
		}}},
		experiment: loop(2, append(positions("A1", "B2"), item{"bUseZ", false}),
			loop(4, []item{count(3), {"dZStep", 1.5}, {"dZLow", 0.0}, {"dZHigh", 3.0}})),
		frames: map[int][]byte{},
	}
	for number := range int64(6) {
		position, slice := number/3, number%3
		var frame []byte
		for y := range int64(height) {
			for x := range int64(width) {
				for channel := range int64(2) {
					frame = add(frame, uint16(varied(samples.Uint16, position, channel, slice, y, x)))
				}
			}
			frame = add(frame, "behind") // which belongs to no sample
		}
		recorded.frames[int(number)] = frame
	}

	green, red := lifChannelAt(0, 8, "Green"), lifChannelAt(width*height, 8, "Red")
	axes := lifAxisOf(lifX, width, 1) + lifAxisOf(lifY, height, width)
	scan := expected(samples.Uint8, [5]int64{}, [5]int64{1, 2, 1, height, width})
	scan = append(scan, expected(samples.Uint8, [5]int64{0, 0, 1}, [5]int64{1, 2, 1, height, width})...)
	waves := expected(samples.Uint8, [5]int64{1}, [5]int64{1, 4, 1, height, width})
	numbered := func(t, x, y, width, height int) []byte {
		return expected(samples.Uint8, [5]int64{int64(t), 0, 0, int64(y), int64(x)}, [5]int64{1, 1, 1, int64(height), int64(width)})
	}
	return map[string][]byte{
		// The numbers of the coarser level are those of another time point, so that it can be told apart.
		"levels.czi": cziOf("",
			tile{at: "M0", width: 24, height: 20, samples: numbered(0, 0, 0, 24, 20)},
			tile{at: "M1", x: 24, width: 16, height: 20, samples: numbered(0, 24, 0, 16, 20)},
			tile{width: 20, height: 10, factor: 2, samples: numbered(1, 0, 0, 20, 10)},
		),
		"positions.nd2": recorded.file(),
		"pictures.lif": lifOf("2",
			lifImage("scan", 0, green+red, axes+lifAxisOf(lifZ, 2, 2*width*height))+
				`<Element Name="plate"><Memory Size="0" MemoryBlockID="none"/><Children>`+
				lifImage("waves", 1, lifChannelAt(0, 8, "Gray"), axes+lifAxisOf(lifWavelength, 4, width*height))+
				`</Children></Element>`,
			scan, waves),
	}
}

// nd2Plane is a channel as the metadata of an ND2 file has it. The parts about lamps and filters say
// nothing, but some readers need them.
func nd2Plane(name string, color uint32) []item {
	spectrum := []item{{"uiCount", uint32(0)}}
	return []item{
		{"uiCompCount", uint32(1)}, {"uiColor", color}, {"sDescription", name},
		{"pFluorescentProbe", []item{{"m_ExcitationSpectrum", spectrum}, {"m_EmissionSpectrum", spectrum}}},
		{"pFilterPath", []item{{"m_pFilter", []item{{"a0", []item{{"m_ExcitationSpectrum", spectrum}}}}}}},
	}
}

func TestTheFilesForOtherTestsAreThoseMadeHere(t *testing.T) {
	for name, made := range fixtures() {
		path := filepath.Join("testdata", name)
		if os.Getenv("WRITE_TESTDATA") != "" {
			if err := os.WriteFile(path, made, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if stored, err := os.ReadFile(path); err != nil || !bytes.Equal(stored, made) {
			t.Errorf("%s has other content, %v. To write it, run this test with WRITE_TESTDATA=1", name, err)
		}
	}
}

func TestTheFilesForOtherTestsHaveTheSamplesThatWereWritten(t *testing.T) {
	made := fixtures()
	recorded := opened(t, made["positions.nd2"])
	is(t, "the number of positions", len(recorded), 2)
	for i, picture := range recorded {
		is(t, "the size of a position", picture.Size, [5]int64{1, 2, 3, 5, 7})
		is(t, "the samples of a position", all(t, picture, 0), expected(samples.Uint16, [5]int64{int64(i)}, picture.Size))
	}
	slide := only(t, made["levels.czi"])
	is(t, "the size of the slide", slide.Size, [5]int64{1, 1, 1, 20, 40})
	is(t, "the finest level", all(t, slide, 0), expected(samples.Uint8, [5]int64{}, slide.Size))
	is(t, "the coarser level", all(t, slide, 1), expected(samples.Uint8, [5]int64{1}, [5]int64{1, 1, 1, 10, 20}))
	is(t, "the pieces of both levels", slide.Pieces(), int64(3))
	pictures := opened(t, made["pictures.lif"])
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the size of the first", pictures[0].Size, [5]int64{1, 2, 2, 5, 7})
	is(t, "the samples of the first", all(t, pictures[0], 0), expected(samples.Uint8, [5]int64{}, pictures[0].Size))
	is(t, "the size of the second", pictures[1].Size, [5]int64{1, 4, 1, 5, 7})
	is(t, "the samples of the second", all(t, pictures[1], 0), expected(samples.Uint8, [5]int64{1}, pictures[1].Size))
}
