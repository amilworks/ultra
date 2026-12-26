package httpapi

import (
	"encoding/binary"
	"io"
	"math"
	"regexp"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// The volumes of FreeSurfer, .mgh or packed .mgz and .mgh.gz, begin with a header of a fixed length.
// Behind the samples follows how they were measured, and then a list of tags. All numbers are big-endian.

const (
	lensMghHeaderBytes = 284
	// lensMghMostBehind is far more than any program writes behind the samples.
	lensMghMostBehind = 1 << 20
	// lensMghScanBytes are the five numbers in front of the tags: TR, flip angle, TE, TI and field of view.
	lensMghScanBytes = 5 * 4
)

// lensMghTypes are the types that FreeSurfer writes for samples, by their code.
var lensMghTypes = map[int32]samples.Number{
	0: samples.Uint8, 1: samples.Int32, 3: samples.Float32, 4: samples.Int16, 10: samples.Uint16,
}

// lensMghLabels finds the names that FreeSurfer gives to its maps of labels, such as aseg.mgz,
// aparc+aseg.mgz and ThalamicNuclei.v13.T1.mgz. Most of its programs leave no other sign in these files.
// "seg" alone is none: wm.seg.mgz has the brightness of the white matter.
var lensMghLabels = regexp.MustCompile(`(?i)(?:^|[^a-z0-9])` +
	`(?:aseg|aparc|wmparc|ribbon|samseg|synthseg|[a-z0-9]*labels|[a-z0-9]*nuclei)(?:[^a-z0-9]|$)`)

// isMghOfLabels goes by the name of a file. Labels are whole numbers.
func isMghOfLabels(name string, number samples.Number) bool {
	return !number.IsFloat() && lensMghLabels.MatchString(name)
}

func isFreeSurferUpload(name string) bool {
	name = strings.ToLower(strings.TrimSpace(name))
	return strings.HasSuffix(name, ".mgz") || strings.HasSuffix(name, ".mgh") || strings.HasSuffix(name, ".mgh.gz")
}

// readMghVolume reads the header.
func readMghVolume(source io.Reader) (lensVolume, error) {
	var raw [lensMghHeaderBytes]byte
	if _, err := io.ReadFull(source, raw[:]); err != nil {
		return lensVolume{}, lensContentError(err, lensReasonHeader)
	}
	order := binary.BigEndian
	integer := func(at int) int32 { return int32(order.Uint32(raw[at:])) }
	number := func(at int) float64 { return float64(math.Float32frombits(order.Uint32(raw[at:]))) }
	// Only the last byte is the version. Newer programs use the one before it for something else.
	if version := integer(0); version&0xff != 1 || version>>16 != 0 {
		return lensVolume{}, lensUnreadable(lensReasonHeader)
	}
	var size [4]int64 // x y z frames
	for axis := range size {
		if size[axis] = int64(integer(4 + 4*axis)); size[axis] < 1 {
			return lensVolume{}, lensUnreadable(lensReasonHeader)
		}
	}
	kind, ok := lensMghTypes[integer(20)]
	if !ok {
		return lensVolume{}, lensUnsupported(lensReasonDataType)
	}
	if longest := max(size[0], size[1], size[2]); longest == size[0]*size[1]*size[2] && longest > 1 {
		// These are values on a surface, such as the thickness of the cortex, and no picture.
		return lensVolume{}, lensUnsupported(lensReasonFormat)
	}
	volume := lensVolume{
		number: kind,
		order:  order,
		shape:  [5]int64{size[3], 1, size[2], size[1], size[0]},
		start:  lensMghHeaderBytes,
		behind: lensMghMostBehind,
	}
	// Without this flag, the file does not say how large the volume is or how it lies.
	if hasSpace := int16(order.Uint16(raw[28:])) > 0; hasSpace {
		volume.facts.Space = lensMghSpace(size, number)
	}
	err := volume.measure()
	return volume, err
}

// lensMghSpace is what FreeSurfer calls vox2ras. The header has the distances, for each axis of the
// samples the direction in which it runs, and the place of the sample with the index size/2. It is nil
// if these make no sense.
func lensMghSpace(size [4]int64, number func(at int) float64) *lensSpace {
	space := &lensSpace{Unit: "millimeter", Frame: "patient"}
	for row := range 3 {
		place := number(78 + 4*row)
		for column := range 3 {
			step := number(42+12*column+4*row) * number(30+4*column)
			space.IndexToWorld[4*row+column] = step
			place -= step * float64(size[column]) / 2
		}
		space.IndexToWorld[4*row+3] = place
	}
	if !lensAffineIsUsable(space.IndexToWorld) {
		return nil
	}
	return space
}

// addMghEnd reads what stands behind the samples: the time between two frames, in milliseconds, and
// whether there is a table with the names and colours of labels. Older files have none of it, so
// nothing in it is an error.
func (facts *lensFacts) addMghEnd(source io.Reader, frames int64) {
	raw, _ := io.ReadAll(source)
	order := binary.BigEndian
	if len(raw) >= 4 && frames > 1 {
		step := float64(math.Float32frombits(order.Uint32(raw)))
		if step > 0 && !math.IsInf(step, 1) {
			facts.Time = &lensTime{Step: step, Unit: "millisecond"}
		}
	}
	for at := int64(lensMghScanBytes); at+4 <= int64(len(raw)); {
		tag := order.Uint32(raw[at:])
		at += 4
		length := int64(0)
		switch tag {
		case 1, 5:
			facts.Semantics = lensLabels
			return
		case 0, 2, 20:
			// The first is the end of the list. The others do not say how long they are.
			return
		case 30:
			if at+4 > int64(len(raw)) {
				return
			}
			length = int64(order.Uint32(raw[at:])) - 1
			at += 4
		default:
			if at+8 > int64(len(raw)) {
				return
			}
			length = int64(order.Uint64(raw[at:]))
			at += 8
		}
		if length < 0 || length > int64(len(raw))-at {
			return
		}
		at += length
	}
}
