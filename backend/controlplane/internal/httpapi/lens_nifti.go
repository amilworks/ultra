package httpapi

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// The samples of a NIfTI file are neither converted nor moved: every chunk of level 0 is one
// byte range of the file.

const niftiIntentLabels = 1002

// lensNiftiTypes are the real number types of 8 to 64 bits, by their NIfTI code.
var lensNiftiTypes = map[int]samples.Number{
	2:    samples.Uint8,
	4:    samples.Int16,
	8:    samples.Int32,
	16:   samples.Float32,
	64:   samples.Float64,
	256:  samples.Int8,
	512:  samples.Uint16,
	768:  samples.Uint32,
	1024: samples.Int64,
	1280: samples.Uint64,
}

// Units as OME-Zarr spells them, by their code in the two halves of xyzt_units.
var (
	lensNiftiLengths = map[int]string{1: "meter", 2: "millimeter", 3: "micrometer"}
	lensNiftiTimes   = map[int]string{8: "second", 16: "millisecond", 24: "microsecond"}
)

// lensNiftiHeader has the fields the engine uses, read alike from both versions.
type lensNiftiHeader struct {
	order      binary.ByteOrder
	bytes      int64
	isPair     bool // The samples are in a file of their own, which the upload does not have.
	dims       [8]int64
	pixdim     [8]float64
	datatype   int
	intent     int
	offset     int64
	units      int
	slope      float64
	intercept  float64
	displayMin float64
	displayMax float64
	qformCode  int
	sformCode  int
	quaternion [3]float64
	shift      [3]float64
	affine     [12]float64
}

func readLensNiftiHeader(source io.Reader) (lensNiftiHeader, error) {
	raw, _, err := readNiftiHeaderBytes(source)
	if err != nil {
		return lensNiftiHeader{}, lensContentError(err, lensReasonHeader)
	}
	order, version, err := niftiHeaderVersion(raw)
	if err != nil {
		return lensNiftiHeader{}, lensUnreadable(lensReasonHeader)
	}
	var header lensNiftiHeader
	var magic string
	if version == 2 {
		header, magic = parseLensNifti2(order, raw), string(raw[4:8])
	} else {
		header, magic = parseLensNifti1(order, raw), string(raw[344:348])
	}
	switch ending := fmt.Sprintf("%d\x00", version); magic {
	case "n+" + ending:
	case "ni" + ending:
		header.isPair = true
	default:
		return lensNiftiHeader{}, lensUnreadable(lensReasonHeader)
	}
	header.order = order
	header.bytes = int64(len(raw))
	return header, nil
}

// lensContentError blames the content for an error while reading it, except if the disk
// itself failed.
func lensContentError(err error, reason string) error {
	var disk *fs.PathError
	if errors.As(err, &disk) {
		return err
	}
	return lensUnreadable(reason)
}

func parseLensNifti1(order binary.ByteOrder, raw []byte) lensNiftiHeader {
	short := func(at int) int { return niftiInt16(order, raw[at:at+2]) }
	number := func(at int) float64 { return float64(niftiFloat32(order, raw[at:at+4])) }
	header := lensNiftiHeader{
		intent:     short(68),
		datatype:   short(70),
		offset:     math.MaxInt64,
		slope:      number(112),
		intercept:  number(116),
		units:      int(raw[123]),
		displayMax: number(124),
		displayMin: number(128),
		qformCode:  short(252),
		sformCode:  short(254),
	}
	// A number no file reaches stays at the largest offset, as does one that is none.
	if offset := number(108); offset < 1<<62 {
		header.offset = int64(offset)
	}
	for i := range header.dims {
		header.dims[i] = int64(short(40 + 2*i))
		header.pixdim[i] = number(76 + 4*i)
	}
	for i := range header.quaternion {
		header.quaternion[i] = number(256 + 4*i)
		header.shift[i] = number(268 + 4*i)
	}
	for i := range header.affine {
		header.affine[i] = number(280 + 4*i)
	}
	return header
}

func parseLensNifti2(order binary.ByteOrder, raw []byte) lensNiftiHeader {
	integer := func(at int) int { return niftiInt32(order, raw[at:at+4]) }
	long := func(at int) int64 { return niftiInt64(order, raw[at:at+8]) }
	number := func(at int) float64 { return niftiFloat64(order, raw[at:at+8]) }
	header := lensNiftiHeader{
		datatype:   niftiInt16(order, raw[12:14]),
		offset:     long(168),
		slope:      number(176),
		intercept:  number(184),
		displayMax: number(192),
		displayMin: number(200),
		qformCode:  integer(344),
		sformCode:  integer(348),
		units:      integer(500),
		intent:     integer(504),
	}
	for i := range header.dims {
		header.dims[i] = long(16 + 8*i)
		header.pixdim[i] = number(104 + 8*i)
	}
	for i := range header.quaternion {
		header.quaternion[i] = number(352 + 8*i)
		header.shift[i] = number(376 + 8*i)
	}
	for i := range header.affine {
		header.affine[i] = number(400 + 8*i)
	}
	return header
}

// size is the number of samples along a NIfTI dimension, counted from 1. Dimensions the
// file does not use may hold anything.
func (header lensNiftiHeader) size(dimension int64) int64 {
	if dimension > header.dims[0] || header.dims[dimension] < 1 {
		return 1
	}
	return header.dims[dimension]
}

// readNiftiVolume reads a header, and what it says about the samples. See readLensVolume for the error.
func readNiftiVolume(source io.Reader) (lensVolume, error) {
	header, err := readLensNiftiHeader(source)
	if err != nil {
		return lensVolume{}, err
	}
	if header.dims[0] < 1 || header.dims[0] > 7 || header.dims[1] < 1 {
		return lensVolume{}, lensUnreadable(lensReasonHeader)
	}
	number, ok := lensNiftiTypes[header.datatype]
	if !ok {
		return lensVolume{}, lensUnsupported(lensReasonDataType)
	}
	volume := lensVolume{
		number: number,
		order:  header.order,
		shape:  [5]int64{header.size(4), header.size(5), header.size(3), header.size(2), header.size(1)},
		start:  max(header.offset, header.bytes),
		facts:  lensFacts{Time: header.timeStep()}, channel: header.channel(),
	}
	if header.intent == niftiIntentLabels {
		volume.facts.Semantics = lensLabels
	}
	if space, method := header.space(); space != nil {
		volume.facts.Space = space
		volume.facts.Notes = []string{"space:" + method}
	}
	err = volume.measure()
	// Intents 3000 to 3099 are matrices of CIFTI, not pictures.
	isMatrix := header.intent >= 3000 && header.intent < 3100
	if header.isPair || header.size(6) > 1 || header.size(7) > 1 || isMatrix {
		err = lensUnsupported(lensReasonFormat)
	}
	return volume, err
}

// channel has the scaling and the display window, which are the same for every channel.
func (header lensNiftiHeader) channel() (facts lensChannel) {
	if header.slope != 0 && numberIsFinite(header.slope) && numberIsFinite(header.intercept) {
		facts.Slope, facts.Intercept = &header.slope, &header.intercept
	}
	if numberIsFinite(header.displayMin) && numberIsFinite(header.displayMax) &&
		header.displayMax > header.displayMin {
		facts.Window = &[2]float64{header.displayMin, header.displayMax}
	}
	return facts
}

// timeStep is the time between the volumes of a series, if the file gives it with a unit.
func (header lensNiftiHeader) timeStep() *lensTime {
	unit := lensNiftiTimes[header.units&0x38]
	step := header.pixdim[4]
	if header.size(4) < 2 || unit == "" || !(step > 0) || math.IsInf(step, 1) {
		return nil
	}
	return &lensTime{Step: step, Unit: unit}
}

// space finds where the samples are, by the best method the header has. It is nil if the
// header has neither an orientation nor voxel sizes that can be used.
func (header lensNiftiHeader) space() (space *lensSpace, method string) {
	space = &lensSpace{Unit: lensNiftiLengths[header.units&0x07], Frame: "patient"}
	if header.sformCode > 0 && lensAffineIsUsable(header.affine) {
		space.IndexToWorld = header.affine
		return space, "sform"
	}
	sizes, ok := header.voxelSizes()
	if !ok {
		// The qform still says which way the axes point. Lengths can only be counted in
		// samples, which a space without a unit means to the reader.
		sizes, header.shift, space.Unit = [3]float64{1, 1, 1}, [3]float64{}, ""
	}
	if affine := header.quaternionAffine(sizes); header.qformCode > 0 && lensAffineIsUsable(affine) {
		space.IndexToWorld = affine
		return space, "qform"
	}
	if !ok {
		return nil, ""
	}
	// Nothing says which way the axes point, so they are those of a picture.
	space.Frame = "image"
	space.IndexToWorld = [12]float64{0: sizes[0], 5: sizes[1], 10: sizes[2]}
	return space, "pixdim"
}

// voxelSizes are the distances between samples. One along an axis with a single sample is
// often left out, and no distance depends on it.
func (header lensNiftiHeader) voxelSizes() (sizes [3]float64, ok bool) {
	for axis := range sizes {
		size := header.pixdim[axis+1]
		if !(size > 0) || math.IsInf(size, 1) {
			if header.size(int64(axis)+1) > 1 {
				return sizes, false
			}
			size = 1
		}
		sizes[axis] = size
	}
	return sizes, true
}

// quaternionAffine is method 2 of the NIfTI standard.
func (header lensNiftiHeader) quaternionAffine(sizes [3]float64) [12]float64 {
	b, c, d := header.quaternion[0], header.quaternion[1], header.quaternion[2]
	a := 0.0
	if square := b*b + c*c + d*d; 1-square >= 1e-7 {
		a = math.Sqrt(1 - square)
	} else {
		// This is half a turn. What the rounding of single precision leaves for a would
		// tilt the volume. The limit is the one of the reference code, nifti1_io.c.
		length := math.Sqrt(square)
		b, c, d = b/length, c/length, d/length
	}
	if header.pixdim[0] < 0 {
		sizes[2] = -sizes[2]
	}
	return [12]float64{
		(a*a + b*b - c*c - d*d) * sizes[0], 2 * (b*c - a*d) * sizes[1], 2 * (b*d + a*c) * sizes[2], header.shift[0],
		2 * (b*c + a*d) * sizes[0], (a*a + c*c - b*b - d*d) * sizes[1], 2 * (c*d - a*b) * sizes[2], header.shift[1],
		2 * (b*d - a*c) * sizes[0], 2 * (c*d + a*b) * sizes[1], (a*a + d*d - b*b - c*c) * sizes[2], header.shift[2],
	}
}

// lensAffineIsUsable reports whether every place in the world has one index.
func lensAffineIsUsable(m [12]float64) bool {
	for _, value := range m {
		if !numberIsFinite(value) {
			return false
		}
	}
	determinant := m[0]*(m[5]*m[10]-m[6]*m[9]) - m[1]*(m[4]*m[10]-m[6]*m[8]) + m[2]*(m[4]*m[9]-m[5]*m[8])
	return determinant != 0 && numberIsFinite(determinant)
}

func lensColumnLength(m [12]float64, column int) float64 {
	return math.Hypot(math.Hypot(m[column], m[4+column]), m[8+column])
}
