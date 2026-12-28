// Package video reads what a video file says about its pictures: how they are coded, where each of
// them lies in the file, and when it is shown. It decodes none of them.
//
// MP4 and MOV, Matroska and WebM, and AVI are read. Browsers decode H.264, HEVC, VP8, VP9 and AV1, so
// their pictures are only listed. The pictures of an AVI file, and of some MOV files, are often plain
// samples, or a JPEG or PNG each, which no browser plays. Stills describes those.
//
// Files are hostile. No number of a file is believed before it is compared with the size of the file, and
// nothing takes more memory than a small multiple of what was read.
package video

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
)

var (
	// ErrDamaged means that the file is not what it claims to be, or that a part of it is missing.
	ErrDamaged = errors.New("the video is damaged")
	// ErrUnsupported means that the file may be all right, but is not of a kind that is read here.
	ErrUnsupported = errors.New("the video is not supported")
)

func damaged(why string) error { return fmt.Errorf("%w: %s", ErrDamaged, why) }

func unsupported(what string) error { return fmt.Errorf("%w: %s", ErrUnsupported, what) }

const (
	// maxFrames is ten hours of 29 pictures a second.
	maxFrames = 1 << 20
	// maxEdge is more than any decoder takes.
	maxEdge = 1 << 14
	// maxFrameBytes is more than a picture with maxEdge samples along both edges has once it is coded.
	maxFrameBytes = 1 << 28
	// maxConfigBytes is far more than a decoder has to know beforehand.
	maxConfigBytes = 1 << 16
	// Hidden is the place of a picture that is decoded, but not shown.
	Hidden = -1
)

// File is the index of a video.
type File struct {
	// Codec is the name that the WebCodecs of browsers have for the coding, such as avc1.64001f. It is empty
	// if the pictures are Stills.
	Codec string
	// Config is what a decoder has to know before the first picture. It is nil if the pictures say it.
	Config []byte
	Stills *Stills
	// Width and Height are those of the pictures as they are decoded, without the edges that are cut
	// off. Turned is how often they have to be turned to the right by 90 degrees to be seen upright.
	Width, Height int64
	Turned        int
	// Aspect is the width of a pixel and its height.
	Aspect [2]int64
	Colour Colour
	// Frames are in the order in which they are decoded.
	Frames []Frame
	// Times says when each picture that is shown begins, in the order in which they are shown, and End when
	// the last one is over. In a second there are Scale of these.
	Times []int64
	End   int64
	Scale int64
	// HasSound reports whether the file has a sound track, too.
	HasSound bool
}

// Frame is a coded picture.
type Frame struct {
	Offset, Size int64
	// Shown is its place among those that are shown, or Hidden.
	Shown int32
	// IsKey means that a decoder can begin with it.
	IsKey bool
}

// Colour says how the numbers of a picture mean colours. Fields are 0 if the file does not say it, and
// otherwise as in ISO 23091-2.
type Colour struct {
	Primaries, Transfer, Matrix int
	// IsFull means that brightness goes from 0 to 255, and not from 16 to 235.
	IsFull bool
	// IsRGB means that the three parts of a picture are green, blue and red themselves.
	IsRGB bool
	// Bits is the depth of a sample.
	Bits int
	// Across and Down is how many pixels share a sample of the colour. Both are 0 for grey.
	Across, Down int
}

// unspecified is what files write if they know nothing.
const unspecified = 2

// say takes over what is known. 0 stands for red, green and blue if it is a matrix, and else for nothing.
func (colour *Colour) say(primaries, transfer, matrix int) {
	if primaries != 0 && primaries != unspecified {
		colour.Primaries = primaries
	}
	if transfer != 0 && transfer != unspecified {
		colour.Transfer = transfer
	}
	if matrix != unspecified {
		colour.Matrix, colour.IsRGB = matrix, matrix == 0
	}
}

// Weights are how much of the brightness is red and how much is blue. If the file does not say it, they are
// those that everybody takes: of a television with many rows, or of one with few.
func (file *File) Weights() (red, blue float64, ok bool) {
	matrix := file.Colour.Matrix
	if file.Colour.IsRGB {
		return 0, 0, false
	}
	if matrix == 0 {
		if matrix = 6; file.Width >= 1280 || file.Height > 576 {
			matrix = 1
		}
	}
	switch matrix {
	case 1:
		return 0.2126, 0.0722, true
	case 4:
		return 0.30, 0.11, true
	case 5, 6:
		return 0.299, 0.114, true
	case 7:
		return 0.212, 0.087, true
	case 9:
		return 0.2627, 0.0593, true
	}
	return 0, 0, false
}

// IsHDR reports whether the colours are those of a brighter screen than a page has.
func (colour Colour) IsHDR() bool { return colour.Transfer == 16 || colour.Transfer == 18 }

// Open reads the index of a video. A file without one is gone through from the beginning to the end, until the
// context is done. The error wraps ErrDamaged or ErrUnsupported unless the file could not be read.
func Open(ctx context.Context, source io.ReaderAt, size int64) (*File, error) {
	in := &input{ctx: ctx, source: source, size: size}
	start, err := in.at(0, min(size, 16))
	if err != nil {
		return nil, err
	}
	var file *File
	switch {
	case len(start) < 12:
		return nil, damaged("it is empty")
	case string(start[:4]) == "RIFF" && string(start[8:12]) == "AVI ":
		file, err = openAVI(in)
	case string(start[:4]) == "\x1a\x45\xdf\xa3":
		file, err = openMatroska(in)
	case isMP4(start):
		file, err = openMP4(in)
	default:
		return nil, unsupported("neither MP4 nor Matroska nor AVI")
	}
	if err != nil {
		return nil, err
	}
	return file, file.check()
}

// check looks at what all kinds of files have in common.
func (file *File) check() error {
	switch {
	case file.Width < 1 || file.Height < 1:
		return damaged("its pictures have no size")
	case file.Width > maxEdge || file.Height > maxEdge:
		return unsupported("such large pictures")
	case file.Aspect[0] < 1 || file.Aspect[1] < 1:
		return damaged("its pixels have no size")
	case file.Scale < 1:
		return damaged("nothing says when its pictures are shown")
	case file.Codec != "" && !file.Frames[0].IsKey:
		return damaged("it does not begin with a whole picture")
	case len(file.Config) > maxConfigBytes:
		return damaged("its decoder has to know too much")
	}
	// It is a part of the whole index, which nobody needs any more.
	file.Config = bytes.Clone(file.Config)
	if file.Stills != nil {
		return file.Stills.check(file)
	}
	return nil
}

// sample is a coded picture with its time and how long it lasts.
type sample struct {
	Frame
	shown, lasts int64
	// isHidden is for pictures that others need, but nobody sees.
	isHidden bool
}

// scene is a part of a video that is shown, in the times of its pictures.
type scene struct{ from, until int64 }

// forever stands for the end of a video that does not say when it is over.
const forever = int64(1) << 62

// arrange lists the pictures, and gives each its place among those that are shown. Without scenes, that are
// all of them, and the video begins with the first one, however late that is. Otherwise the scenes follow each
// other, and what is in none of them is hidden. A picture that is still there when a scene begins is shown.
func (file *File) arrange(samples []sample, scenes []scene) error {
	samples = file.withoutEmpty(samples)
	file.Frames = make([]Frame, len(samples))
	order := make([]int32, 0, len(samples))
	for i, sample := range samples {
		file.Frames[i] = sample.Frame
		file.Frames[i].Shown = Hidden
		if !sample.isHidden {
			order = append(order, int32(i))
		}
	}
	if len(order) == 0 {
		return damaged("it has no pictures")
	}
	slices.SortStableFunc(order, func(a, b int32) int { return cmp.Compare(samples[a].shown, samples[b].shown) })
	if len(scenes) == 0 {
		scenes = []scene{{samples[order[0]].shown, forever}}
	}
	file.Times = make([]int64, 0, len(order))
	begun, next, last, before := int64(0), 0, int64(1), int64(math.MinInt64)
	for _, scene := range scenes {
		if scene.from < before {
			return unsupported("a film that shows the same twice")
		}
		// The picture that was there when the scene before ended may still be there.
		for next = max(next-1, 0); next < len(order); next++ {
			picture := samples[order[next]]
			if picture.shown >= scene.until {
				break
			}
			isOver := next+1 < len(order) && samples[order[next+1]].shown <= scene.from && picture.shown < scene.from
			if frame := &file.Frames[order[next]]; !isOver && frame.Shown == Hidden {
				frame.Shown = int32(len(file.Times))
				file.Times = append(file.Times, begun+max(picture.shown, scene.from)-scene.from)
				last = picture.lasts
			}
		}
		if before = scene.until; before != forever {
			begun += scene.until - scene.from
			file.End = begun
		}
	}
	count := len(file.Times)
	if count == 0 {
		return damaged("it has no pictures")
	}
	file.dropUselessKeys(samples)
	if file.End <= file.Times[count-1] {
		if last < 1 && count > 1 {
			// Nobody says how long the last one is. It is taken for one like the others.
			last = file.Times[count-1] / int64(count-1)
		}
		file.End = file.Times[count-1] + max(last, 1)
	}
	return nil
}

// dropUselessKeys unmarks the keys that nobody sees, but before which others are shown that come after them in
// the file. These need pictures from before the key, and the list would not tell.
func (file *File) dropUselessKeys(samples []sample) {
	key := 0
	for i := range file.Frames {
		if frame := file.Frames[i]; frame.IsKey {
			key = i
		} else if start := &file.Frames[key]; key > 0 && start.Shown == Hidden && frame.Shown != Hidden &&
			samples[i].shown < samples[key].shown {
			start.IsKey = false
		}
	}
}

// withoutEmpty deals with pictures that have no bytes, which means that the one before goes on. A list of
// stills has that one again, and a decoder is not told.
func (file *File) withoutEmpty(samples []sample) []sample {
	if !slices.ContainsFunc(samples, func(sample sample) bool { return sample.Size == 0 }) {
		return samples
	}
	kept := samples[:0:0]
	for _, sample := range samples {
		if sample.Size == 0 {
			if file.Stills == nil || len(kept) == 0 {
				continue
			}
			sample.Offset, sample.Size = kept[len(kept)-1].Offset, kept[len(kept)-1].Size
		}
		kept = append(kept, sample)
	}
	return kept
}

// Rate is how many pictures there are in a second, and whether they are so even that the number of a
// picture tells when it is shown: none is off by half of a step.
func (file *File) Rate() (rate float64, isEven bool) {
	count := len(file.Times)
	if count < 2 || file.Scale < 1 {
		return 0, false
	}
	span := float64(file.Times[count-1] - file.Times[0])
	if span <= 0 {
		return 0, false
	}
	step := span / float64(count-1)
	isEven = true
	for i, at := range file.Times {
		off := float64(at-file.Times[0]) - float64(i)*step
		isEven = isEven && off > -step/2 && off < step/2
	}
	return float64(file.Scale) / step, isEven
}

// input reads parts of a file, and says what is wrong if they are not there.
type input struct {
	ctx    context.Context
	source io.ReaderAt
	size   int64
	// near is what was read last, for what lies close together.
	near   []byte
	nearAt int64
}

// at reads so many bytes. The slice is overwritten by the next call unless it is larger than nearBytes.
func (in *input) at(offset, count int64) ([]byte, error) {
	if offset < 0 || count < 0 || offset > in.size || count > in.size-offset {
		return nil, damaged("a part of it is missing")
	}
	if from := offset - in.nearAt; from >= 0 && from+count <= int64(len(in.near)) {
		return in.near[from : from+count], nil
	}
	if count > nearBytes/2 {
		part := make([]byte, count)
		return part, in.fill(part, offset)
	}
	if in.near == nil {
		in.near = make([]byte, nearBytes)
	}
	in.near = in.near[:min(nearBytes, in.size-offset)]
	in.nearAt = offset
	if err := in.fill(in.near, offset); err != nil {
		in.near = in.near[:0]
		return nil, err
	}
	return in.near[:count], nil
}

const nearBytes = 4 << 10

func (in *input) fill(part []byte, offset int64) error {
	if err := in.ctx.Err(); err != nil {
		return err
	}
	read, err := in.source.ReadAt(part, offset)
	if read == len(part) {
		return nil
	}
	if err == nil || errors.Is(err, io.EOF) {
		return damaged("it is shorter than it was")
	}
	return err
}
