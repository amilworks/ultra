package httpapi

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"io/fs"
	"math"
	"os"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// lensVolume is a volume, or a series of them, whose samples lie one after the other in a file: x runs
// fastest, then y, z, time and at last the channel. They are neither converted nor moved: every chunk
// of level 0 is one byte range of the file.
type lensVolume struct {
	number samples.Number
	order  binary.ByteOrder
	shape  [5]int64 // t c z y x
	// start and end enclose the samples in the file. volumeBytes are those of one channel
	// and time point.
	start, volumeBytes, end int64
	// facts are what the file says about them, and channel what it says about the values of every
	// channel.
	facts   lensFacts
	channel lensChannel
	// behind is how much may follow the samples that says something about them, too.
	behind int64
	// isUnpacked says that the samples are read from an uncompressed copy.
	isUnpacked bool
}

// readLensVolume reads the header of a file. What says something behind the samples is not read by
// that, because it is only there when all of the file is. The error may come with a volume: the engine does not
// show such a file, but the previous viewer shows the first volume of it.
func readLensVolume(format string, source io.Reader) (lensVolume, error) {
	if format == lensFormatFreeSurfer {
		return readMghVolume(source)
	}
	return readNiftiVolume(source)
}

// measure finds out where the samples end. The error says that no file is as long.
func (volume *lensVolume) measure() error {
	t, c, z, y, x := volume.shape[0], volume.shape[1], volume.shape[2], volume.shape[3], volume.shape[4]
	volumeBytes, volumeOK := lensProduct(x, y, z, volume.number.Bytes())
	allBytes, allOK := lensProduct(volumeBytes, t, c)
	if !volumeOK || !allOK || allBytes > math.MaxInt64-volume.start {
		return lensUnreadable(lensReasonTruncated)
	}
	volume.volumeBytes = volumeBytes
	volume.end = volume.start + allBytes
	return nil
}

// lensVolumeChunk cuts one volume into chunks, each of which is one range of the file: whole
// planes, or whole rows of one plane.
func lensVolumeChunk(z, y, x, sampleBytes int64) [5]int64 {
	row := x * sampleBytes
	plane := y * row
	switch {
	case plane <= lensChunkBytes:
		return [5]int64{1, 1, min(max(lensPlanesBytes/plane, 1), z), y, x}
	case row <= lensChunkBytes:
		parts := lensCeil(plane, lensChunkBytes)
		// Rounding the rows up can lead over the limit again.
		rows := min(lensCeil(y, parts), lensChunkBytes/row)
		return [5]int64{1, 1, 1, rows, x}
	default:
		// Rows can be longer than a chunk.
		return [5]int64{1, 1, 1, 1, lensChunkBytes / sampleBytes}
	}
}

// lensShortRow is how many bytes a row or a plane may have to be read whole, however little of it is wanted.
// From memory that takes about as long as to ask for each of them alone, and from a disk a tenth of the time.
const lensShortRow = 16 << 10

// read fills a buffer with a box of samples.
func (volume lensVolume) read(file io.ReaderAt, first, size [5]int64, into []byte) error {
	bytes := volume.number.Bytes()
	row := volume.shape[4] * bytes
	plane := volume.shape[3] * row
	width := size[4] * bytes
	// So many rows of so many planes are read at once, with what lies between the parts of them that are wanted.
	rows, planes := int64(1), int64(1)
	switch {
	case plane <= lensShortRow:
		rows, planes = size[3], min(lensBandBytes/plane, size[2])
	case width == row:
		rows = size[3]
	case row <= lensShortRow || 4*width >= row:
		rows = min(max(lensBandBytes/row, 1), size[3])
	}
	hasGaps := width < row || planes > 1 && size[3] < volume.shape[3]
	var some []byte
	for t := range size[0] {
		for c := range size[1] {
			at := volume.start + (first[0]+t+volume.shape[0]*(first[1]+c))*volume.volumeBytes +
				first[2]*plane + first[3]*row + first[4]*bytes
			for z := int64(0); z < size[2]; z += planes {
				for y := int64(0); y < size[3]; y += rows {
					depth, height := min(planes, size[2]-z), min(rows, size[3]-y)
					length := (depth-1)*plane + (height-1)*row + width
					if !hasGaps {
						if err := lensReadFull(file, at+z*plane+y*row, into[:length]); err != nil {
							return err
						}
						into = into[length:]
						continue
					}
					if some == nil {
						some = make([]byte, length) // What comes later is not longer.
					}
					if err := lensReadFull(file, at+z*plane+y*row, some[:length]); err != nil {
						return err
					}
					for i := range depth * height {
						copy(into[:width], some[i/height*plane+i%height*row:])
						into = into[width:]
					}
				}
			}
		}
	}
	return nil
}

// lensReadFull reads as much as fits into the buffer.
func lensReadFull(file io.ReaderAt, at int64, into []byte) error {
	if read, err := file.ReadAt(into, at); read < len(into) {
		return err
	}
	return nil
}

// openVolume opens the uncompressed samples of an upload. The error is lensPreparing
// while they are being unpacked.
func (engine *lensEngine) openVolume(source *lensSource) (*os.File, lensVolume, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, lensVolume{}, err
	}
	compressed, err := lensIsCompressed(file)
	if err != nil {
		_ = file.Close()
		return nil, lensVolume{}, err
	}
	if compressed {
		defer file.Close()
		return engine.openUnpacked(source, file)
	}
	return lensVolumeOf(source.format, file, info)
}

// lensVolumeOf reads the header of an open file, which it closes on an error.
func lensVolumeOf(format string, file *os.File, info fs.FileInfo) (*os.File, lensVolume, error) {
	volume, err := readLensVolume(format, io.NewSectionReader(file, 0, info.Size()))
	if err == nil && volume.end > info.Size() {
		err = lensUnreadable(lensReasonTruncated)
	}
	if err != nil {
		_ = file.Close()
		return nil, lensVolume{}, err
	}
	if rest := min(info.Size()-volume.end, volume.behind); rest > 0 {
		volume.facts.addMghEnd(io.NewSectionReader(file, volume.end, rest), volume.shape[0])
	}
	return file, volume, nil
}

// openVolumeFile opens a volume as a picture. The error is lensPreparing while an uncompressed copy of
// it is being written.
func (engine *lensEngine) openVolumeFile(source *lensSource) (*lensFile, error) {
	file, volume, err := engine.openVolume(source)
	var preparing lensPreparing
	if errors.As(err, &preparing) {
		return openPreparing(source, preparing.job)
	}
	if err != nil {
		return nil, err
	}
	if source.format == lensFormatFreeSurfer && isMghOfLabels(source.record.OriginalName, volume.number) {
		volume.facts.Semantics = lensLabels
	}
	picture, err := volume.picture(file)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	info, err := file.Stat()
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	return &lensFile{
		digest: source.digest, version: lensVersion(source.digest, info, volume.isUnpacked),
		pictures: []*lensPicture{picture}, close: file.Close,
	}, nil
}

// openPreparing opens a series of which only the first time points are there.
func openPreparing(source *lensSource, job *lensUnpackJob) (*lensFile, error) {
	file, err := job.openStage(source)
	if err != nil {
		return nil, err
	}
	picture, err := job.volume.picture(lensGrowing{file, job})
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	return &lensFile{
		digest: source.digest, pictures: []*lensPicture{picture}, close: file.Close, job: job,
	}, nil
}

// asPicture describes a volume as a picture. The engine may be unable to show it, see check.
func (volume lensVolume) asPicture(file io.ReaderAt) *lensPicture {
	picture := &lensPicture{
		number:   volume.number,
		order:    volume.order,
		together: 1,
		spacing:  [3]float64{1, 1, 1},
		grids: []lensGrid{{
			shape: volume.shape,
			chunk: lensVolumeChunk(volume.shape[2], volume.shape[3], volume.shape[4], volume.number.Bytes()),
		}},
		read: func(_ context.Context, _ int, first, size [5]int64, into []byte) error {
			return volume.read(file, first, size, into)
		},
		facts: volume.facts,
	}
	if space := volume.facts.Space; space != nil {
		for column := range picture.spacing {
			picture.spacing[column] = lensColumnLength(space.IndexToWorld, column)
			picture.units[column] = space.Unit
		}
	}
	return picture
}

func (volume lensVolume) picture(file io.ReaderAt) (*lensPicture, error) {
	picture := volume.asPicture(file)
	if err := picture.check(); err != nil {
		return nil, err
	}
	// Only now is it known that there are not too many of them.
	if volume.channel != (lensChannel{}) {
		picture.facts.Channels = slices.Repeat([]lensChannel{volume.channel}, int(volume.shape[1]))
	}
	return picture, nil
}
