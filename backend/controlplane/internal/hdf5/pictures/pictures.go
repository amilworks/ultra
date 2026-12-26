// Package pictures finds what can be shown as a picture in an HDF5 file.
//
// HDF5 stores arrays, and mostly nothing says which of them are pictures. So this goes by their shapes and
// names, by the rules of the older viewer, see imaging/hdf5.py. Some files say more:
//
//   - Those of DREAM.3D, a program for the structure of materials, describe the grid that their arrays are
//     for, see cells.go, and those of diffraction cameras how long the rows of a map are, see maps.go.
//   - An array can have marks that name its axes, or say how it is shown, see marks.go.
//   - Imaris and BigDataViewer cut large recordings into many arrays, see stacks.go.
package pictures

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// ErrNone means that nothing in a file can be shown as a picture. It may have tables, or curves.
var ErrNone = fmt.Errorf("%w: it has no picture", hdf5.ErrUnsupported)

const (
	// maxPictures is how many pictures of a file are listed.
	maxPictures = 512
	// maxName is how many bytes of a name are kept.
	maxName = 256
)

// File is what can be shown of a file.
type File struct {
	// Pictures begins with the one that is shown first. Each has to be opened before it can be read.
	Pictures []*Picture
	// IsIncomplete means that some pictures are not among them, because they cannot be read, or there are
	// too many. If there is more in the file than anybody goes through, nobody knows.
	IsIncomplete bool
}

// Picture is something that can be shown: an array, or many that belong together.
type Picture struct {
	// Path is where it is in the file, and Name the same without the groups that all pictures are in. Name is
	// empty if the only picture in a file has none.
	Path, Name string
	// Size is how many samples there are along t, c, z, y and x.
	Size   [5]int64
	Number samples.Number
	// IsColor means that the channels are red, green and blue.
	IsColor bool
	// IsLabels means that a number is the name of something, such as a grain, and no measurement. Sometimes
	// only the samples tell, see Array.
	IsLabels bool
	// LeavesOutOpacity means that the array has a fourth channel, which says how opaque each pixel is.
	LeavesOutOpacity bool
	// IsTurned means that the picture is meant to be mirrored or turned. Its samples are as they are stored.
	IsTurned bool
	// Channels has an entry for each channel, or none.
	Channels []tiff.Channel
	// Unit is what the numbers are measured in, or empty.
	Unit string
	// Spacing is how far samples lie apart, and Interval the time between two time points. They are nil if
	// there is nothing about it.
	Spacing  *tiff.Spacing
	Interval *tiff.Interval
	// Block is the size of the pieces that have to be unpacked as a whole, or nil if there are none.
	Block *Block
	// Coarser are smaller versions of the picture that are in the file as well. Each is smaller than the one
	// before.
	Coarser []Level

	bytes int64 // of the file
	// pathOf names the array with the samples of a channel at a time point in a level, whose numbers are of the
	// type stored. It is nil if dataset has the samples of all.
	pathOf  func(level int, t, c int64) string
	stored  samples.Number
	dataset *hdf5.Dataset
	// axes says which axis of the array is t, c, z, y and x, or none.
	axes [5]int
	// columns is the length of a row if the array is a list of all rows, one after the other, or 0.
	columns int64
	// palette has the three colours for each number in the array, one number after the other. If it is there,
	// the channels are these colours.
	palette []byte
}

// Level is a smaller version of a picture. Each sample is the average of those that it covers.
type Level struct {
	Size [5]int64
	// Scale is how many samples of the picture one of the level covers, along x, y and z.
	Scale [3]float64
	Block *Block
}

// Block is the size of a piece in samples, and in bytes when it is unpacked.
type Block struct{ Channels, Depth, Height, Width, Bytes int64 }

// Open finds the pictures in a file. There can be hundreds, and mostly only the first is looked at. So
// nothing is read of them but their headers.
func Open(ctx context.Context, source io.ReaderAt, size int64) (*File, error) {
	content, err := hdf5.Open(ctx, source, size)
	if err != nil {
		return nil, err
	}
	file, err := openImaris(content)
	if err == nil && file == nil {
		file, err = openViews(content)
	}
	if err == nil && file == nil {
		file, err = openArrays(content)
	}
	if err != nil {
		return nil, err
	}
	for _, picture := range file.Pictures {
		picture.bytes = size
	}
	return file, nil
}

// openArrays finds the arrays that are pictures of their own.
func openArrays(content *hdf5.File) (*File, error) {
	root, err := content.Tree()
	if err != nil {
		return nil, err
	}
	found, err := cells(root)
	if err == nil && len(found) == 0 {
		found, err = mapsAndArrays(root)
	}
	if err != nil {
		return nil, err
	}
	if len(found) == 0 {
		return nil, ErrNone
	}
	file := &File{IsIncomplete: hasGaps(root)}
	for i, picture := range found {
		err := picture.dataset.CanRead()
		if err != nil && i == 0 {
			return nil, err
		}
		if err != nil || len(file.Pictures) == maxPictures {
			file.IsIncomplete = true
			continue
		}
		picture.Block = blockOf(picture.dataset, picture.axes)
		if block := picture.Block; block != nil && picture.columns > 0 {
			block.Width, block.Height = min(block.Width, picture.columns), max(block.Width/picture.columns, 1)
		}
		file.Pictures = append(file.Pictures, picture)
	}
	setNames(file.Pictures)
	return file, nil
}

// mapsAndArrays returns the maps of a file and then its arrays, or only these.
func mapsAndArrays(root *hdf5.Node) ([]*Picture, error) {
	found, err := maps(root)
	if err != nil {
		return nil, err
	}
	others, err := arrays(root)
	return append(found, others...), err
}

// hasGaps reports whether there is something in a group, or in one inside it, that is not in the tree.
func hasGaps(node *hdf5.Node) bool {
	return node.IsIncomplete || slices.ContainsFunc(node.Children, hasGaps)
}

// isAbout reports whether an error is about what is in the file. Any other is about the disk, or because
// nobody waits any more.
func isAbout(err error) bool {
	return errors.Is(err, hdf5.ErrDamaged) || errors.Is(err, hdf5.ErrUnsupported)
}

// Memory is how many bytes are kept of what a file can have much of. All the rest is a few hundred.
func (picture *Picture) Memory() int64 {
	const oneLevel = 200
	bytes := int64(len(picture.Path)+len(picture.palette)) + oneLevel*int64(len(picture.Coarser))
	for _, channel := range picture.Channels {
		bytes += int64(len(channel.Name))
	}
	if picture.dataset != nil {
		bytes += picture.dataset.Memory()
	}
	if picture.pathOf != nil {
		bytes += 8 * picture.Size[0] // the numbers of the time points
	}
	return bytes
}

// arrays returns the arrays of a file that look like pictures, the largest one first.
func arrays(root *hdf5.Node) ([]*Picture, error) {
	var found []*Picture
	var visit func(node *hdf5.Node) error
	visit = func(node *hdf5.Node) error {
		picture, err := newPicture(node, nil)
		if err != nil {
			return err
		}
		if picture != nil {
			found = append(found, picture)
		}
		for _, child := range node.Children {
			if err := visit(child); err != nil {
				return err
			}
		}
		return nil
	}
	if err := visit(root); err != nil {
		return nil, err
	}
	first(found, func(a, b *Picture) int { return cmp.Compare(a.samples(), b.samples()) })
	return found, nil
}

// first puts the greatest picture at the beginning, or the first of several. The others stay in the order
// of the file.
func first(pictures []*Picture, compare func(a, b *Picture) int) {
	if len(pictures) == 0 {
		return
	}
	greatest := 0
	for i := range pictures {
		if compare(pictures[i], pictures[greatest]) > 0 {
			greatest = i
		}
	}
	picture := pictures[greatest]
	copy(pictures[1:], pictures[:greatest])
	pictures[0] = picture
}

// samples is how many numbers there are, which can be more than an int64 counts.
func (picture *Picture) samples() float64 {
	samples := 1.0
	for _, length := range picture.dataset.Shape {
		samples *= float64(length)
	}
	return samples
}

// newPicture describes an array as a picture, or returns nil if it is none. Of an array of DREAM.3D the
// shape of the grid is known, which is z, y, x.
func newPicture(node *hdf5.Node, grid []int64) (*Picture, error) {
	if !node.IsDataset() {
		return nil, nil
	}
	dataset, err := node.Dataset()
	if err != nil || len(dataset.Shape) < 2 || len(dataset.Shape) > 5 || slices.Contains(dataset.Shape, 0) {
		return nil, skipped(err)
	}
	picture := &Picture{Path: node.Path, dataset: dataset, Number: dataset.Number, Size: [5]int64{1, 1, 1, 1, 1}}
	marks, err := readMarks(node, len(dataset.Shape))
	if err != nil {
		return nil, err
	}
	var isPicture bool
	if grid != nil {
		picture.axes, isPicture = axesInGrid(dataset.Shape, grid)
	} else {
		picture.axes, isPicture = axesOf(dataset.Shape, marks)
	}
	if !isPicture {
		return nil, nil
	}
	for axis, at := range picture.axes {
		if at != none {
			picture.Size[axis] = dataset.Shape[at]
		}
	}
	name := strings.ToLower(strings.TrimSpace(node.Name))
	channels := picture.Size[1]
	isByte := picture.Number == samples.Uint8
	switch {
	case marks.palette != nil && channels == 1 && isByte:
		picture.palette, picture.IsColor, picture.Size[1] = marks.palette, true, 3
	case marks.axes != nil && channels > 1:
		picture.IsColor = channels == 3 && isByte // Three channels of a microscope mostly have more bits.
	case (channels == 3 || channels == 4) && (isByte || picture.Number == samples.Uint16):
		picture.IsColor, picture.LeavesOutOpacity, picture.Size[1] = true, channels == 4, 3
	case channels == 3 && strings.Contains(name, "euler"):
		picture.Channels = named("phi1", "Phi", "phi2")
	case channels == 4 && strings.Contains(name, "quat"):
		picture.Channels = named("q0", "q1", "q2", "q3")
	case channels == 1 && isWhole(picture.Number):
		picture.IsLabels = dataset.IsNamed || marks.isLabels || isNameOfLabels(node.Name)
	}
	picture.Unit, picture.IsTurned = marks.unit, marks.isTurned
	picture.Spacing, picture.Interval = marks.spacing, marks.interval
	return picture, nil
}

func named(names ...string) []tiff.Channel {
	channels := make([]tiff.Channel, len(names))
	for i, name := range names {
		channels[i].Name = name
	}
	return channels
}

func skipped(err error) error {
	if isAbout(err) {
		return nil
	}
	return err
}

// blockOf returns the size of the pieces of an array with these axes, or nil if they are not packed.
func blockOf(dataset *hdf5.Dataset, axes [5]int) *Block {
	shape, bytes := dataset.Packed()
	if shape == nil {
		return nil
	}
	along := func(axis int) int64 {
		if at := axes[axis]; at != none {
			return shape[at]
		}
		return 1
	}
	return &Block{Channels: along(1), Depth: along(2), Height: along(3), Width: along(4), Bytes: bytes}
}

// setNames gives each picture a name: its path, without the groups that all of them are in.
func setNames(pictures []*Picture) {
	common := pictures[0].Path[:strings.LastIndex(pictures[0].Path, "/")+1]
	for _, picture := range pictures[1:] {
		for !strings.HasPrefix(picture.Path, common) {
			common = common[:strings.LastIndex(strings.TrimSuffix(common, "/"), "/")+1]
		}
	}
	for _, picture := range pictures {
		picture.Name = shortened(picture.Path[len(common):])
	}
}

// shortened leaves the end of a name out if it is longer than anybody reads. The result is a copy: a part of
// a text would keep all of it in memory.
func shortened(name string) string {
	end := min(len(name), maxName)
	for end > 0 && end < len(name) && !utf8.RuneStart(name[end]) {
		end--
	}
	return strings.Clone(name[:end])
}
