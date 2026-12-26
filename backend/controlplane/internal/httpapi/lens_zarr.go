package httpapi

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Of an OME-Zarr store the server understands only what it needs to put the metadata of
// one picture into the document. The reader in the browser understands the rest.

const (
	lensMetadataFileBytes = 1 << 20
	// lensMaxNamedImages is how many pictures of a store are opened to learn their name.
	lensMaxNamedImages = 100
)

// lensZarrStore reads the metadata files of a store. A file that is missing may have got
// lost, so nothing is concluded from it before the list of the upload was asked.
type lensZarrStore struct {
	bundle *lensBundle
	// bytes counts what was read so far.
	bytes int
}

// lensZarrGroup is a group with its metadata files: zarr.json since Zarr v3, .zgroup and
// .zattrs before.
type lensZarrGroup struct {
	path  string
	isV3  bool
	files map[string]string
	ome   lensOME
}

// lensOME has the attributes the server acts on.
type lensOME struct {
	Multiscales []struct {
		Name     string     `json:"name"`
		Axes     []lensAxis `json:"axes"`
		Datasets []struct {
			Path string `json:"path"`
		} `json:"datasets"`
	} `json:"multiscales"`
	// Series lists the pictures of a store that bioformats2raw wrote.
	Series []string       `json:"series"`
	Plate  *lensPlateText `json:"plate"`
	Well   lensWellText   `json:"well"`
}

type lensAxis struct{ Name, Type string }

// UnmarshalJSON also reads axes of OME-Zarr 0.3, which are plain names.
func (axis *lensAxis) UnmarshalJSON(text []byte) error {
	if json.Unmarshal(text, &axis.Name) == nil {
		return nil
	}
	type object lensAxis
	return parseLensJSON(string(text), (*object)(axis))
}

type lensZarrArray struct {
	Shape          []int64         `json:"shape"`
	DataType       json.RawMessage `json:"data_type"` // Zarr v3
	DType          json.RawMessage `json:"dtype"`     // Zarr v2
	DimensionNames []string        `json:"dimension_names"`
	Separator      string          `json:"dimension_separator"` // Zarr v2
}

// describeBundle finds the picture and collects its metadata files.
func (engine *lensEngine) describeBundle(
	ctx context.Context, source *lensSource, image, semantics string,
) (lensDocument, error) {
	if image != "" && !isLensStorePath(image) {
		return lensDocument{}, errLensPath
	}
	bundle, err := engine.openBundle(ctx, source)
	if err != nil {
		return lensDocument{}, err
	}
	defer bundle.close()
	zarr := &lensZarrStore{bundle: bundle}
	document, err := zarr.describeStore(image)
	if err != nil {
		return lensDocument{}, err
	}
	document.Store = lensStoreAddress(source.digest)
	document.Ultra.Semantics = semantics
	return document, nil
}

// describeStore describes the picture asked for, or else the one that the store shows first.
func (zarr *lensZarrStore) describeStore(image string) (lensDocument, error) {
	root, err := zarr.group("")
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return lensDocument{}, err
	}
	// bioformats2raw also lists the fields of a plate as pictures of a collection. The plate says where
	// they belong.
	if root.ome.Plate != nil && len(root.levels()) == 0 {
		return zarr.describePlate(root.ome.Plate, image)
	}
	picture, images, err := zarr.picture(root, image)
	if err != nil {
		return lensDocument{}, err
	}
	document, err := zarr.describe(picture)
	if err != nil {
		return lensDocument{}, err
	}
	document.Ultra.Images = images
	if len(images) == 0 || images[0].Path != picture.path {
		document.savedAs = picture.path
	}
	return document, nil
}

// picture opens the one asked for, or else the store itself or the first of the several
// pictures in it.
func (zarr *lensZarrStore) picture(root lensZarrGroup, image string) (lensZarrGroup, []lensImage, error) {
	var images []lensImage
	var err error
	if len(root.levels()) == 0 {
		if images, err = zarr.images(); err != nil {
			return root, nil, err
		}
	}
	if image == "" {
		if len(images) == 0 {
			return root, nil, nil
		}
		first, err := zarr.group(images[0].Path)
		return first, images, err
	}
	picture, err := zarr.group(image)
	if err == nil && len(picture.levels()) == 0 {
		err = fs.ErrNotExist
	}
	return picture, images, err
}

// describe collects the metadata of a picture and of its levels.
func (zarr *lensZarrStore) describe(picture lensZarrGroup) (lensDocument, error) {
	document := lensDocument{Image: picture.path, Metadata: picture.files, Ultra: &lensFacts{}}
	levels := picture.levels()
	if len(levels) == 0 {
		return lensDocument{}, lensUnsupported(lensReasonFormat)
	}
	if len(levels) > lensMaxLevels {
		levels = levels[:lensMaxLevels]
		document.Ultra.Notes = []string{lensNoteLevels}
	}
	textBytes, sampleBytes, smallest := 0, int64(0), int64(math.MaxInt64)
	var missing []string
	for number, level := range levels {
		path, err := lensMetadataPath(level)
		if err != nil {
			return lensDocument{}, err
		}
		path = lensJoin(picture.path, path)
		file := lensJoin(path, picture.arrayFile())
		text, err := zarr.read(file)
		if errors.Is(err, fs.ErrNotExist) {
			if number == 0 {
				return lensDocument{}, lensUnreadable(lensReasonMetadata)
			}
			missing = append(missing, file)
			continue // The reader notes it. Loading is only slower without this level.
		}
		if err != nil {
			return lensDocument{}, err
		}
		if textBytes += len(text); textBytes > lensDocumentBytes {
			return lensDocument{}, lensUnreadable(lensReasonTooLarge)
		}
		document.Metadata[file] = text
		array, err := zarr.array(path, text, picture.isV3)
		if err != nil {
			return lensDocument{}, err
		}
		if number == 0 {
			if sampleBytes = lensZarrTypes[array.number()]; sampleBytes == 0 {
				return lensDocument{}, lensUnsupported(lensReasonDataType)
			}
			document.picture = array.maskPicture(picture.ome.Multiscales[0].Axes)
		}
		smallest = min(smallest, array.volumeBytes(picture.ome.Multiscales[0].Axes, sampleBytes))
	}
	if smallest > lensMaxCoarseBytes {
		// A level that got lost may have been small enough.
		if err := zarr.bundle.checkAbsent(missing...); err != nil {
			return lensDocument{}, err
		}
		return lensDocument{}, lensUnsupported(lensReasonNoCoarseLevel)
	}
	return document, nil
}

// array reads the text of an array and checks what the reader takes for granted.
func (zarr *lensZarrStore) array(path, text string, isV3 bool) (lensZarrArray, error) {
	var array lensZarrArray
	if err := parseLensJSON(text, &array); err != nil {
		return array, lensUnreadable(lensReasonMetadata)
	}
	if !isV3 && array.Separator != "/" {
		return array, zarr.checkChunksAreFlat(path)
	}
	return array, nil
}

// checkChunksAreFlat refuses an array with chunks in directories, such as "0/0/0", if the
// metadata does not say so. The reader would ask for "0.0.0", learn that the store was
// uploaded without it, and show an empty picture.
func (zarr *lensZarrStore) checkChunksAreFlat(path string) error {
	directory, err := openLensDirectory(zarr.bundle.directory, cmp.Or(path, "."))
	if err != nil {
		return err
	}
	defer directory.Close()
	entries, err := fs.ReadDir(directory.FS(), ".")
	if err != nil {
		return err
	}
	for _, entry := range entries {
		if _, err := strconv.Atoi(entry.Name()); err == nil && entry.IsDir() {
			return lensUnreadable(lensReasonMetadata)
		}
	}
	return nil
}

// images lists the pictures of a store that is none itself: those bioformats2raw names in
// the group OME, or else the groups 0, 1, 2 and so on. One that is damaged has no name.
func (zarr *lensZarrStore) images() ([]lensImage, error) {
	collection, err := zarr.group("OME")
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	var paths []string
	for _, raw := range collection.ome.Series {
		path, err := lensMetadataPath(strings.TrimSpace(raw))
		if err != nil {
			return nil, err
		}
		paths = append(paths, path)
	}
	if len(paths) == 0 {
		if paths, err = zarr.numberedGroups(); err != nil {
			return nil, err
		}
	}
	var images []lensImage
	for i, path := range paths {
		image := lensImage{Path: path}
		if i < lensMaxNamedImages && zarr.bytes < lensDocumentBytes {
			group, err := zarr.group(path)
			if errors.Is(err, fs.ErrNotExist) || err == nil && len(group.levels()) == 0 {
				continue
			}
			if err == nil {
				image.Name = strings.TrimSpace(group.ome.Multiscales[0].Name)
			}
		}
		images = append(images, image)
	}
	return images, nil
}

// numberedGroups also counts a group that got lost, or those after it would be missing too.
func (zarr *lensZarrStore) numberedGroups() ([]string, error) {
	var paths []string
	for {
		path := strconv.Itoa(len(paths))
		if entry, err := lensEntry(zarr.bundle.directory, path); err != nil || !entry.IsDir() {
			lost, err := zarr.bundle.wasUploaded(path + "/")
			if err != nil || !lost {
				return paths, err
			}
		}
		paths = append(paths, path)
	}
}

// group reads the metadata of a group. The error is fs.ErrNotExist if there is none, and
// another one if the group is no picture because a file of it got lost.
func (zarr *lensZarrStore) group(path string) (lensZarrGroup, error) {
	group := lensZarrGroup{path: path, files: map[string]string{}}
	var missing []string
	for _, name := range []string{"zarr.json", ".zgroup", ".zattrs"} {
		file := lensJoin(path, name)
		text, err := zarr.read(file)
		if errors.Is(err, fs.ErrNotExist) {
			missing = append(missing, file)
			continue
		}
		if err != nil {
			return group, err
		}
		group.files[file] = text
		group.isV3 = name == "zarr.json"
		if group.ome, err = parseLensOME(text, group.isV3); err != nil {
			return group, lensUnreadable(lensReasonMetadata)
		}
		if group.isV3 {
			break
		}
	}
	if len(group.levels()) == 0 {
		if err := zarr.bundle.checkAbsent(missing...); err != nil {
			return group, err
		}
	}
	if len(group.files) == 0 {
		return group, fs.ErrNotExist
	}
	return group, nil
}

// parseLensOME finds the attributes of OME-Zarr, which are below "ome" since version 0.5.
// A zarr.json has the attributes of a group next to other things.
func parseLensOME(text string, isV3 bool) (lensOME, error) {
	if isV3 {
		node := struct{ Attributes json.RawMessage }{Attributes: json.RawMessage("{}")}
		if err := parseLensJSON(text, &node); err != nil {
			return lensOME{}, err
		}
		text = string(node.Attributes)
	}
	var attributes struct {
		lensOME
		OME *lensOME `json:"ome"`
	}
	if err := parseLensJSON(text, &attributes); err != nil {
		return lensOME{}, err
	}
	if attributes.OME != nil {
		return *attributes.OME, nil
	}
	return attributes.lensOME, nil
}

// levels are the paths of the arrays, finest first. A group that is no picture has none.
func (group lensZarrGroup) levels() []string {
	var paths []string
	if len(group.ome.Multiscales) > 0 {
		for _, dataset := range group.ome.Multiscales[0].Datasets {
			if path := strings.TrimSpace(dataset.Path); path != "" {
				paths = append(paths, path)
			}
		}
	}
	return paths
}

func (group lensZarrGroup) arrayFile() string {
	if group.isV3 {
		return "zarr.json"
	}
	return ".zarray"
}

// read returns the text of a metadata file, which goes into the document unchanged.
func (zarr *lensZarrStore) read(path string) (string, error) {
	if !isLensStorePath(path) {
		return "", fs.ErrNotExist
	}
	file, _, err := openLensFile(zarr.bundle.directory, path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	text, err := io.ReadAll(io.LimitReader(file, lensMetadataFileBytes+1))
	if err != nil {
		return "", err
	}
	zarr.bytes += len(text)
	if len(text) > lensMetadataFileBytes {
		return "", lensUnreadable(lensReasonTooLarge)
	}
	if !utf8.Valid(text) {
		return "", lensUnreadable(lensReasonMetadata)
	}
	return string(text), nil
}

// lensZarrTypes are the sizes of the samples the reader knows.
var lensZarrTypes = map[string]int64{
	"bool": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
	"uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8,
	"float16": 2, "float32": 4, "float64": 8,
}

// lensZarrV2Types are the names of these types in Zarr v2, without their byte order.
var lensZarrV2Types = map[string]string{
	"b1": "bool", "i1": "int8", "i2": "int16", "i4": "int32", "i8": "int64",
	"u1": "uint8", "u2": "uint16", "u4": "uint32", "u8": "uint64",
	"f2": "float16", "f4": "float32", "f8": "float64",
}

// number is the type of the samples in the words of Zarr v3.
func (array lensZarrArray) number() string {
	var name string
	_ = json.Unmarshal(array.DataType, &name)
	if name == "" {
		_ = json.Unmarshal(array.DType, &name)
	}
	name = strings.TrimLeft(name, "<>|=")
	return cmp.Or(lensZarrV2Types[name], name)
}

// maskPicture counts time points and channels like the reader. An axis of unknown meaning is shown as
// channels.
func (array lensZarrArray) maskPicture(axes []lensAxis) maskPicture {
	picture := maskPicture{channels: 1, times: 1, number: array.number()}
	for i, size := range array.Shape {
		switch array.meaning(i, axes) {
		case "space":
		case "time":
			picture.times = int(size)
		default:
			picture.channels *= int(size)
		}
	}
	return picture
}

// volumeBytes is the size of the array for one channel and one time point.
func (array lensZarrArray) volumeBytes(axes []lensAxis, sampleBytes int64) int64 {
	factors := []int64{sampleBytes}
	for i, size := range array.Shape {
		if array.meaning(i, axes) == "space" {
			factors = append(factors, size)
		}
	}
	bytes, ok := lensProduct(factors...)
	if !ok {
		return math.MaxInt64
	}
	return bytes
}

// meaning tells the axes of space from time and channels: names come first, because files with right
// names and wrong types exist. The first versions had neither, and only one order.
func (array lensZarrArray) meaning(i int, axes []lensAxis) string {
	var axis lensAxis
	switch at := 5 - len(array.Shape) + i; {
	case len(axes) == len(array.Shape):
		axis = axes[i]
	case len(array.DimensionNames) == len(array.Shape):
		axis.Name = array.DimensionNames[i]
	case at >= 0:
		axis.Name = "tczyx"[at : at+1]
	}
	switch strings.ToLower(axis.Name) {
	case "x", "y", "z":
		return "space"
	case "t", "time":
		return "time"
	case "c", "ch", "channel", "channels":
		return "channel"
	}
	return axis.Type
}

// lensBareNumber finds what Python writes into JSON although JSON has no word for it. The
// first part passes over texts, in which such a word may stand.
var lensBareNumber = regexp.MustCompile(`(?s)"(?:[^"\\]|\\.)*"|-?Infinity|NaN`)

// parseLensJSON reads the parts that fit the target. A part of another type is skipped,
// because nothing else depends on it.
func parseLensJSON(text string, target any) error {
	plain := lensBareNumber.ReplaceAllFunc([]byte(text), func(match []byte) []byte {
		if match[0] == '"' {
			return match
		}
		return []byte("null")
	})
	err := json.Unmarshal(plain, target)
	var mismatch *json.UnmarshalTypeError
	if errors.As(err, &mismatch) {
		return nil
	}
	return err
}

// lensMetadataPath brings a path from an uploaded file into the spelling the reader looks
// it up by, without empty parts and ".". It must not leave the store.
func lensMetadataPath(raw string) (string, error) {
	if strings.HasPrefix(raw, "/") {
		return "", errLensPath
	}
	var parts []string
	for part := range strings.SplitSeq(raw, "/") {
		switch part {
		case "", ".":
		case "..":
			return "", errLensPath
		default:
			parts = append(parts, part)
		}
	}
	return strings.Join(parts, "/"), nil
}

func lensJoin(parts ...string) string {
	var filled []string
	for _, part := range parts {
		if part != "" {
			filled = append(filled, part)
		}
	}
	return strings.Join(filled, "/")
}
