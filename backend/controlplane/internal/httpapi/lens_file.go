package httpapi

import (
	"context"
	"errors"
	"io/fs"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
)

// What the numbers of a picture are, as the document says it and as ?semantics= asks for it.
const (
	lensIntensity = "intensity"
	lensLabels    = "labels"
	lensColour    = "rgb"
)

// lensCollection is the text at the top of a store with several pictures. It says that they are in
// groups whose names are numbers, as in the stores that bioformats2raw writes.
const lensCollection = `{"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","bioformats2raw.layout":3}}}`

// lensNoteUnknownLevels is the note for labels whose coarser levels are those of the file, because
// others cannot be computed. They may have labels that are nowhere in the picture.
const lensNoteUnknownLevels = "levels:unknown"

// lensFile is an open file that is no OME-Zarr store, with the pictures in it.
type lensFile struct {
	// digest is the one of the bytes that are shown: of the upload, or of a copy. version is what
	// is kept of them goes by, see lensVersion.
	digest, version string
	pictures        []*lensPicture
	// readable returns one of the pictures so that it can be read from the open file. If it is there, other
	// requests use the pictures themselves as well, and nobody changes them.
	readable func(number int) *lensPicture
	// helper is the one that all of them get, see lensPicture.
	helper func(bytes int64) (release func())
	close  func() error
	// job is writing the uncompressed copy that is shown. It is nil if the copy is whole, or if there
	// is none.
	job *lensUnpackJob
}

// openFile opens an upload that is no OME-Zarr store.
func (engine *lensEngine) openFile(ctx context.Context, source *lensSource) (*lensFile, error) {
	file, err := engine.openFormat(ctx, source)
	var refusal lensRefusal
	if errors.As(err, &refusal) && source.hasCopies && source.format != lensFormatConverted {
		copied, copyErr := engine.openCopy(ctx, source)
		// If the copy is no help either, the user should learn what is wrong with the file.
		if !errors.Is(copyErr, errNoDerivative) && !errors.As(copyErr, &refusal) {
			file, err = copied, copyErr
		}
	}
	if err != nil {
		return nil, err
	}
	if refusal.reason == lensReasonDamaged {
		// The program that made the copy may have filled up what is missing in the file.
		facts := &file.pictures[0].facts
		facts.Notes = append(facts.Notes, "file:damaged")
	}
	file.helper = engine.helper
	if source.isForList {
		file.helper = engine.helperForList
	}
	return file, nil
}

func (engine *lensEngine) openFormat(ctx context.Context, source *lensSource) (*lensFile, error) {
	switch source.format {
	case lensFormatNIfTI, lensFormatFreeSurfer:
		return engine.openVolumeFile(source)
	case lensFormatTIFF, lensFormatLSM:
		return engine.openTIFF(ctx, source)
	case lensFormatPNG, lensFormatJPEG:
		return engine.openRaster(ctx, source)
	case lensFormatCZI, lensFormatND2, lensFormatLIF:
		return engine.openMicroscope(ctx, source)
	case lensFormatHDF5:
		return engine.openHDF5(ctx, source)
	case lensFormatIMS:
		return engine.openImaris(ctx, source)
	case lensFormatVideo:
		return engine.openVideo(ctx, source)
	case lensFormatConverted:
		file, err := engine.openCopy(ctx, source)
		if !errors.Is(err, errNoDerivative) {
			return file, err
		}
	}
	return nil, lensUnsupported(lensReasonFormat)
}

// locate opens the picture a path in the store leads to, and returns the rest of the path. A file
// with a single picture has it at the top, one with several has them in groups with numbers.
func (file *lensFile) locate(ctx context.Context, path string) (*lensPicture, string, error) {
	number := 0
	if len(file.pictures) > 1 {
		name, rest, isInside := strings.Cut(path, "/")
		var err error
		number, err = strconv.Atoi(name)
		if err != nil || strconv.Itoa(number) != name || number < 0 || number >= len(file.pictures) ||
			isInside && rest == "" {
			return nil, "", errLensPath
		}
		path = rest
	}
	picture, err := file.picture(ctx, number)
	return picture, path, err
}

// picture opens one of the pictures. The first one is seen before anybody has chosen another.
func (file *lensFile) picture(ctx context.Context, number int) (*lensPicture, error) {
	picture := file.pictures[number]
	if file.readable != nil {
		picture = file.readable(number)
	}
	picture.helper = file.helper
	if picture.open != nil {
		if err := picture.open(ctx); err != nil {
			return nil, err
		}
	}
	return picture, nil
}

// describeFile waits a moment for an uncompressed copy, because most are written faster than
// a second request takes.
func (engine *lensEngine) describeFile(
	ctx context.Context, source *lensSource, image, semantics string,
) (lensDocument, error) {
	file, err := engine.openFile(ctx, source)
	var preparing lensPreparing
	if err == nil && file.job != nil {
		_ = file.close()
		preparing, err = lensPreparing{file.job}, lensPreparing{file.job}
	}
	if errors.As(err, &preparing) && preparing.wait(ctx, engine.patience) {
		file, err = engine.openFile(ctx, source)
	}
	if err != nil {
		return lensDocument{}, err
	}
	defer file.close()
	if image == "" && len(file.pictures) > 1 {
		image = "0"
	}
	picture, rest, err := file.locate(ctx, image)
	if err == nil && rest != "" {
		err = errLensPath
	}
	if err != nil {
		return lensDocument{}, err
	}
	facts := picture.facts
	if facts.Name == "" {
		facts.Name = source.record.OriginalName
	}
	// The reader makes the coarser levels of a video, and only as averages.
	if semantics != "" && facts.Video == nil {
		facts.Semantics = semantics
	}
	rule := lensRuleFor(facts.Semantics)
	if rule == coarse.MostFrequent && picture.hasLevels(rule) && !picture.isAveraged {
		facts.Notes = append(slices.Clip(facts.Notes), lensNoteUnknownLevels) // Others may use the same ones.
	}
	if facts.Video == nil && !picture.hasLevels(rule) && len(picture.computed(rule)) > 0 {
		facts.ComputedFrom = 1
	}
	facts.Across = map[string]string{}
	for _, level := range picture.across() {
		facts.Across[strings.TrimPrefix(level.path, "across/")] = level.path
	}
	metadata, err := picture.metadata(rule)
	if err != nil {
		return lensDocument{}, err
	}
	savedAs := image
	if image == "0" {
		savedAs = "" // It is what the file shows first.
	}
	if len(file.pictures) > 1 {
		inGroup := make(map[string]string, len(metadata))
		for path, text := range metadata {
			inGroup[image+"/"+path] = text
		}
		metadata = inGroup
		for i, other := range file.pictures {
			facts.Images = append(facts.Images, lensImage{Path: strconv.Itoa(i), Name: other.facts.Name})
		}
	}
	if file.job != nil {
		facts.Preparing = &lensProgress{Progress: file.job.progress(), Times: file.job.times()}
	}
	shape := picture.grids[0].shape
	return lensDocument{
		Store: lensStoreAddress(file.digest), Image: image, Metadata: metadata, Ultra: &facts,
		picture: maskPicture{channels: int(shape[1]), times: int(shape[0]), number: picture.number.String()},
		savedAs: savedAs,
	}, nil
}

// serveFileObject sends a metadata file or a chunk of a file that is no OME-Zarr store.
func (engine *lensEngine) serveFileObject(
	w http.ResponseWriter, r *http.Request, source *lensSource, content, path string,
) error {
	text, samples, caching, err := engine.readFileObject(r.Context(), source, content, path)
	switch {
	case errors.Is(err, errLensAbsent):
		answerAbsent(w)
	case err != nil:
		return err
	case samples != nil:
		return engine.serveSamples(w, r, samples, caching)
	default:
		return serveLensObject(w, r, strings.NewReader(text), caching)
	}
	return nil
}

// readFileObject returns the text of a metadata file or the samples of a chunk, and how long a browser
// may keep them. When it returns, the file is closed and the memory for the work is given back: to send
// the answer takes as long as the other side likes.
func (engine *lensEngine) readFileObject(
	ctx context.Context, source *lensSource, content, path string,
) (text string, samples []byte, caching string, err error) {
	source.content = content
	file, err := engine.openFile(ctx, source)
	if err != nil {
		return "", nil, "", err
	}
	defer file.close()
	caching = lensImmutable
	if file.job != nil {
		caching = lensUnproven
	}
	if content != lensContent(file.digest) {
		return "", nil, "", errLensSuperseded
	}
	if path == lensGroupFile && len(file.pictures) > 1 {
		return lensCollection, nil, caching, nil
	}
	picture, inPicture, err := file.locate(ctx, path)
	if err != nil {
		return "", nil, "", err
	}
	if text, err := picture.metadataFile(inPicture); err != nil || text != "" {
		return text, nil, caching, err
	}
	level, index, ok := picture.findChunk(inPicture)
	if !ok {
		return "", nil, "", fs.ErrNotExist
	}
	if level.isFlat && picture.packed != nil {
		if err := engine.flat.Acquire(ctx, 1); err != nil {
			return "", nil, "", err
		}
		defer engine.flat.Release(1)
	}
	// What was made of an unproven file is not kept here either.
	if level.factor != nil && file.job == nil {
		samples, err = engine.computeChunk(ctx, lensPartKey{version: file.version, path: path}, picture, level, index)
	} else {
		samples, err = engine.withProcessor(ctx, picture.memory(level), func(ctx context.Context) ([]byte, error) {
			return picture.readChunk(ctx, level, index)
		})
	}
	var refusal lensRefusal
	if errors.As(err, &refusal) {
		err = errLensPart // The rest of the file may be all right.
	}
	return "", samples, caching, err
}

// lensRuleFor chooses how samples become one in a coarser level.
func lensRuleFor(semantics string) coarse.Rule {
	if semantics == lensLabels {
		return coarse.MostFrequent
	}
	return coarse.Average
}
