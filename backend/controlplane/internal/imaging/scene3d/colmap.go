package scene3d

import (
	"archive/zip"
	"os"
	pathpkg "path"
	"path/filepath"
	"sort"
	"strings"
)

// Colmap is everything the bounded probe can PROVE about a COLMAP
// reconstruction: which container it arrived in, where inside it the model root
// sits, whether the records are binary or text, and which optional products are
// present. Nothing here is parsed from a record — see the package comment for why.
type Colmap struct {
	Variant        string // "directory" | "zip" | "bundle"
	ModelPath      string // slash-separated model root relative to the resource ("" = at the root)
	ModelCount     int
	ModelPaths     []string
	RecordFormat   string // "bin" | "txt" | "mixed"
	CamerasName    string // the member name as it actually appears
	ImagesName     string
	Points3DName   string
	HasPoints3D    bool
	HasRigs        bool // modern COLMAP writes rigs/frames; a legacy model has neither
	HasFrames      bool
	BundlePlyPath  string
	BundlePlyCount int
	ImageMembers   int
}

// colmapModelRoots are the four places COLMAP itself puts a model, in the order
// a reconstruction is most likely to be laid out. A model is recognized ONLY at
// one of these roots (for a directory), which is what keeps an unrelated tree
// that merely happens to contain a file called images.txt from being mistaken
// for a reconstruction.
var colmapModelRoots = []string{"", "sparse/0", "sparse", "dense/sparse"}

var (
	colmapCamerasCandidates = []string{"cameras.bin", "cameras.txt"}
	colmapImagesCandidates  = []string{"images.bin", "images.txt"}
	// COLMAP capitalizes the D in points3D; some exporters do not, and the
	// difference decides nothing, so both spellings are probed.
	colmapPoints3DCandidates = []string{"points3D.bin", "points3D.txt", "points3d.bin", "points3d.txt"}
	colmapRigsCandidates     = []string{"rigs.bin", "rigs.txt"}
	colmapFramesCandidates   = []string{"frames.bin", "frames.txt"}
)

// colmapMemberNames is the lowercased union of every member the probe cares
// about. Zip entries outside this set are skipped by NAME, so an archive of any
// shape costs one map lookup per central-directory entry and nothing else.
var colmapMemberNames = func() map[string]bool {
	names := map[string]bool{}
	for _, group := range [][]string{
		colmapCamerasCandidates, colmapImagesCandidates,
		colmapPoints3DCandidates, colmapRigsCandidates, colmapFramesCandidates,
	} {
		for _, name := range group {
			names[strings.ToLower(name)] = true
		}
	}
	return names
}()

// colmapMemberLookup resolves one candidate member inside a model root and
// returns the name AS IT ACTUALLY APPEARS plus whether it is there.
type colmapMemberLookup func(candidate string) (string, bool)

func firstColmapMember(lookup colmapMemberLookup, candidates []string) string {
	for _, candidate := range candidates {
		if actual, present := lookup(candidate); present {
			return actual
		}
	}
	return ""
}

// colmapModelFromMembers decides whether one model root holds a reconstruction.
// cameras + images are REQUIRED (they are what makes it a posed reconstruction);
// points3D is optional, and so are the rigs/frames a modern COLMAP writes —
// their presence must never turn a model into a non-model.
func colmapModelFromMembers(modelPath string, lookup colmapMemberLookup) (Colmap, bool) {
	cameras := firstColmapMember(lookup, colmapCamerasCandidates)
	images := firstColmapMember(lookup, colmapImagesCandidates)
	if cameras == "" || images == "" {
		return Colmap{}, false
	}
	info := Colmap{
		ModelPath:    modelPath,
		RecordFormat: colmapRecordFormat(cameras, images),
		CamerasName:  cameras,
		ImagesName:   images,
		Points3DName: firstColmapMember(lookup, colmapPoints3DCandidates),
		HasRigs:      firstColmapMember(lookup, colmapRigsCandidates) != "",
		HasFrames:    firstColmapMember(lookup, colmapFramesCandidates) != "",
	}
	info.HasPoints3D = info.Points3DName != ""
	return info, true
}

// colmapRecordFormat reports the encoding of the two required members. A model
// half-converted between the binary and text serializations is still a model, so
// it is reported as "mixed" rather than rejected.
func colmapRecordFormat(cameras, images string) string {
	camerasBinary := strings.HasSuffix(strings.ToLower(cameras), ".bin")
	imagesBinary := strings.HasSuffix(strings.ToLower(images), ".bin")
	switch {
	case camerasBinary && imagesBinary:
		return "bin"
	case !camerasBinary && !imagesBinary:
		return "txt"
	default:
		return "mixed"
	}
}

// peekColmap recognizes a COLMAP reconstruction with a bounded probe: at most a
// handful of os.Stat calls for a directory, or a 4-byte magic read plus the
// archive's central directory for a zip. It NEVER opens a model member and never
// inflates an archive member.
func peekColmap(path string) (Colmap, bool) {
	stat, err := os.Stat(path)
	if err != nil {
		return Colmap{}, false
	}
	if stat.IsDir() {
		return peekColmapDirectory(path)
	}
	if !stat.Mode().IsRegular() {
		return Colmap{}, false
	}
	return peekColmapZip(path, stat.Size())
}

// peekColmapDirectory probes the four known model roots. Worst case is 4 roots x
// 13 stats, and a root that is not a model costs 2 (cameras.bin, cameras.txt) —
// which is what makes this affordable in the request path.
func peekColmapDirectory(root string) (Colmap, bool) {
	models := []Colmap{}
	for _, modelPath := range colmapModelRoots {
		directory := root
		if modelPath != "" {
			directory = filepath.Join(root, filepath.FromSlash(modelPath))
		}
		// Only a REGULAR file counts. Following a symlink is safe here because no
		// byte of the target is read — the probe decides on names alone, and the
		// derive job, not this path, is what later opens the model.
		lookup := func(candidate string) (string, bool) {
			stat, err := os.Stat(filepath.Join(directory, candidate))
			return candidate, err == nil && stat.Mode().IsRegular()
		}
		if info, ok := colmapModelFromMembers(modelPath, lookup); ok {
			info.Variant = "directory"
			models = append(models, info)
		}
	}
	return summarizeColmapModels("directory", models)
}

// peekColmapZip recognizes a zipped model from the archive's CENTRAL DIRECTORY
// ALONE. zip.File.Open is never called, so no member is ever inflated: a 4 GB
// bomb declared inside a 40 KB archive costs exactly the same as an empty one.
// The two required members must live in the SAME directory — a cameras.txt in
// one branch of the tree and an images.txt in another is not a model.
func peekColmapZip(path string, size int64) (Colmap, bool) {
	file, err := os.Open(path)
	if err != nil {
		return Colmap{}, false
	}
	defer func() { _ = file.Close() }()
	if !hasZipMagic(file) {
		return Colmap{}, false // cheap rejection: 4 bytes, and every non-archive stops here
	}
	entries, centralDirectoryBytes, ok := zipCentralDirectoryExtent(file, size)
	if !ok || entries <= 0 || entries > zipMaxEntries || centralDirectoryBytes > zipMaxDirectoryBytes {
		return Colmap{}, false
	}
	reader, err := zip.NewReader(file, size)
	if err != nil {
		return Colmap{}, false
	}
	// Names only. Nothing below reads, decompresses or even opens a member.
	members := map[string]map[string]string{}
	plyPaths := []string{}
	imageMembers := 0
	for _, entry := range reader.File {
		directory, base, valid := colmapZipEntryPath(entry.Name)
		if !valid {
			continue
		}
		lower := strings.ToLower(base)
		if strings.HasSuffix(lower, ".ply") {
			plyPaths = append(plyPaths, pathpkg.Join(directory, base))
		}
		if bundleImageName(lower) {
			imageMembers++
		}
		if !colmapMemberNames[lower] {
			continue
		}
		if members[directory] == nil {
			members[directory] = map[string]string{}
		}
		if _, duplicate := members[directory][lower]; !duplicate {
			members[directory][lower] = base
		}
	}
	models := []Colmap{}
	for directory, names := range members {
		lookup := func(candidate string) (string, bool) {
			actual, present := names[strings.ToLower(candidate)]
			return actual, present
		}
		info, ok := colmapModelFromMembers(directory, lookup)
		if !ok {
			continue
		}
		models = append(models, info)
	}
	info, recognized := summarizeColmapModels("zip", models)
	if !recognized || len(plyPaths) == 0 {
		return info, recognized
	}
	sort.Strings(plyPaths)
	info.Variant = "bundle"
	info.BundlePlyCount = len(plyPaths)
	info.BundlePlyPath = plyPaths[0]
	info.ImageMembers = imageMembers
	return info, true
}

func bundleImageName(lowerBase string) bool {
	switch filepath.Ext(lowerBase) {
	case ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp":
		return true
	default:
		return false
	}
}

// summarizeColmapModels preserves every candidate root. A unique model exposes
// its detailed layout; an ambiguous resource deliberately exposes only the
// sorted candidate paths so neither the request path nor the worker silently
// decides which reconstruction represents the scientist's data.
func summarizeColmapModels(variant string, models []Colmap) (Colmap, bool) {
	if len(models) == 0 {
		return Colmap{}, false
	}
	sort.Slice(models, func(left, right int) bool {
		return colmapModelRootPrecedes(models[left].ModelPath, models[right].ModelPath)
	})
	paths := make([]string, 0, len(models))
	for _, model := range models {
		paths = append(paths, model.ModelPath)
	}
	if len(models) == 1 {
		info := models[0]
		info.Variant = variant
		info.ModelCount = 1
		info.ModelPaths = paths
		return info, true
	}
	return Colmap{
		Variant:    variant,
		ModelCount: len(models),
		ModelPaths: paths,
	}, true
}

// colmapModelRootPrecedes orders candidate model roots: shallower first, then
// lexicographically.
func colmapModelRootPrecedes(candidate, incumbent string) bool {
	candidateDepth, incumbentDepth := colmapPathDepth(candidate), colmapPathDepth(incumbent)
	if candidateDepth != incumbentDepth {
		return candidateDepth < incumbentDepth
	}
	return candidate < incumbent
}

func colmapPathDepth(value string) int {
	if value == "" {
		return 0
	}
	return strings.Count(value, "/") + 1
}

// colmapZipEntryPath splits a zip entry name into its directory and base name,
// rejecting anything that is not a plain relative file path. A traversal or
// absolute member is refused outright: the model path it produced would be
// handed to the derive job, and a "../.." there is a path the worker should
// never be told to join.
func colmapZipEntryPath(name string) (directory, base string, ok bool) {
	if name == "" || strings.HasSuffix(name, "/") || strings.HasPrefix(name, "/") {
		return "", "", false
	}
	if strings.ContainsAny(name, "\\\x00") {
		return "", "", false
	}
	if cut := strings.LastIndexByte(name, '/'); cut >= 0 {
		directory, base = name[:cut], name[cut+1:]
	} else {
		base = name
	}
	if base == "" {
		return "", "", false
	}
	for _, segment := range strings.Split(directory, "/") {
		if segment == ".." || segment == "." {
			return "", "", false
		}
	}
	return directory, base, true
}
