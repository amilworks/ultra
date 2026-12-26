package resources

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"syscall"
)

type reclaimedFileAccounting struct {
	seen map[string]struct{}
}

func newReclaimedFileAccounting() *reclaimedFileAccounting {
	return &reclaimedFileAccounting{seen: map[string]struct{}{}}
}

func (accounting *reclaimedFileAccounting) add(path string, info os.FileInfo) int64 {
	if accounting == nil || info == nil || !info.Mode().IsRegular() {
		return 0
	}
	key := "path:" + path
	if stat, ok := info.Sys().(*syscall.Stat_t); ok {
		key = fmt.Sprintf("inode:%d:%d", stat.Dev, stat.Ino)
	}
	if _, exists := accounting.seen[key]; exists {
		return 0
	}
	accounting.seen[key] = struct{}{}
	return info.Size()
}

func derivativeNameMatcher(resourceID string) (*regexp.Regexp, error) {
	if !SafeID(resourceID) {
		return nil, errors.New("unsafe upload id")
	}
	pyramidBase := regexp.QuoteMeta(resourceID + "__pyramid")
	niftiBase := regexp.QuoteMeta(resourceID + "__nifti")
	scene3dBase := regexp.QuoteMeta(resourceID + "__scene3d")
	videoBase := regexp.QuoteMeta(resourceID + "__video")
	// Match every published scene derivative generation. Old generations remain owned
	// by the resource after a converter revision bump and must be reclaimed on purge.
	scene3dRevision := `(?:\.v[1-9][0-9]*)?`
	token := `[A-Za-z0-9_]{6,64}`
	digest := `[0-9a-f]{64}`
	pattern := `^(?:` +
		pyramidBase + `\.(?:tif(?:\.transcode\.ome\.tif)?|failed|manifest\.json|sha256-` + digest + `\.tif)` +
		`|\.` + pyramidBase + `\.tmp-` + token + `\.tif(?:\.transcode\.ome\.tif)?` +
		`|\.` + pyramidBase + `\.manifest\.json\.(?:tmp|rollback)-` + token +
		`|\.` + pyramidBase + `\.sha256-` + digest + `\.tif\.(?:publish|recovery)-[0-9a-f]{24}` +
		`|\.` + pyramidBase + `\.failed\.` + token +
		`|` + niftiBase + `\.sha256-` + digest + `\.nii(?:\.tmp)?` +
		`|\.` + niftiBase + `\.tmp-` + token + `\.nii` +
		`|\.` + niftiBase + `\.stage\.nii` +
		`|` + scene3dBase + scene3dRevision + `\.sha256-` + digest + `(?:\.failed)?` +
		`|\.` + scene3dBase + scene3dRevision + `\.sha256-` + digest + `\.tmp-` + token +
		`|\.` + scene3dBase + scene3dRevision + `\.sha256-` + digest + `\.failed\.` + token +
		`|` + videoBase + `\.` + digest + `\.(?:mp4|manifest\.json|queued\.json|progress\.json|failed\.json)` +
		`|\.` + videoBase + `\.` + digest + `\.tmp-` + token + `\.mp4` +
		`|\.` + videoBase + `\.` + digest + `\.(?:manifest|queued|progress|failed)\.json\.tmp-` + token + `)$`
	return regexp.Compile(pattern)
}

func ownedScene3dDerivativeDirectoryName(resourceID, name string) bool {
	if !SafeID(resourceID) {
		return false
	}
	digest := `[0-9a-f]{64}`
	token := `[A-Za-z0-9_]{6,64}`
	base := regexp.QuoteMeta(resourceID+"__scene3d") + `(?:\.v[1-9][0-9]*)?\.sha256-`
	pattern := `^(?:` + base + digest + `|\.` + base + digest + `\.tmp-` + token + `)$`
	return regexp.MustCompile(pattern).MatchString(name)
}

func analysisStagingNameMatcher(resourceID string) (*regexp.Regexp, error) {
	if !SafeID(resourceID) {
		return nil, errors.New("unsafe upload id")
	}
	return regexp.Compile(
		`^\.` + regexp.QuoteMeta(resourceID) + `__analysis\.tmp-[A-Za-z0-9_]{6,64}$`,
	)
}

func legacyTopLevelNiftiSidecarNames(resourceID string, sourceRelative string) []string {
	if !SafeID(resourceID) || filepath.Dir(sourceRelative) != "." {
		return nil
	}
	base := filepath.Base(sourceRelative)
	if !strings.HasPrefix(base, resourceID+"__") || !strings.HasSuffix(strings.ToLower(base), ".nii.gz") {
		return nil
	}
	name := strings.TrimSuffix(base, ".gz")
	return []string{name, name + ".tmp"}
}

func removeRootEntry(
	root *os.Root,
	name string,
	allowDirectory bool,
	accounting *reclaimedFileAccounting,
	directorySizeHint int64,
) (int64, error) {
	clean, err := cleanRelativePath(name)
	if err != nil {
		return 0, err
	}
	info, err := root.Lstat(clean)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return 0, nil
		}
		return 0, err
	}
	if info.IsDir() {
		if !allowDirectory {
			return 0, errors.New("refusing recursive delete outside an exact resource bundle")
		}
		if err := root.RemoveAll(clean); err != nil {
			return 0, err
		}
		// OME-Zarr bundles can contain millions of chunks. Use the catalog's
		// bounded size accounting instead of walking the tree once to count and
		// retaining an inode key per chunk before RemoveAll walks it again.
		if directorySizeHint < 0 {
			directorySizeHint = 0
		}
		return directorySizeHint, nil
	}
	var removeErr error
	for attempt := 0; attempt < 2; attempt++ {
		removeErr = root.Remove(clean)
		if removeErr == nil {
			return accounting.add(clean, info), nil
		}
		if errors.Is(removeErr, os.ErrNotExist) {
			return 0, nil
		}
	}
	return 0, removeErr
}

func scanOwnedDerivativeNames(derived *os.Root, matcher *regexp.Regexp) ([]string, error) {
	directory, err := derived.Open(".")
	if err != nil {
		return nil, err
	}
	defer directory.Close()
	owned := []string{}
	for {
		entries, readErr := directory.ReadDir(128)
		for _, entry := range entries {
			if matcher.MatchString(entry.Name()) {
				owned = append(owned, entry.Name())
			}
		}
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			return nil, readErr
		}
	}
	sort.Strings(owned)
	return owned, nil
}

func removeOwnedAnalysisStagingFiles(
	root *os.Root,
	resourceID string,
	sourceRelative string,
	accounting *reclaimedFileAccounting,
) (int64, error) {
	if sourceRelative == "" {
		return 0, nil
	}
	matcher, err := analysisStagingNameMatcher(resourceID)
	if err != nil {
		return 0, err
	}
	parent := filepath.Dir(sourceRelative)
	if parent == "" {
		parent = "."
	}
	parentRoot, err := root.OpenRoot(parent)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return 0, nil
		}
		return 0, err
	}
	defer parentRoot.Close()
	owned, err := scanOwnedDerivativeNames(parentRoot, matcher)
	if err != nil {
		return 0, err
	}
	var freed int64
	for _, name := range owned {
		removed, removeErr := removeRootEntry(parentRoot, name, false, accounting, 0)
		freed += removed
		if removeErr != nil {
			return freed, removeErr
		}
	}
	if err := SyncDirectory(parentRoot); err != nil {
		return freed, err
	}
	return freed, nil
}

// scanOwnedDerivativeNamesForResources inventories the flat derived directory
// once for an entire claimed batch. Callers hold every resource lifecycle lock
// in the batch while this runs, so no matching publisher can appear between
// inventory and cleanup.
func scanOwnedDerivativeNamesForResources(root *os.Root, resourceIDs []string) (map[string][]string, error) {
	owned := make(map[string][]string, len(resourceIDs))
	matchers := make(map[string]*regexp.Regexp, len(resourceIDs))
	for _, resourceID := range resourceIDs {
		matcher, err := derivativeNameMatcher(resourceID)
		if err != nil {
			return nil, err
		}
		matchers[resourceID] = matcher
		owned[resourceID] = nil
	}
	derived, err := root.OpenRoot(DerivedDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return owned, nil
		}
		return nil, err
	}
	defer derived.Close()
	directory, err := derived.Open(".")
	if err != nil {
		return nil, err
	}
	defer directory.Close()
	for {
		entries, readErr := directory.ReadDir(256)
		for _, entry := range entries {
			name := entry.Name()
			candidateNames := []string{name}
			if strings.HasPrefix(name, ".") {
				// A leading dot can belong to a canonical resource ID, or it
				// can be the publisher's temporary-file prefix. Try both
				// interpretations and let the exact filename grammar decide.
				candidateNames = append(candidateNames, strings.TrimPrefix(name, "."))
			}
		entryCandidates:
			for _, candidateName := range candidateNames {
				for _, marker := range []string{"__pyramid", "__nifti", "__scene3d", "__video"} {
					searchFrom := 0
					for searchFrom < len(candidateName) {
						index := strings.Index(candidateName[searchFrom:], marker)
						if index < 0 {
							break
						}
						end := searchFrom + index
						resourceID := candidateName[:end]
						if matcher, ok := matchers[resourceID]; ok && matcher.MatchString(name) {
							owned[resourceID] = append(owned[resourceID], name)
							break entryCandidates
						}
						searchFrom = end + len(marker)
					}
				}
			}
		}
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			return nil, readErr
		}
	}
	for resourceID := range owned {
		sort.Strings(owned[resourceID])
	}
	return owned, nil
}

func preflightResourceNamespace(root *os.Root, sourceRelative string) error {
	directories := []string{DerivedDir, metaDir}
	if strings.HasPrefix(sourceRelative, BundlesDir+string(filepath.Separator)) {
		directories = append(directories, BundlesDir)
	}
	for _, name := range directories {
		child, err := root.OpenRoot(name)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return fmt.Errorf("preflight resource namespace %q: %w", name, err)
		}
		if err := child.Close(); err != nil {
			return err
		}
	}
	return nil
}

// removeOwnedResourceNamespace removes only paths derived from trusted catalog
// identity and the exact producer filename grammar. It never reads deletion
// targets from a manifest. The caller must hold the resource lifecycle lock
// since before it scanned for the derivatives.
func removeOwnedResourceNamespace(
	root *os.Root,
	resourceID string,
	sourceRelative string,
	ownedDerivativeNames []string,
	sourceSizeHint int64,
	finalizeDerivation bool,
) (int64, error) {
	matcher, err := derivativeNameMatcher(resourceID)
	if err != nil {
		return 0, err
	}
	bundleRoot, err := resourceBundleRelativeRoot(resourceID)
	if err != nil {
		return 0, err
	}
	if err := preflightResourceNamespace(root, sourceRelative); err != nil {
		return 0, err
	}
	accounting := newReclaimedFileAccounting()
	var freed int64
	var errs []error
	var sourceRemoveName string
	var sourceIsBundle bool

	if sourceRelative != "" {
		sourceRelative, err = cleanRelativePath(sourceRelative)
		if err != nil {
			return 0, err
		}
		sourceRemoveName = sourceRelative
		if sourceRelative == bundleRoot || strings.HasPrefix(sourceRelative, bundleRoot+string(filepath.Separator)) {
			sourceRemoveName = bundleRoot
			sourceIsBundle = true
		}
	}

	derived, openErr := root.OpenRoot(DerivedDir)
	if openErr != nil {
		if !errors.Is(openErr, os.ErrNotExist) {
			errs = append(errs, fmt.Errorf("open derivative directory: %w", openErr))
		}
	} else {
		for _, name := range legacyTopLevelNiftiSidecarNames(resourceID, sourceRelative) {
			removed, removeErr := removeRootEntry(derived, name, false, accounting, 0)
			freed += removed
			if removeErr != nil {
				errs = append(errs, fmt.Errorf("remove legacy NIfTI sidecar %q: %w", name, removeErr))
			}
		}
		manifestName := resourceID + "__pyramid.manifest.json"
		removed, removeErr := removeRootEntry(derived, manifestName, false, accounting, 0)
		freed += removed
		if removeErr != nil {
			errs = append(errs, fmt.Errorf("remove derivative manifest: %w", removeErr))
		}
		if syncErr := SyncDirectory(derived); syncErr != nil {
			errs = append(errs, fmt.Errorf("sync derivative manifest removal: %w", syncErr))
		}
		if len(errs) == 0 {
			for _, name := range ownedDerivativeNames {
				if name == manifestName {
					continue
				}
				if !matcher.MatchString(name) {
					errs = append(errs, fmt.Errorf("derivative inventory contains unowned name %q", name))
					continue
				}
				removed, removeErr := removeRootEntry(
					derived,
					name,
					ownedScene3dDerivativeDirectoryName(resourceID, name),
					accounting,
					0,
				)
				freed += removed
				if removeErr != nil {
					errs = append(errs, fmt.Errorf("remove derivative %q: %w", name, removeErr))
				}
			}
		}
		if syncErr := SyncDirectory(derived); syncErr != nil {
			errs = append(errs, fmt.Errorf("sync derivative cleanup: %w", syncErr))
		}
		if closeErr := derived.Close(); closeErr != nil {
			errs = append(errs, closeErr)
		}
	}
	if len(errs) == 0 && sourceRelative != "" {
		removed, removeErr := removeOwnedAnalysisStagingFiles(
			root,
			resourceID,
			sourceRelative,
			accounting,
		)
		freed += removed
		if removeErr != nil {
			errs = append(errs, fmt.Errorf("remove analysis publication staging files: %w", removeErr))
		}
	}
	// Remove the authoritative source only after every derivative cleanup step
	// has succeeded. A no-catalog deletion can then always be retried from the
	// still-discoverable source when an unexpected derivative blocks cleanup.
	if len(errs) == 0 && sourceRemoveName != "" {
		removed, removeErr := removeRootEntry(root, sourceRemoveName, sourceIsBundle, accounting, sourceSizeHint)
		freed += removed
		if removeErr != nil {
			errs = append(errs, fmt.Errorf("remove source: %w", removeErr))
		}
		if syncErr := SyncDirectory(root); syncErr != nil {
			errs = append(errs, fmt.Errorf("sync upload root after source removal: %w", syncErr))
		}
		if sourceIsBundle {
			if syncErr := syncRootChildDirectory(root, BundlesDir); syncErr != nil {
				errs = append(errs, fmt.Errorf("sync bundle directory after source removal: %w", syncErr))
			}
		}
	}

	// Metadata and the deletion intent are no-catalog ownership records. The
	// intent is removed last so a partial metadata cleanup remains retryable.
	if len(errs) == 0 {
		removed, removeErr := removeRootEntry(
			root,
			filepath.Join(metaDir, resourceID+".json"),
			false,
			accounting,
			0,
		)
		freed += removed
		if removeErr != nil {
			errs = append(errs, fmt.Errorf("remove upload metadata: %w", removeErr))
		}
	}
	if len(errs) == 0 {
		removed, removeErr := removeRootEntry(
			root,
			adoption{ResourceID: resourceID}.note(),
			false,
			accounting,
			0,
		)
		freed += removed
		if removeErr != nil {
			errs = append(errs, fmt.Errorf("remove catalog reconciliation intent: %w", removeErr))
		}
	}
	if len(errs) == 0 {
		removed, removeErr := removeRootEntry(
			root,
			filepath.Join(metaDir, resourceDeletionIntentName(resourceID)),
			false,
			accounting,
			0,
		)
		freed += removed
		if removeErr != nil {
			errs = append(errs, fmt.Errorf("remove upload deletion intent: %w", removeErr))
		}
	}
	if len(errs) == 0 {
		if syncErr := syncRootChildDirectory(root, metaDir); syncErr != nil {
			errs = append(errs, fmt.Errorf("sync upload metadata removal: %w", syncErr))
		}
	}
	if len(errs) == 0 && finalizeDerivation {
		stagingRoot, stagingErr := resourceStagingRelativeRoot(resourceID)
		if stagingErr != nil {
			errs = append(errs, stagingErr)
		} else {
			removed, removeErr := removeRootEntry(root, stagingRoot, true, accounting, 0)
			freed += removed
			if removeErr != nil {
				errs = append(errs, fmt.Errorf("remove resource publication staging: %w", removeErr))
			}
			if syncErr := syncRootChildDirectory(root, resourceStagingDir); syncErr != nil {
				errs = append(errs, fmt.Errorf("sync publication staging removal: %w", syncErr))
			}
		}
	}
	if len(errs) == 0 && finalizeDerivation {
		if err := removeResourceDerivationLocks(root, resourceID); err != nil {
			errs = append(errs, fmt.Errorf("remove resource derivation locks: %w", err))
		}
	}
	return freed, errors.Join(errs...)
}
