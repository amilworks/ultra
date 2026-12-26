package resources

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDerivativeNameMatcherUsesExactOwnedGrammar(t *testing.T) {
	t.Parallel()
	matcher, err := derivativeNameMatcher("file_a")
	if err != nil {
		t.Fatal(err)
	}
	digest := strings.Repeat("a", 64)
	positives := []string{
		"file_a__pyramid.tif",
		"file_a__pyramid.tif.transcode.ome.tif",
		"file_a__pyramid.failed",
		"file_a__pyramid.manifest.json",
		"file_a__pyramid.sha256-" + digest + ".tif",
		".file_a__pyramid.tmp-abcdefgh.tif",
		".file_a__pyramid.tmp-abcdefgh.tif.transcode.ome.tif",
		".file_a__pyramid.manifest.json.tmp-abcdefgh",
		".file_a__pyramid.manifest.json.rollback-abcdefgh",
		".file_a__pyramid.sha256-" + digest + ".tif.publish-0123456789abcdef01234567",
		".file_a__pyramid.sha256-" + digest + ".tif.recovery-0123456789abcdef01234567",
		".file_a__pyramid.failed.abcdefgh",
		"file_a__nifti.sha256-" + digest + ".nii",
		"file_a__nifti.sha256-" + digest + ".nii.tmp",
		".file_a__nifti.tmp-0123456789abcdef01234567.nii",
		"file_a__scene3d.sha256-" + digest,
		"file_a__scene3d.sha256-" + digest + ".failed",
		".file_a__scene3d.sha256-" + digest + ".tmp-abcdefgh",
		".file_a__scene3d.sha256-" + digest + ".failed.abcdefgh",
		"file_a__scene3d.v2.sha256-" + digest,
		"file_a__scene3d.v2.sha256-" + digest + ".failed",
		".file_a__scene3d.v2.sha256-" + digest + ".tmp-abcdefgh",
		".file_a__scene3d.v2.sha256-" + digest + ".failed.abcdefgh",
		"file_a__scene3d.v3.sha256-" + digest,
		"file_a__scene3d.v3.sha256-" + digest + ".failed",
		".file_a__scene3d.v3.sha256-" + digest + ".tmp-abcdefgh",
		".file_a__scene3d.v3.sha256-" + digest + ".failed.abcdefgh",
		"file_a__scene3d.v5.sha256-" + digest,
		"file_a__scene3d.v5.sha256-" + digest + ".failed",
		".file_a__scene3d.v5.sha256-" + digest + ".tmp-abcdefgh",
		".file_a__scene3d.v5.sha256-" + digest + ".failed.abcdefgh",
	}
	for _, name := range positives {
		if !matcher.MatchString(name) {
			t.Errorf("owned derivative %q did not match", name)
		}
	}
	negatives := []string{
		"file_a__pyramid_shadow.tif",
		"file_ab__pyramid.tif",
		"file_a__pyramid.sha256-" + strings.Repeat("g", 64) + ".tif",
		".file_a__pyramid.sha256-" + digest + ".tif.publish-short",
		"file_a__nifti.nii",
		"file_a__nifti.sha256-" + strings.Repeat("g", 64) + ".nii",
		"file_ab__nifti.sha256-" + digest + ".nii",
		"file_ab__scene3d.sha256-" + digest,
		"file_a__scene3d.sha256-" + strings.Repeat("g", 64),
		"file_a__scene3d.sha256-" + digest + ".tmp-abcdefgh",
		"file_a__scene3d.sha256-" + digest + ".manifest.json",
		"../file_a__pyramid.tif",
		resourceLifecycleLockName("file_a"),
		".file_a__pyramid.work.lock",
		".file_a__nifti.work.lock",
		".file_a__scene3d.work.lock",
		".file_a__video.work.lock",
	}
	for _, name := range negatives {
		if matcher.MatchString(name) {
			t.Errorf("near-miss derivative %q unexpectedly matched", name)
		}
	}
	for _, resourceID := range []string{".", ".."} {
		if _, err := derivativeNameMatcher(resourceID); err == nil {
			t.Errorf("derivative matcher accepted special path component %q", resourceID)
		}
		if _, err := resourceBundleRelativeRoot(resourceID); err == nil {
			t.Errorf("bundle target accepted special path component %q", resourceID)
		}
	}
}

func TestVideoDerivativeNamesAreOwnedByResource(t *testing.T) {
	t.Parallel()

	digest := strings.Repeat("b", 64)
	matcher, err := derivativeNameMatcher("file_stack")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"file_stack__video." + digest + ".mp4",
		"file_stack__video." + digest + ".manifest.json",
		"file_stack__video." + digest + ".progress.json",
		".file_stack__video." + digest + ".tmp-abcdef12.mp4",
		".file_stack__video." + digest + ".queued.json.tmp-abcdef12",
	} {
		if !matcher.MatchString(name) {
			t.Fatalf("video derivative %q is not cleanup-owned", name)
		}
	}
	if matcher.MatchString("file_stack_neighbor__video." + digest + ".mp4") {
		t.Fatal("matcher claimed a neighboring resource video")
	}
}

func TestScanOwnedDerivativeNamesForResourcesInventoriesBatchOnce(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	if err := os.MkdirAll(filepath.Join(rootPath, DerivedDir), 0o755); err != nil {
		t.Fatal(err)
	}
	digest := strings.Repeat("d", 64)
	want := map[string][]string{
		"file_a": {
			".file_a__pyramid.failed.abcdefgh",
			"file_a__pyramid.sha256-" + digest + ".tif",
			"file_a__scene3d.sha256-" + digest,
			"file_a__scene3d.v2.sha256-" + digest,
			"file_a__scene3d.v3.sha256-" + digest,
			"file_a__scene3d.v5.sha256-" + digest,
		},
		"file_a__pyramid_beta": {
			"file_a__pyramid_beta__pyramid.manifest.json",
		},
	}
	for _, names := range want {
		for _, name := range names {
			if err := os.WriteFile(filepath.Join(rootPath, DerivedDir, name), []byte(name), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := os.WriteFile(filepath.Join(rootPath, DerivedDir, "file_a__pyramid_shadow.tif"), []byte("neighbor"), 0o644); err != nil {
		t.Fatal(err)
	}
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	got, err := scanOwnedDerivativeNamesForResources(root, []string{"file_a", "file_a__pyramid_beta"})
	if err != nil {
		t.Fatal(err)
	}
	for resourceID, names := range want {
		if fmt.Sprint(got[resourceID]) != fmt.Sprint(names) {
			t.Fatalf("inventory[%s] = %v, want %v", resourceID, got[resourceID], names)
		}
	}
}

func TestOwnedDerivativeHardLinksCountReclaimedBytesOnce(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const resourceID = "file_hardlink"
	derived := filepath.Join(root, DerivedDir)
	if err := os.MkdirAll(derived, 0o755); err != nil {
		t.Fatal(err)
	}
	digest := strings.Repeat("d", 64)
	artifact := filepath.Join(derived, resourceID+"__pyramid.sha256-"+digest+".tif")
	payload := []byte("one physical artifact")
	if err := os.WriteFile(artifact, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, suffix := range []string{"publish", "recovery"} {
		link := filepath.Join(derived, "."+resourceID+"__pyramid.sha256-"+digest+".tif."+suffix+"-0123456789abcdef01234567")
		if err := os.Link(artifact, link); err != nil {
			t.Fatal(err)
		}
	}
	uploadRoot, err := os.OpenRoot(root)
	if err != nil {
		t.Fatal(err)
	}
	defer uploadRoot.Close()
	lock, err := AcquireLock(context.Background(), uploadRoot, resourceID, "")
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Release()
	if freed := removeNamespace(t, uploadRoot, resourceID, ""); freed != int64(len(payload)) {
		t.Fatalf("hard-linked reclaimed bytes = %d, want %d", freed, len(payload))
	}
}

// removeNamespace does for one file what a pass does for each of its batch.
func removeNamespace(t *testing.T, root *os.Root, resourceID, source string) int64 {
	t.Helper()
	derivatives, err := scanOwnedDerivativeNamesForResources(root, []string{resourceID})
	if err != nil {
		t.Fatal(err)
	}
	freed, err := removeOwnedResourceNamespace(root, resourceID, source, derivatives[resourceID], 0, false)
	if err != nil {
		t.Fatal(err)
	}
	return freed
}

func TestOwnedScene3dDerivativeDirectoriesAreReclaimedExactly(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	const resourceID = "file_scene"
	digest := strings.Repeat("c", 64)
	derivedPath := filepath.Join(rootPath, DerivedDir)
	if err := os.MkdirAll(derivedPath, 0o755); err != nil {
		t.Fatal(err)
	}
	ownedNames := make([]string, 0, 8)
	for _, version := range []string{"", ".v2", ".v3"} {
		ownedDirectory := resourceID + "__scene3d" + version + ".sha256-" + digest
		ownedTemporary := "." + ownedDirectory + ".tmp-abcdefgh"
		for _, directory := range []string{ownedDirectory, ownedTemporary} {
			path := filepath.Join(derivedPath, directory)
			if err := os.Mkdir(path, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(path, "chunk_00000.bin"), []byte("scene bytes"), 0o600); err != nil {
				t.Fatal(err)
			}
			ownedNames = append(ownedNames, directory)
		}
		ownedMarker := ownedDirectory + ".failed"
		ownedMarkerTemporary := "." + ownedMarker + ".abcdefgh"
		for _, name := range []string{ownedMarker, ownedMarkerTemporary} {
			if err := os.WriteFile(filepath.Join(derivedPath, name), []byte("failure"), 0o600); err != nil {
				t.Fatal(err)
			}
			ownedNames = append(ownedNames, name)
		}
	}
	ownedDirectory := resourceID + "__scene3d.sha256-" + digest
	neighborDirectory := "file_scene_neighbor__scene3d.sha256-" + digest
	if err := os.Mkdir(filepath.Join(derivedPath, neighborDirectory), 0o755); err != nil {
		t.Fatal(err)
	}
	nearMiss := ownedDirectory + ".manifest.json"
	if err := os.WriteFile(filepath.Join(derivedPath, nearMiss), []byte("not owned"), 0o600); err != nil {
		t.Fatal(err)
	}

	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	lock, err := AcquireLock(context.Background(), root, resourceID, "")
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Release()
	removeNamespace(t, root, resourceID, "")
	for _, name := range ownedNames {
		if _, err := os.Lstat(filepath.Join(derivedPath, name)); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("owned scene derivative %q remains: %v", name, err)
		}
	}
	for _, name := range []string{neighborDirectory, nearMiss} {
		if _, err := os.Lstat(filepath.Join(derivedPath, name)); err != nil {
			t.Fatalf("neighbor/near-miss %q was changed: %v", name, err)
		}
	}
}

func TestOwnedAnalysisPublicationStagingIsReclaimedExactly(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	const resourceID = "file_analysis_output"
	sourceRelative := filepath.Join("analysis", "job-a", "mask.tif")
	if err := os.MkdirAll(filepath.Join(rootPath, filepath.Dir(sourceRelative)), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rootPath, sourceRelative), []byte("mask"), 0o644); err != nil {
		t.Fatal(err)
	}
	ownedTemp := filepath.Join(
		rootPath,
		filepath.Dir(sourceRelative),
		"."+resourceID+"__analysis.tmp-abcdefgh",
	)
	neighborTemp := filepath.Join(
		rootPath,
		filepath.Dir(sourceRelative),
		".file_analysis_output_neighbor__analysis.tmp-abcdefgh",
	)
	for path, payload := range map[string]string{ownedTemp: "owned", neighborTemp: "neighbor"} {
		if err := os.WriteFile(path, []byte(payload), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	if freed := removeNamespace(t, root, resourceID, sourceRelative); freed != int64(len("mask")+len("owned")) {
		t.Fatalf("reclaimed bytes = %d, want source plus owned staging", freed)
	}
	if _, err := os.Stat(ownedTemp); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("owned analysis staging remains: %v", err)
	}
	if payload, err := os.ReadFile(neighborTemp); err != nil || string(payload) != "neighbor" {
		t.Fatalf("neighbor analysis staging changed: %q err=%v", payload, err)
	}
}
