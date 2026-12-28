package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func testFileSHA256(t *testing.T, path string) string {
	t.Helper()
	payload, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(payload)
	return hex.EncodeToString(digest[:])
}

// niftiVoxels reads one timepoint of a file with 16-bit codes.
func niftiVoxels(t *testing.T, path string, time int, identity niftiDecompressedSidecarIdentity) []uint16 {
	t.Helper()
	volume, err := openNiftiVolume(path, time, 0, identity)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = volume.Close() }()
	voxels, _, err := volume.Load()
	if err != nil {
		t.Fatal(err)
	}
	return imagingtest.Uint16s(voxels)
}

// unpackNow does what the server does in the background after somebody opened a packed time series.
func unpackNow(identity niftiDecompressedSidecarIdentity, source, sidecar string) error {
	return buildAndPublishDecompressedNiftiSidecar(
		context.Background(), identity.root, identity.resourceID, identity.sourceSHA256, source, sidecar,
	)
}

func TestNiftiDecompressSidecarServesRandomAccess(t *testing.T) {
	dir := t.TempDir()
	gz := filepath.Join(dir, "series.nii.gz")
	values := make([]uint16, 2*2*2*4) // 4 timepoints
	for i := range values {
		values[i] = uint16(i + 1)
	}
	imagingtest.WriteUint16Nifti(t, gz, 4, 2, 2, 2, 4, 1, values, true)
	identity := niftiDecompressedSidecarIdentity{
		root: dir, resourceID: "file_series", sourceSHA256: testFileSHA256(t, gz),
	}

	// No sidecar yet: streaming path still serves correctly.
	if readyDecompressedNiftiSidecar(identity) != "" {
		t.Fatalf("unexpected pre-existing sidecar")
	}

	dst, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		t.Fatal("valid sidecar identity was rejected")
	}
	if err := unpackNow(identity, gz, dst); err != nil {
		t.Fatalf("build sidecar: %v", err)
	}
	ready := readyDecompressedNiftiSidecar(identity)
	if ready != dst {
		t.Fatalf("sidecar not ready: %q", ready)
	}
	// The sidecar is the uncompressed volume (random-access friendly): its size
	// matches the raw NIfTI, larger than the gzipped source.
	rawInfo, _ := os.Stat(dst)
	gzInfo, _ := os.Stat(gz)
	if rawInfo.Size() <= gzInfo.Size() {
		t.Fatalf("sidecar size %d should exceed gzip size %d", rawInfo.Size(), gzInfo.Size())
	}

	// With the sidecar present, every timepoint serves via ReadAt and matches the
	// source data exactly.
	for ti := 0; ti < 4; ti++ {
		want := values[ti*8 : ti*8+8]
		if got := niftiVoxels(t, gz, ti, identity); !slices.Equal(got, want) {
			t.Fatalf("t=%d via sidecar = %v, want %v", ti, got, want)
		}
	}
}

func TestNiftiDecompressSidecarRejectsSymlinkPublicationPaths(t *testing.T) {
	dir := t.TempDir()
	gz := filepath.Join(dir, "series.nii.gz")
	values := []uint16{1, 2, 3, 4, 5, 6, 7, 8}
	imagingtest.WriteUint16Nifti(t, gz, 3, 2, 2, 2, 1, 1, values, true)
	identity := niftiDecompressedSidecarIdentity{
		root: dir, resourceID: "file_series_symlink", sourceSHA256: testFileSHA256(t, gz),
	}
	dst, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		t.Fatal("valid sidecar identity was rejected")
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	external := filepath.Join(dir, "external.nii")
	if err := os.WriteFile(external, []byte("do not replace"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, dst); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if ready := readyDecompressedNiftiSidecar(identity); ready != "" {
		t.Fatalf("symlink sidecar was treated as ready: %q", ready)
	}
	if err := unpackNow(identity, gz, dst); err == nil {
		t.Fatal("expected symlink sidecar destination to be rejected")
	}
	if got, err := os.ReadFile(external); err != nil || string(got) != "do not replace" {
		t.Fatalf("external destination changed: %q, err=%v", got, err)
	}

	if err := os.Remove(dst); err != nil {
		t.Fatal(err)
	}
	stage, err := niftiSidecarStageName(identity.resourceID)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, filepath.Join(filepath.Dir(dst), stage)); err != nil {
		t.Fatal(err)
	}
	// A link in the place of the unfinished copy is removed, not followed.
	if err := unpackNow(identity, gz, dst); err != nil {
		t.Fatalf("build sidecar beside a leftover link: %v", err)
	}
	if got, err := os.ReadFile(external); err != nil || string(got) != "do not replace" {
		t.Fatalf("external temporary destination changed: %q, err=%v", got, err)
	}
	if ready := readyDecompressedNiftiSidecar(identity); ready != dst {
		t.Fatalf("sidecar not ready: %q", ready)
	}
	if got := niftiVoxels(t, gz, 0, identity); !slices.Equal(got, values) {
		t.Fatalf("via sidecar = %v, want %v", got, values)
	}
}

func TestNiftiDecompressSidecarRejectsSymlinkedDerivedAncestor(t *testing.T) {
	root := t.TempDir()
	external := t.TempDir()
	gz := filepath.Join(root, "series.nii.gz")
	imagingtest.WriteUint16Nifti(t, gz, 3, 2, 2, 2, 1, 1, []uint16{1, 2, 3, 4, 5, 6, 7, 8}, true)
	identity := niftiDecompressedSidecarIdentity{
		root: root, resourceID: "file_series_ancestor", sourceSHA256: testFileSHA256(t, gz),
	}
	if err := os.Symlink(external, filepath.Join(root, resources.DerivedDir)); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	dst, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		t.Fatal("valid sidecar identity was rejected")
	}
	if ready := readyDecompressedNiftiSidecar(identity); ready != "" {
		t.Fatalf("symlinked derived ancestor was treated as ready: %q", ready)
	}
	if err := unpackNow(identity, gz, dst); err == nil {
		t.Fatal("expected symlinked derived ancestor to be rejected")
	}
	entries, err := os.ReadDir(external)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("external directory changed: %v", entries)
	}
}

func TestNiftiDecompressCannotPublishAfterResourceDeletion(t *testing.T) {
	root := t.TempDir()
	const resourceID = "file_nifti_delete"
	source := filepath.Join(root, resourceID+"__series.nii.gz")
	values := make([]uint16, 2*2*2*3)
	imagingtest.WriteUint16Nifti(t, source, 4, 2, 2, 2, 3, 1, values, true)
	identity := niftiDecompressedSidecarIdentity{
		root: root, resourceID: resourceID, sourceSHA256: testFileSHA256(t, source),
	}
	uploadRoot, err := os.OpenRoot(root)
	if err != nil {
		t.Fatal(err)
	}
	defer uploadRoot.Close()
	lock, err := resources.AcquireLock(context.Background(), uploadRoot, resourceID, "")
	if err != nil {
		t.Fatal(err)
	}
	maybeDecompressNiftiSidecar(root, resourceID, identity.sourceSHA256, source, 3)
	dst, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		t.Fatal("valid sidecar identity was rejected")
	}
	if err := uploadRoot.Remove(filepath.Base(source)); err != nil {
		_ = lock.Release()
		t.Fatal(err)
	}
	if err := uploadRoot.Remove(filepath.Join(".locks", "."+resourceID+"__pyramid.lock")); err != nil {
		_ = lock.Release()
		t.Fatal(err)
	}
	if err := lock.Release(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		_, inFlight := niftiDecompressInFlight.Load(dst)
		if !inFlight {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("decompression worker did not retire after source deletion")
		}
		time.Sleep(10 * time.Millisecond)
	}
	for _, path := range []string{dst, dst + ".tmp"} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("late NIfTI sidecar survived deletion: %s (err=%v)", path, err)
		}
	}
}

func TestNiftiDecompressionDoesNotBlockDeletionOrPublishLate(t *testing.T) {
	rootPath := t.TempDir()
	const resourceID = "file_nifti_race"
	sourceName := resourceID + "__series.nii.gz"
	source := filepath.Join(rootPath, sourceName)
	values := make([]uint16, 2*2*2*3)
	imagingtest.WriteUint16Nifti(t, source, 4, 2, 2, 2, 3, 1, values, true)
	digest := testFileSHA256(t, source)
	dst, ok := niftiDecompressedSidecarPath(niftiDecompressedSidecarIdentity{
		root: rootPath, resourceID: resourceID, sourceSHA256: digest,
	})
	if !ok {
		t.Fatal("valid sidecar identity was rejected")
	}
	copyStarted := make(chan struct{})
	releaseCopy := make(chan struct{})
	result := make(chan error, 1)
	go func() {
		result <- buildAndPublishDecompressedNiftiSidecarWithCopy(
			context.Background(),
			rootPath,
			resourceID,
			digest,
			source,
			dst,
			func(writer io.Writer, reader io.Reader) (int64, error) {
				close(copyStarted)
				<-releaseCopy
				return io.Copy(writer, reader)
			},
		)
	}()
	select {
	case <-copyStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("NIfTI decompression did not start")
	}
	mem := store.NewMemoryStore()
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: "nifti-user", StoragePath: sourceName,
	}); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := resources.New(rootPath, mem, nil).SoftDelete(context.Background(), domain.ResourceLifecycleMutationInput{
		ResourceID: resourceID, OwnerUserID: "nifti-user",
	}); err != nil {
		t.Fatalf("deletion waited on NIfTI decompression: %v", err)
	}

	close(releaseCopy)
	select {
	case err := <-result:
		if err == nil {
			t.Fatal("late NIfTI publisher unexpectedly succeeded")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("late NIfTI publisher did not retire")
	}
	entries, err := os.ReadDir(filepath.Join(rootPath, resources.DerivedDir))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("late NIfTI artifacts survived deletion: %v", entries)
	}
}

func TestNiftiPublicationRejectsReplacedStageGeneration(t *testing.T) {
	rootPath := t.TempDir()
	const resourceID = "file_nifti_stage_swap"
	sourceName := resourceID + "__series.nii.gz"
	source := filepath.Join(rootPath, sourceName)
	values := make([]uint16, 2*2*2*3)
	imagingtest.WriteUint16Nifti(t, source, 4, 2, 2, 2, 3, 1, values, true)
	digest := testFileSHA256(t, source)
	destinationName := resourceID + "__nifti.sha256-" + digest + ".nii"
	uploadRoot, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer uploadRoot.Close()
	stage, err := buildDecompressedNiftiStage(
		context.Background(), uploadRoot, resourceID, sourceName, digest, destinationName, io.Copy,
	)
	if err != nil {
		t.Fatal(err)
	}
	stagePath := filepath.Join(rootPath, resources.DerivedDir, stage.name)
	stageInfo, err := os.Stat(stagePath)
	if err != nil {
		t.Fatal(err)
	}
	replacement := filepath.Join(rootPath, "unrelated-stage")
	if err := os.WriteFile(replacement, make([]byte, stageInfo.Size()), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, stagePath); err != nil {
		t.Fatal(err)
	}

	err = publishDecompressedNiftiStage(
		context.Background(), uploadRoot, resourceID, sourceName, stage,
	)
	if err == nil || !strings.Contains(err.Error(), "stage changed") {
		t.Fatalf("publication error = %v, want replaced generation rejected", err)
	}
	for _, path := range []string{
		stagePath,
		filepath.Join(rootPath, resources.DerivedDir, destinationName),
	} {
		if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("replaced stage survived at %q: %v", path, err)
		}
	}
}

func TestNiftiPublicationAcceptsOwnedStageRename(t *testing.T) {
	rootPath := t.TempDir()
	const resourceID = "file_nifti_owned_stage"
	sourceName := resourceID + "__series.nii.gz"
	source := filepath.Join(rootPath, sourceName)
	values := make([]uint16, 2*2*2*3)
	imagingtest.WriteUint16Nifti(t, source, 4, 2, 2, 2, 3, 1, values, true)
	digest := testFileSHA256(t, source)
	destinationName := resourceID + "__nifti.sha256-" + digest + ".nii"
	uploadRoot, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer uploadRoot.Close()
	stage, err := buildDecompressedNiftiStage(
		context.Background(), uploadRoot, resourceID, sourceName, digest, destinationName, io.Copy,
	)
	if err != nil {
		t.Fatal(err)
	}
	if err := publishDecompressedNiftiStage(
		context.Background(), uploadRoot, resourceID, sourceName, stage,
	); err != nil {
		t.Fatalf("publish untampered NIfTI stage: %v", err)
	}
	if info, err := os.Stat(filepath.Join(rootPath, resources.DerivedDir, destinationName)); err != nil || !info.Mode().IsRegular() {
		t.Fatalf("published NIfTI sidecar: info=%v err=%v", info, err)
	}
}

func TestNiftiStageBuildRejectsPathReplacementBeforeAdoption(t *testing.T) {
	rootPath := t.TempDir()
	const resourceID = "file_nifti_stage_adoption_swap"
	sourceName := resourceID + "__series.nii.gz"
	source := filepath.Join(rootPath, sourceName)
	values := make([]uint16, 2*2*2*3)
	imagingtest.WriteUint16Nifti(t, source, 4, 2, 2, 2, 3, 1, values, true)
	digest := testFileSHA256(t, source)
	destinationName := resourceID + "__nifti.sha256-" + digest + ".nii"
	uploadRoot, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer uploadRoot.Close()
	stageName, err := niftiSidecarStageName(resourceID)
	if err != nil {
		t.Fatal(err)
	}
	stagePath := filepath.Join(rootPath, resources.DerivedDir, stageName)

	_, err = buildDecompressedNiftiStage(
		context.Background(),
		uploadRoot,
		resourceID,
		sourceName,
		digest,
		destinationName,
		func(writer io.Writer, reader io.Reader) (int64, error) {
			written, copyErr := io.Copy(writer, reader)
			if copyErr != nil {
				return written, copyErr
			}
			replacement := filepath.Join(rootPath, "replacement-before-adoption")
			if err := os.WriteFile(replacement, []byte("replacement"), 0o600); err != nil {
				return written, err
			}
			return written, os.Rename(replacement, stagePath)
		},
	)
	if err == nil || !strings.Contains(err.Error(), "stage changed after writing") {
		t.Fatalf("stage build error = %v, want path replacement rejected", err)
	}
	if _, err := os.Lstat(stagePath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("replaced stage survived failed adoption: %v", err)
	}
}

func TestNiftiDecompressedSidecarDoesNotAliasNestedResource(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	nestedRoot := filepath.Join(root, "analysis", "job")
	if err := os.MkdirAll(filepath.Join(nestedRoot, resources.DerivedDir), 0o755); err != nil {
		t.Fatal(err)
	}
	gz := filepath.Join(nestedRoot, "foo.nii.gz")
	legacyCollision := filepath.Join(nestedRoot, resources.DerivedDir, "foo.nii")
	ownedValues := []uint16{1, 2, 3, 4, 5, 6, 7, 8}
	otherValues := []uint16{900, 901, 902, 903, 904, 905, 906, 907}
	imagingtest.WriteUint16Nifti(t, gz, 3, 2, 2, 2, 1, 1, ownedValues, true)
	imagingtest.WriteUint16Nifti(t, legacyCollision, 3, 2, 2, 2, 1, 1, otherValues, false)
	identity := niftiDecompressedSidecarIdentity{
		root: root, resourceID: "file_nested_gzip", sourceSHA256: testFileSHA256(t, gz),
	}
	dst, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		t.Fatal("valid sidecar identity was rejected")
	}
	if dst == legacyCollision {
		t.Fatal("resource-bound sidecar aliases the nested resource")
	}
	if got := niftiVoxels(t, gz, 0, identity); !slices.Equal(got, ownedValues) {
		t.Fatalf("gzip source rendered through unrelated resource: got %v want %v", got, ownedValues)
	}
	if err := unpackNow(identity, gz, dst); err != nil {
		t.Fatal(err)
	}
	if got := niftiVoxels(t, gz, 0, identity); !slices.Equal(got, ownedValues) {
		t.Fatalf("resource-bound sidecar = %v, want %v", got, ownedValues)
	}
	if got := niftiVoxels(t, legacyCollision, 0, niftiDecompressedSidecarIdentity{}); !slices.Equal(got, otherValues) {
		t.Fatalf("nested resource changed: got %v want %v", got, otherValues)
	}
}

func TestNiftiViewerManifestEmitsOrientationAndRescale(t *testing.T) {
	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{Version: "test", Store: store.NewMemoryStore(), UploadRoot: uploadRoot})
	header := imagingtest.Nifti1{
		Width: 2, Height: 2, Depth: 2, SformCode: 1, SclSlope: 1, SclInter: -1024, XYZTUnits: 2,
		Srow: [12]float32{2, 0, 0, -90, 0, 2, 0, -126, 0, 0, 2, -72},
	}.Bytes()
	fileID := writeTestUploadFile(t, uploadRoot, "ct.nii", header)
	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	req.Header.Set("X-Ultra-User-Id", "test-user")
	req.Header.Set("X-Ultra-Org-Id", "test-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Metadata struct {
			OrientationCode     string      `json:"orientation_code"`
			RescaleIntercept    float64     `json:"rescale_intercept"`
			RescaleSlope        float64     `json:"rescale_slope"`
			PhysicalSpacingUnit string      `json:"physical_spacing_unit"`
			Affine              [][]float64 `json:"affine"`
			IntensityStatsPhys  struct {
				Min float64 `json:"min"`
			} `json:"intensity_stats_physical"`
		} `json:"metadata"`
		Viewer struct {
			Orientation struct {
				Frame      string `json:"frame"`
				Convention string `json:"convention"`
				Code       string `json:"code"`
				Known      bool   `json:"known"`
			} `json:"orientation"`
			DisplayCapabilities []string `json:"display_capabilities"`
		} `json:"viewer"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if resp.Metadata.OrientationCode != "RAS" {
		t.Fatalf("orientation_code = %q, want RAS", resp.Metadata.OrientationCode)
	}
	if resp.Metadata.RescaleIntercept != -1024 || resp.Metadata.RescaleSlope != 1 {
		t.Fatalf("rescale = %v/%v, want 1/-1024", resp.Metadata.RescaleSlope, resp.Metadata.RescaleIntercept)
	}
	if resp.Metadata.PhysicalSpacingUnit != "mm" {
		t.Fatalf("unit = %q, want mm", resp.Metadata.PhysicalSpacingUnit)
	}
	if len(resp.Metadata.Affine) != 4 || resp.Metadata.Affine[0][0] != 2 || resp.Metadata.Affine[3][3] != 1 {
		t.Fatalf("affine = %v", resp.Metadata.Affine)
	}
	if resp.Viewer.Orientation.Frame != "patient" || resp.Viewer.Orientation.Convention != "neurological" || resp.Viewer.Orientation.Code != "RAS" || !resp.Viewer.Orientation.Known {
		t.Fatalf("orientation block = %+v", resp.Viewer.Orientation)
	}
	if !sliceContains(resp.Viewer.DisplayCapabilities, "orientation_markers") {
		t.Fatalf("missing orientation_markers capability: %v", resp.Viewer.DisplayCapabilities)
	}
}

func TestNiftiHistogramCountsTheRequestedTimepoint(t *testing.T) {
	t.Parallel()
	control := newImagingTest(t, "", "")
	path := filepath.Join(t.TempDir(), "series.nii")
	imagingtest.WriteUint16Nifti(t, path, 4, 2, 1, 1, 3, 1, []uint16{1, 2, 10, 20, 100, 200}, false)
	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	fileID := uploadNamedFileForProxyTest(t, control.router, "series.nii", content)
	for time, want := range map[string]uploadHistogramPayload{
		"0": {Min: 1, Max: 2, TimeIndex: 0}, "1": {Min: 10, Max: 20, TimeIndex: 1}, "2": {Min: 100, Max: 200, TimeIndex: 2},
		"9": {Min: 100, Max: 200, TimeIndex: 2}, // the last one, as for slices
	} {
		answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/histogram?t="+time, nil)
		var histogram uploadHistogramResponse
		if err := json.Unmarshal(answer.Body.Bytes(), &histogram); err != nil {
			t.Fatalf("t=%s: status = %d, body = %s", time, answer.Code, answer.Body)
		}
		if got := histogram.Histogram; got.Min != want.Min || got.Max != want.Max || got.TimeIndex != want.TimeIndex {
			t.Errorf("t=%s: histogram of time %d from %g to %g, want time %d from %g to %g",
				time, got.TimeIndex, got.Min, got.Max, want.TimeIndex, want.Min, want.Max)
		}
	}
}

// A volume that is larger than all volumes in flight may be together never fits. The header says so before a voxel is
// read: one of these files ends after its header.
func TestAVolumeAboveTheBudgetIsShownAsSlicesOnly(t *testing.T) {
	control := newImagingTest(t, "", "")
	header := imagingtest.Nifti1{}.Bytes()
	const width, height = 4096, 2048
	depth := scalarVolumeInFlightBudget.maxBytes/(width*height*2) + 1
	for index, dimension := range []uint16{width, height, uint16(depth)} {
		binary.LittleEndian.PutUint16(header[42+index*2:], dimension)
	}
	get := func(fileID, route string) *httptest.ResponseRecorder {
		return getAsOwner(t, control.router, "/v2/uploads/"+fileID+route, nil)
	}

	answer := get(uploadNamedFileForProxyTest(t, control.router, "header.nii", header), "/scalar-volume")
	if answer.Code != http.StatusRequestEntityTooLarge || answer.Header().Get("Retry-After") != "" {
		t.Errorf("scalar volume: status = %d, Retry-After = %q, body = %s", answer.Code, answer.Header().Get("Retry-After"), answer.Body)
	}

	fileID := uploadNamedFileForProxyTest(t, control.router, "large.nii", header)
	if err := os.Truncate(uploadedSourcePathForTest(t, control.root, fileID), 352+width*height*2*depth); err != nil {
		t.Fatal(err)
	}
	answer = get(fileID, "/viewer")
	var descriptor struct {
		ServiceURLs map[string]string `json:"service_urls"`
		Metadata    struct {
			Warnings []string `json:"warnings"`
		} `json:"metadata"`
		Viewer struct {
			ServiceURLs       map[string]string `json:"service_urls"`
			DefaultSurface    string            `json:"default_surface"`
			AvailableSurfaces []string          `json:"available_surfaces"`
		} `json:"viewer"`
	}
	if err := json.Unmarshal(answer.Body.Bytes(), &descriptor); err != nil || answer.Code != http.StatusOK {
		t.Fatalf("viewer: status = %d, body = %s", answer.Code, answer.Body)
	}
	if descriptor.ServiceURLs["scalar_volume"]+descriptor.Viewer.ServiceURLs["scalar_volume"] != "" ||
		!slices.Equal(descriptor.Viewer.AvailableSurfaces, []string{"2d", "mpr", "metadata"}) ||
		descriptor.Viewer.DefaultSurface != "2d" || len(descriptor.Metadata.Warnings) != 1 {
		t.Errorf("the viewer offers a volume that is never sent: %+v", descriptor)
	}
	if answer := get(fileID, "/slice?axis=z&z=3"); answer.Code != http.StatusOK {
		t.Errorf("slice: status = %d, body = %s", answer.Code, answer.Body)
	}
}

func TestNiftiWindowIsInPhysicalUnits(t *testing.T) {
	t.Parallel()
	ct := nifti.Geometry{DType: "uint16", SclSlope: 1, SclInter: -1024} // HU = code - 1024
	falling := nifti.Geometry{DType: "int16", SclSlope: -2}
	codes := nifti.Range{Min: 0, Max: 1000}
	for name, test := range map[string]struct {
		geometry  nifti.Geometry
		transform uploadPreviewTransform
		codes     nifti.Range
		want      nifti.Range
	}{
		"the values of the volume":        {ct, uploadPreviewTransform{}, codes, nifti.Range{Min: -1024, Max: -24}},
		"with a falling slope":            {falling, uploadPreviewTransform{}, codes, nifti.Range{Min: -2000, Max: 0}},
		"Hounsfield units as they are":    {ct, uploadPreviewTransform{WindowActive: true, WindowIsPhysical: true, WindowMin: 0, WindowMax: 80}, codes, nifti.Range{Min: 0, Max: 80}},
		"stored codes":                    {ct, uploadPreviewTransform{WindowActive: true, WindowMin: 1024, WindowMax: 1104}, codes, nifti.Range{Min: 0, Max: 80}},
		"stored codes and falling":        {falling, uploadPreviewTransform{WindowActive: true, WindowMin: 10, WindowMax: 20}, codes, nifti.Range{Min: -40, Max: -20}},
		"a window without a width":        {ct, uploadPreviewTransform{WindowActive: true, WindowMin: 5, WindowMax: 5}, codes, nifti.Range{Min: -1024, Max: -24}},
		"the full range is of the data":   {falling, uploadPreviewTransform{FullRange: true}, codes, nifti.Range{Min: -2000, Max: 0}},
		"of the type for a single value":  {ct, uploadPreviewTransform{FullRange: true}, nifti.Range{Min: 7, Max: 7}, nifti.Range{Min: -1024, Max: 65535 - 1024}},
		"and of the type for a few bytes": {nifti.Geometry{DType: "uint8", SclSlope: 1}, uploadPreviewTransform{FullRange: true}, nifti.Range{Min: 5, Max: 200}, nifti.Range{Min: 0, Max: 255}},
	} {
		got, err := niftiWindow(test.geometry, test.transform, func() (nifti.Range, error) { return test.codes, nil })
		if err != nil || got != test.want {
			t.Errorf("%s: window = %+v, error %v, want %+v", name, got, err, test.want)
		}
	}
}
