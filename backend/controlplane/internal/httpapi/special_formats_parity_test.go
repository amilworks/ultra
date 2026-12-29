package httpapi

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func readSharedJSON(t *testing.T, name string, target any) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "shared", name))
	if err != nil {
		t.Fatalf("read shared %s: %v", name, err)
	}
	if err := json.Unmarshal(raw, target); err != nil {
		t.Fatalf("parse shared %s: %v", name, err)
	}
}

// The Go special-format registry must match backend/shared/special_formats.json (the
// canonical spec the Python registry also mirrors). Adding a format = edit the JSON +
// both registries; this test fails on drift.
func TestSpecialFormatsParityWithSharedJSON(t *testing.T) {
	var spec struct {
		Formats []struct {
			ID         string   `json:"id"`
			Extensions []string `json:"extensions"`
			Shape      string   `json:"shape"`
			DirMarkers [][]struct {
				File        string   `json:"file"`
				NeedsListAt []string `json:"needs_list_at"`
				MaxBytes    int64    `json:"max_bytes"`
			} `json:"dir_markers"`
			Serve        string `json:"serve"`
			ResourceKind string `json:"resource_kind"`
		} `json:"formats"`
	}
	readSharedJSON(t, "special_formats.json", &spec)
	if len(spec.Formats) != len(specialFormats) {
		t.Fatalf("format count drift: json=%d go=%d", len(spec.Formats), len(specialFormats))
	}
	byID := map[string]specialFormat{}
	for _, sf := range specialFormats {
		byID[sf.ID] = sf
	}
	for _, f := range spec.Formats {
		sf, ok := byID[f.ID]
		if !ok {
			t.Fatalf("json format %q missing from Go registry", f.ID)
		}
		if got, want := join(sf.Extensions), join(f.Extensions); got != want {
			t.Errorf("%s extensions: go=%q json=%q", f.ID, got, want)
		}
		if sf.Shape != f.Shape || sf.Serve != f.Serve || sf.ResourceKind != f.ResourceKind {
			t.Errorf("%s shape/serve/kind drift: go=%v json=%v", f.ID, sf, f)
		}
		if got, want := fmt.Sprint(sf.DirMarkers), fmt.Sprint(f.DirMarkers); got != want {
			t.Errorf("%s dir_markers: go=%s json=%s", f.ID, got, want)
		}
	}
}

func TestDetectSpecialFormatByName(t *testing.T) {
	for _, name := range []string{"scan.ome.zarr", "scan.zarr", "scan.zarr_3"} {
		if sf := detectSpecialFormatByName(name); sf == nil || sf.ID != "ome-zarr" {
			t.Errorf("%q: expected ome-zarr, got %v", name, sf)
		}
	}
	if sf := detectSpecialFormatByName("scan.tif"); sf != nil {
		t.Errorf("scan.tif: expected nil, got %v", sf)
	}
}

// formatFolder is one of the example folders the Go and the Python detection both have to answer.
type formatFolder struct {
	Name   string                     `json:"name"`
	Files  map[string]json.RawMessage `json:"files"`
	Format string                     `json:"format"`
}

func sharedFormatFolders(t *testing.T) []formatFolder {
	t.Helper()
	var shared struct {
		Folders []formatFolder `json:"folders"`
	}
	readSharedJSON(t, "special_formats_cases.json", &shared)
	if len(shared.Folders) == 0 {
		t.Fatal("no shared folders")
	}
	return shared.Folders
}

func (folder formatFolder) write(t *testing.T, directory string) {
	t.Helper()
	for name, content := range folder.Files {
		text := []byte(content)
		var exact string
		if json.Unmarshal(content, &exact) == nil {
			text = []byte(exact)
		}
		writeFormatFile(t, filepath.Join(directory, filepath.FromSlash(name)), text)
	}
}

func writeFormatFile(t *testing.T, path string, content []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDetectSpecialFormatByDir(t *testing.T) {
	t.Parallel()
	for _, folder := range sharedFormatFolders(t) {
		t.Run(folder.Name, func(t *testing.T) {
			t.Parallel()
			directory := t.TempDir()
			folder.write(t, directory)
			got := ""
			if sf := detectSpecialFormatByDir(directory); sf != nil {
				got = sf.ID
			}
			if got != folder.Format {
				t.Errorf("format = %q, want %q", got, folder.Format)
			}
		})
	}
}

// Uploaders write zarr.json, and every list of resources reads it.
func TestDetectSpecialFormatByDirReadsOnlyASmallRegularFile(t *testing.T) {
	t.Parallel()
	limit := specialFormats[0].DirMarkers[1][0].MaxBytes
	metadata := func(size int64) []byte {
		text := `{"attributes":{"ome":{"multiscales":[{}]}}}`
		return []byte(text + strings.Repeat(" ", int(size)-len(text)))
	}

	directory := t.TempDir()
	file := filepath.Join(directory, "zarr.json")
	writeFormatFile(t, file, metadata(limit))
	if detectSpecialFormatByDir(directory) == nil {
		t.Errorf("a zarr.json of %d bytes, the limit, does not count", limit)
	}
	writeFormatFile(t, file, metadata(limit+1))
	if detectSpecialFormatByDir(directory) != nil {
		t.Errorf("a zarr.json of %d bytes, above the limit, counts", limit+1)
	}

	linked := t.TempDir()
	elsewhere := filepath.Join(t.TempDir(), "zarr.json")
	writeFormatFile(t, elsewhere, metadata(100))
	if err := os.Symlink(elsewhere, filepath.Join(linked, "zarr.json")); err != nil {
		t.Fatal(err)
	}
	if detectSpecialFormatByDir(linked) != nil {
		t.Error("a zarr.json that links out of the folder counts")
	}
}

func TestDirMarkerIsReadAgainOnlyIfItsFileChanged(t *testing.T) {
	t.Parallel()
	marker := specialFormats[0].DirMarkers[1][0]
	directory := t.TempDir()
	path := filepath.Join(directory, marker.File)

	writeFormatFile(t, path, []byte(`{"attributes":{"multiscales":[{}],"others":[]}}`))
	if !marker.isIn(directory) {
		t.Fatal("the file does not count")
	}
	other := marker
	other.NeedsListAt = []string{"attributes.others"}
	if other.isIn(directory) {
		t.Error("a marker got the answer to the question of another one")
	}

	// With a wrong answer in its place it shows that the file is not read again.
	file, generation, err := openRegularNoFollow(path)
	if err != nil {
		t.Fatal(err)
	}
	_ = file.Close()
	dirMarkerAnswers.put(fmt.Sprint(marker.NeedsListAt, generationCacheKey(path, generation)), false)
	if marker.isIn(directory) {
		t.Error("an unchanged file was read again")
	}
	writeFormatFile(t, path, []byte(`{"attributes":{"multiscales":[{}],"others":[{}]}}`))
	if !marker.isIn(directory) || !other.isIn(directory) {
		t.Error("a changed file still has its old answer")
	}
}

func TestDirectoryResourceIsStagedIfItsFormatIsRecognized(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for index, folder := range sharedFormatFolders(t) {
		// The name can change, the folder does not.
		for _, name := range []string{"scan.ome.zarr", "Embryo, day 3"} {
			resource := domain.ResourceRecord{
				ResourceID:   fmt.Sprintf("file_folder%d", index),
				OriginalName: name,
				ResourceKind: "image",
				CreatedAt:    domain.Now(),
			}
			resource.StoragePath = filepath.Join(bundlesDirName, resource.ResourceID, "scan.ome.zarr")
			folder.write(t, filepath.Join(root, resource.StoragePath))
			recognized := folder.Format != ""

			deps := ServerDeps{NgffServiceURL: "http://ngff.test"}
			record := deps.resourceRecordFromCatalog(root, resource)
			if record.StagedLocally != recognized || record.CacheReady != recognized {
				t.Errorf("%s as %q: staged=%v ready=%v, want %v",
					folder.Name, name, record.StagedLocally, record.CacheReady, recognized)
			}
			address, interaction := "", ""
			if recognized {
				address, interaction = "/v2/resources/"+resource.ResourceID+"/thumbnail", "z_scrub"
			}
			if record.HasThumbnail != recognized || record.ThumbnailURL != address ||
				record.ThumbnailInteraction != interaction {
				t.Errorf("%s as %q: thumbnail=%v at %q (%q), want %v",
					folder.Name, name, record.HasThumbnail, record.ThumbnailURL, record.ThumbnailInteraction, recognized)
			}

			// Without the service nobody draws it, but the files are there.
			record = ServerDeps{}.resourceRecordFromCatalog(root, resource)
			if record.StagedLocally != recognized || record.HasThumbnail {
				t.Errorf("%s as %q without the ngff service: staged=%v thumbnail=%v",
					folder.Name, name, record.StagedLocally, record.HasThumbnail)
			}
		}
	}
}

func TestNgffServiceUnavailableGuard(t *testing.T) {
	zarr := resourceRecord{OriginalName: "scan.ome.zarr"}
	plain := resourceRecord{OriginalName: "scan.tif"}

	// Configured: OME-Zarr serves via the ngff-service, and the unavailable guard is OFF.
	configured := ServerDeps{NgffServiceURL: "http://ngff.test"}
	if !configured.servesViaNgff(zarr, "scan.ome.zarr") {
		t.Fatal("ome-zarr should serve via ngff when configured")
	}
	if configured.ngffServiceUnavailable(zarr, "scan.ome.zarr") {
		t.Fatal("guard must be off when ngff is configured")
	}

	// Unconfigured: it can NOT serve via ngff; the guard fires for OME-Zarr so it is never handed
	// to libbioimage (which only returns a confusing empty (0,0,0) region for a directory store),
	// but stays off for a plain image libbioimage can decode.
	unconfigured := ServerDeps{NgffServiceURL: ""}
	if unconfigured.servesViaNgff(zarr, "scan.ome.zarr") {
		t.Fatal("ome-zarr cannot serve via ngff when unconfigured")
	}
	if !unconfigured.ngffServiceUnavailable(zarr, "scan.ome.zarr") {
		t.Fatal("guard must fire for an ome-zarr when ngff is unconfigured")
	}
	if unconfigured.ngffServiceUnavailable(plain, "scan.tif") {
		t.Fatal("guard must NOT fire for a plain libbioimage-decodable image")
	}
}

func join(xs []string) string {
	out := ""
	for i, x := range xs {
		if i > 0 {
			out += ","
		}
		out += x
	}
	return out
}
