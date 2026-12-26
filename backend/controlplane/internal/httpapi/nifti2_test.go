package httpapi

import (
	"bytes"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestCiftiDetection(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		file imagingtest.Nifti2
		want bool
	}{
		// A CIFTI dense timeseries: intent code 3002, trivial spatial dims, matrix in
		// the last dims.
		"matrix.nii": {imagingtest.Nifti2{Dim: []int64{1, 1, 1, 1, 1200, 91282}, IntentCode: 3002}, true},
		// Filename fallback (no intent code) still catches it.
		"scan.dscalar.nii": {imagingtest.Nifti2{Dim: []int64{1, 1, 1, 1, 5, 7}}, true},
		// A real NIfTI-2 spatial volume is NOT CIFTI.
		"brain.nii": {imagingtest.Nifti2{Dim: []int64{40, 48, 32}}, false},
	} {
		header, err := nifti.ReadHeader(bytes.NewReader(test.file.Bytes()))
		if err != nil {
			t.Fatal(err)
		}
		if got := niftiCiftiFromHeader(header, name); got != test.want {
			t.Errorf("%s: CIFTI = %v, want %v", name, got, test.want)
		}
	}
}

func TestCiftiPeekAndViewerDescriptor(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "rfMRI_REST1_LR_Atlas_hp2000_clean.dtseries.nii")
	header := imagingtest.Nifti2{
		Dim:        []int64{1, 1, 1, 1, 12, 34},
		DataType:   16,
		BitPix:     32,
		IntentCode: 3002,
	}.Bytes()
	if err := os.WriteFile(path, append(header, make([]byte, 12*34*4)...), 0o600); err != nil {
		t.Fatalf("write CIFTI fixture: %v", err)
	}
	if !niftiCiftiPeek(path, "rfMRI_REST1_LR_Atlas_hp2000_clean.dtseries.nii") {
		t.Fatalf("niftiCiftiPeek did not detect the CIFTI file")
	}

	// The viewer descriptor is kind:"cifti" (carpet/connectivity views). A
	// hand-built header has no CIFTI XML, so parseCiftiMeta degrades to the carpet
	// view; the richer type-aware descriptor is covered in cifti_test.go with real
	// nibabel fixtures.
	rec := httptest.NewRecorder()
	ServerDeps{}.writeCiftiViewer(rec, resourceRecord{FileID: "file_cifti", OriginalName: "rest.dtseries.nii"}, path)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d, want 200", rec.Code)
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode viewer body: %v", err)
	}
	if body["kind"] != "cifti" || body["decodable"] != true {
		t.Fatalf("viewer kind/decodable = %v/%v, want cifti/true", body["kind"], body["decodable"])
	}
	views, _ := body["views"].([]any)
	if len(views) == 0 {
		t.Fatalf("viewer must advertise at least one view, got %v", body["views"])
	}
	msg, _ := body["message"].(string)
	if !bytes.Contains([]byte(msg), []byte("CIFTI")) {
		t.Fatalf("viewer message not informative: %q", msg)
	}
}

// TestV2Nifti2VolumeAndCiftiViewer drives the real router: a NIfTI-2 spatial
// volume opens in the volume viewer; a CIFTI file returns the honest unsupported
// descriptor. Both previously failed the NIfTI-1-only header check.
func TestV2Nifti2VolumeAndCiftiViewer(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})

	upload := func(name string, data []byte) string {
		t.Helper()
		var body bytes.Buffer
		writer := multipart.NewWriter(&body)
		part, _ := writer.CreateFormFile("files", name)
		_, _ = part.Write(data)
		_ = writer.Close()
		req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
		req.Header.Set("Content-Type", writer.FormDataContentType())
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("upload %s: status=%d body=%s", name, rec.Code, rec.Body.String())
		}
		var resp struct {
			Uploaded []struct {
				FileID string `json:"file_id"`
			} `json:"uploaded"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil || len(resp.Uploaded) != 1 {
			t.Fatalf("upload %s: bad response %s", name, rec.Body.String())
		}
		return resp.Uploaded[0].FileID
	}
	viewer := func(fileID string) map[string]any {
		t.Helper()
		req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("viewer status=%d body=%s", rec.Code, rec.Body.String())
		}
		var out map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
			t.Fatalf("decode viewer: %v", err)
		}
		return out
	}

	volID := upload("brain_nifti2.nii", imagingtest.Nifti2{
		Dim: []int64{40, 48, 32}, SformCode: 1,
		Srow: [12]float64{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0},
	}.Bytes())
	vol := viewer(volID)
	axes, _ := vol["axis_sizes"].(map[string]any)
	if axes == nil || axes["X"] != float64(40) || axes["Y"] != float64(48) || axes["Z"] != float64(32) {
		t.Fatalf("NIfTI-2 volume axis_sizes = %v, want X40 Y48 Z32", axes)
	}

	ciftiID := upload("rest.dtseries.nii", append(imagingtest.Nifti2{
		Dim: []int64{1, 1, 1, 1, 100, 200}, DataType: 16, BitPix: 32, IntentCode: 3002,
	}.Bytes(), make([]byte, 100*200*4)...))
	cifti := viewer(ciftiID)
	if cifti["kind"] != "cifti" {
		t.Fatalf("CIFTI viewer kind = %v, want cifti", cifti["kind"])
	}
}
