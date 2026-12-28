package httpapi

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/cifti"
)

// openCifti opens the file that a request asks for. It answers the request itself when that is not possible.
func (deps ServerDeps) openCifti(w http.ResponseWriter, r *http.Request) (*cifti.Matrix, bool) {
	_, record, path, ok := deps.resolveUploadServingRequest(w, r)
	if !ok {
		return nil, false
	}
	if imageFormatOf(record, path) != formatCifti {
		writeError(w, http.StatusUnsupportedMediaType, errors.New("not a CIFTI file"))
		return nil, false
	}
	matrix, err := cifti.Open(path)
	if err != nil {
		writeImageError(w, r, err)
		return nil, false
	}
	return matrix, true
}

func (deps ServerDeps) handleGetUploadCiftiCarpet(w http.ResponseWriter, r *http.Request) {
	matrix, ok := deps.openCifti(w, r)
	if !ok {
		return
	}
	defer matrix.Close()
	maxRows := int(clampInt64(parseInt64Query(r, "max_rows", cifti.CarpetMaxRows), 16, cifti.CarpetMaxRows))
	maxCols := int(clampInt64(parseInt64Query(r, "max_cols", cifti.CarpetMaxCols), 8, cifti.CarpetMaxCols))
	payload, err := matrix.Carpet(maxRows, maxCols)
	writeCiftiView(w, r, matrix, payload, err)
}

func (deps ServerDeps) handleGetUploadCiftiConnectivity(w http.ResponseWriter, r *http.Request) {
	matrix, ok := deps.openCifti(w, r)
	if !ok {
		return
	}
	defer matrix.Close()
	nodes := int(clampInt64(parseInt64Query(r, "nodes", cifti.ConnectivityMaxNodes), 8, cifti.ConnectivityMaxNodes))
	payload, err := matrix.Connectivity(nodes)
	writeCiftiView(w, r, matrix, payload, err)
}

func writeCiftiView(w http.ResponseWriter, r *http.Request, matrix *cifti.Matrix, payload map[string]any, err error) {
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	payload["cifti_type"] = matrix.Label
	writeJSON(w, http.StatusOK, payload)
}

// writeCiftiViewer returns the kind:"cifti" descriptor: what the file is, its
// matrix shape and structures, and which views (carpet / connectivity) apply.
func (deps ServerDeps) writeCiftiViewer(w http.ResponseWriter, record resourceRecord, path string) {
	meta, err := cifti.ReadMeta(path)
	if errors.Is(err, cifti.ErrCompressed) {
		deps.writeUndecodableViewer(w, record, "Compressed CIFTI files can't be shown. Unpack the file and upload it again to see its matrix.")
		return
	}
	if err != nil {
		deps.writeUndecodableViewer(w, record, "The matrix of this CIFTI file can't be read. Download the original to open it in a desktop tool.")
		return
	}
	fileIDSegment := url.PathEscape(record.FileID)
	views := []string{"carpet"}
	switch meta.Kind {
	case "timeseries":
		views = []string{"carpet", "connectivity"}
	case "connectivity":
		views = []string{"connectivity"}
	}
	structures := []map[string]any{}
	for _, s := range meta.Rows.Structures {
		structures = append(structures, map[string]any{"name": s.Name, "count": s.Count})
	}
	colAxis := map[string]any{"role": meta.Cols.Role, "size": meta.Cols.Size}
	if meta.Cols.Step > 0 {
		colAxis["step"] = meta.Cols.Step
		colAxis["unit"] = "s"
	}
	message := fmt.Sprintf(
		"CIFTI-2 %s — brain data on grayordinates (cortical-surface vertices + subcortical "+
			"voxels). Shown as its data matrix; the anatomical surface render needs Connectome "+
			"Workbench.", meta.Label,
	)
	writeJSON(w, http.StatusOK, map[string]any{
		"kind":          "cifti",
		"decodable":     true,
		"file_id":       record.FileID,
		"original_name": record.OriginalName,
		"format":        "cifti",
		"modality":      "connectivity",
		"cifti_type":    meta.Label,
		"views":         views,
		"rows":          meta.Rows.Size,
		"cols":          meta.Cols.Size,
		"structures":    structures,
		"column_axis":   colAxis,
		"service_urls": map[string]any{
			"carpet":       "/v2/uploads/" + fileIDSegment + "/cifti/carpet",
			"connectivity": "/v2/uploads/" + fileIDSegment + "/cifti/connectivity",
			"download":     "/v2/resources/" + fileIDSegment + "/download",
		},
		"message": message,
	})
}
