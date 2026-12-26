package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func (deps ServerDeps) resolvedUploadRoot() (string, error) {
	root := strings.TrimSpace(deps.UploadRoot)
	if root == "" {
		root = "data/uploads"
	}
	return filepath.Abs(filepath.Clean(root))
}

func uploadImageHeaderMetadataForPath(path string, record resourceRecord) domain.JSONMap {
	if isNiftiUpload(record.OriginalName, record.ContentType) {
		geom, err := nifti.ReadGeometry(path)
		if err != nil {
			return nil
		}
		dimsOrder := geom.DimsOrder()
		return domain.JSONMap{
			"reader":                 "nifti-1",
			"width":                  float64(geom.Width),
			"height":                 float64(geom.Height),
			"depth":                  float64(geom.Depth),
			"time_count":             float64(geom.TimeCount),
			"channel_count":          float64(geom.ChannelCount),
			"dims_order":             dimsOrder,
			"array_shape":            intsAsJSONNumbers(geom.Shape(dimsOrder)),
			"array_dtype":            geom.DType,
			"bytes_per_voxel":        float64(geom.BytesPerVoxel),
			"physical_spacing":       domain.JSONMap{"x": geom.SpacingX, "y": geom.SpacingY, "z": geom.SpacingZ},
			"physical_spacing_unit":  geom.SpaceUnit,
			"voxel_offset":           float64(geom.VoxelOffset),
			"rescale_slope":          geom.SclSlope,
			"rescale_intercept":      geom.SclInter,
			"affine_method":          nifti.AffineMethod(geom.AffineCode),
			"content_type":           record.ContentType,
			"size_bytes":             float64(record.SizeBytes),
			"sha256":                 record.SHA256,
			"source_metadata_reader": "catalog_header",
		}
	}
	if record.ResourceKind != "image" && !strings.HasPrefix(strings.ToLower(strings.TrimSpace(record.ContentType)), "image/") {
		return nil
	}
	descriptor, err := uploadImageDescriptorForPath(path, record.ContentType)
	if err != nil {
		return nil
	}
	reader := "go-image"
	if descriptor.OME != nil {
		reader = "ome-tiff+xml+go-image"
	}
	header := domain.JSONMap{
		"reader":                 reader,
		"width":                  float64(descriptor.Width),
		"height":                 float64(descriptor.Height),
		"depth":                  float64(descriptor.Depth),
		"time_count":             float64(descriptor.TimeCount),
		"channel_count":          float64(descriptor.ChannelCount),
		"dims_order":             descriptor.DimsOrder,
		"array_shape":            intsAsJSONNumbers(descriptor.ArrayShape),
		"array_dtype":            descriptor.ArrayDType,
		"content_type":           record.ContentType,
		"size_bytes":             float64(record.SizeBytes),
		"sha256":                 record.SHA256,
		"source_metadata_reader": "catalog_header",
	}
	if descriptor.OME != nil {
		header["physical_spacing"] = descriptor.OME.Spacing()
		header["scene"] = descriptor.OME.SceneName
		header["scene_count"] = float64(positiveIntOr(descriptor.OME.SceneCount, 1))
		header["microscopy"] = domain.JSONMap{
			"channel_names":      append([]string(nil), descriptor.OME.ChannelNames...),
			"dimensions_present": descriptor.DimsOrder,
			"current_scene":      descriptor.OME.SceneName,
			"scene_names":        []string{descriptor.OME.SceneName},
		}
	}
	return header
}

func intsAsJSONNumbers(values []int) []any {
	out := make([]any, 0, len(values))
	for _, value := range values {
		out = append(out, float64(value))
	}
	return out
}

func uploadMetadataPath(root string, fileID string) string {
	return filepath.Join(root, ".meta", fileID+".json")
}

type uploadMetadataRecord struct {
	Principal  principalRecord `json:"principal"`
	SourceURI  string          `json:"source_uri,omitempty"`
	SourceType string          `json:"source_type,omitempty"`
	ProjectID  string          `json:"project_id,omitempty"`
}

func readUploadMetadata(root string, fileID string) uploadMetadataRecord {
	if !safeUploadID(fileID) {
		return uploadMetadataRecord{}
	}
	path := uploadMetadataPath(root, fileID)
	if !resources.PathIsUnderRoot(root, path) {
		return uploadMetadataRecord{}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return uploadMetadataRecord{}
	}
	var payload uploadMetadataRecord
	if err := json.Unmarshal(data, &payload); err != nil {
		return uploadMetadataRecord{}
	}
	return payload
}

type uploadResourceEntry struct {
	resourceRecord
	Path string
}

func listUploadResourceEntriesWithDeps(deps ServerDeps, root string) ([]uploadResourceEntry, error) {
	entries, err := os.ReadDir(root)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []uploadResourceEntry{}, nil
		}
		return nil, err
	}
	resources := make([]uploadResourceEntry, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		path := filepath.Join(root, entry.Name())
		record, err := uploadResourceFromPathWithDeps(deps, root, path)
		if err != nil {
			continue
		}
		resources = append(resources, uploadResourceEntry{
			resourceRecord: record,
			Path:           path,
		})
	}
	sort.Slice(resources, func(i, j int) bool {
		if resources[i].CreatedAt == resources[j].CreatedAt {
			return resources[i].FileID < resources[j].FileID
		}
		return resources[i].CreatedAt > resources[j].CreatedAt
	})
	return resources, nil
}

func (deps ServerDeps) findUploadResourceForRequest(ctx context.Context, root string, principal requestPrincipal, fileID string) (resourceRecord, string, error) {
	resource, err := deps.Store.GetResourceForUser(ctx, fileID, principal.UserID, principal.OrgID)
	if err != nil {
		return resourceRecord{}, "", err
	}
	record := deps.resourceRecordFromCatalog(root, resource)
	path, err := resolveCatalogResourcePath(root, resource)
	if err != nil {
		return record, "", err
	}
	if _, err := os.Stat(path); err != nil {
		return record, "", store.ErrNotFound
	}
	return record, path, nil
}

func (deps ServerDeps) resourceRecordFromCatalog(root string, resource domain.ResourceRecord) resourceRecord {
	path, pathErr := resolveCatalogResourcePath(root, resource)
	stagedLocally := false
	if pathErr == nil {
		if info, err := os.Stat(path); err == nil {
			stagedLocally = !info.IsDir() || detectSpecialFormatByDir(path) != nil
		}
	}
	record := resourceRecordFromCatalogState(resource, stagedLocally)
	record.HasThumbnail, record.ThumbnailInteraction = deps.resourceThumbnailCapability(root, record, path, stagedLocally)
	if record.HasThumbnail {
		record.ThumbnailURL = "/v2/resources/" + url.PathEscape(resource.ResourceID) + "/thumbnail"
	}
	return record
}

// resourceRecordFromCatalogState shapes catalog-owned metadata without resolving
// or probing its storage location. Viewer handlers use this form immediately
// after the owner-scoped catalog lookup so request selectors can be rejected
// before any source localization or stat. List/detail responses use the wrapper
// above when they need the staged/cache flags.
func resourceRecordFromCatalogState(resource domain.ResourceRecord, stagedLocally bool) resourceRecord {
	previewURL := "/v2/uploads/" + url.PathEscape(resource.ResourceID) + "/preview"
	// Read-time classification repair: chunked/bundle uploads persist an
	// "application/octet-stream" content type (handlers.go:3819,3944), so a large
	// CSV/JSON lands with a useless type and a "file" kind. Re-derive both from the
	// filename extension here (no storage mutation) so the catalog shows correct
	// icons and the viewer routes the file to the text/data viewer.
	contentType := strings.TrimSpace(resource.ContentType)
	if contentType == "" || contentType == "application/octet-stream" {
		contentType = contentTypeForUpload(resource.OriginalName, contentType)
	}
	resourceKind := strings.TrimSpace(resource.ResourceKind)
	if resourceKind == "" || resourceKind == "file" {
		resourceKind = resourceKindForContent(resource.OriginalName, contentType)
	}
	sourceType := strings.TrimSpace(resource.SourceType)
	if sourceType == "" {
		sourceType = "upload"
	}
	status := strings.TrimSpace(resource.Status)
	if status == "" {
		status = "active"
	}
	record := resourceRecord{
		FileID:        resource.ResourceID,
		OriginalName:  resource.OriginalName,
		ContentType:   contentType,
		SizeBytes:     resource.SizeBytes,
		SHA256:        resource.SHA256,
		CreatedAt:     resource.CreatedAt.UTC().Format(time.RFC3339Nano),
		Status:        status,
		SourceType:    sourceType,
		ResourceKind:  resourceKind,
		SourceURI:     resource.SourceURI,
		ProjectID:     resource.ProjectID,
		PreviewURL:    previewURL,
		CacheReady:    stagedLocally,
		StagedLocally: stagedLocally,
		Principal: principalRecord{
			UserID: resource.OwnerUserID,
			OrgID:  resource.OwnerOrgID,
			Role:   resource.OwnerRole,
		},
		Tags:         append([]string(nil), resource.Tags...),
		Metadata:     resource.Metadata,
		ShareSummary: resource.ShareSummary,
	}
	return record
}

func uploadedFileRecordFromCatalog(resource domain.ResourceRecord) uploadedFileRecord {
	record := resourceRecordFromCatalogState(resource, true)
	return uploadedFileRecord{
		FileID:       record.FileID,
		OriginalName: record.OriginalName,
		ContentType:  record.ContentType,
		SizeBytes:    record.SizeBytes,
		SHA256:       record.SHA256,
		CreatedAt:    record.CreatedAt,
		SourceURI:    record.SourceURI,
		ProjectID:    record.ProjectID,
		PreviewURL:   record.PreviewURL,
		Principal:    record.Principal,
	}
}

func resolveCatalogResourcePath(root string, resource domain.ResourceRecord) (string, error) {
	candidates := []string{}
	if strings.TrimSpace(resource.StorageURI) != "" {
		if parsed, err := url.Parse(strings.TrimSpace(resource.StorageURI)); err == nil && parsed.Scheme == "file" {
			candidates = append(candidates, parsed.Path)
		}
	}
	if storagePath := strings.TrimSpace(resource.StoragePath); storagePath != "" {
		if filepath.IsAbs(storagePath) {
			candidates = append(candidates, storagePath)
		} else {
			candidates = append(candidates, filepath.Join(root, storagePath))
		}
	}
	if strings.TrimSpace(resource.ResourceID) != "" && strings.TrimSpace(resource.OriginalName) != "" {
		candidates = append(candidates, filepath.Join(root, resource.ResourceID+"__"+resources.SafeFilename(resource.OriginalName)))
	}
	for _, candidate := range candidates {
		resolved := filepath.Clean(candidate)
		if !resources.PathIsUnderRoot(root, resolved) {
			continue
		}
		return resolved, nil
	}
	return "", store.ErrNotFound
}

func uploadResourceFromPathWithDeps(deps ServerDeps, root string, path string) (resourceRecord, error) {
	resolved := filepath.Clean(path)
	if !resources.PathIsUnderRoot(root, resolved) {
		return resourceRecord{}, errUnsafeArtifactPath
	}
	info, err := os.Lstat(resolved)
	if err != nil {
		return resourceRecord{}, err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return resourceRecord{}, errors.New("upload resource must not be a symlink")
	}
	if info.IsDir() {
		return resourceRecord{}, errors.New("upload resource is a directory")
	}
	fileID, originalName := uploadNameParts(filepath.Base(resolved))
	if !safeUploadID(fileID) {
		return resourceRecord{}, errors.New("unsafe upload id")
	}
	sha, err := sha256File(resolved)
	if err != nil {
		return resourceRecord{}, err
	}
	contentType := contentTypeForUpload(originalName, "")
	previewURL := "/v2/uploads/" + url.PathEscape(fileID) + "/preview"
	metadata := readUploadMetadata(root, fileID)
	sourceType := strings.TrimSpace(metadata.SourceType)
	if sourceType == "" {
		sourceType = "upload"
	}
	record := resourceRecord{
		FileID:        fileID,
		OriginalName:  originalName,
		ContentType:   contentType,
		SizeBytes:     info.Size(),
		SHA256:        sha,
		CreatedAt:     info.ModTime().UTC().Format(time.RFC3339Nano),
		SourceType:    sourceType,
		ResourceKind:  resourceKindForContent(originalName, contentType),
		SourceURI:     strings.TrimSpace(metadata.SourceURI),
		ProjectID:     strings.TrimSpace(metadata.ProjectID),
		PreviewURL:    previewURL,
		CacheReady:    true,
		StagedLocally: true,
		Principal:     metadata.Principal,
	}
	record.HasThumbnail, record.ThumbnailInteraction = deps.resourceThumbnailCapability(root, record, resolved, true)
	if record.HasThumbnail {
		record.ThumbnailURL = "/v2/resources/" + url.PathEscape(fileID) + "/thumbnail"
	}
	return record, nil
}

func sha256File(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hasher := sha256.New()
	if _, err := resources.Copy(hasher, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hasher.Sum(nil)), nil
}

func safeUploadID(value string) bool {
	return domain.IsCanonicalResourceID(value)
}
