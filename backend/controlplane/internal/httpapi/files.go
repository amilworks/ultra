package httpapi

import (
	"context"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/tiffmeta"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
)

// NewResources returns the service for people's files.
func NewResources(deps ServerDeps) (*resources.Service, error) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		return nil, err
	}
	return resources.New(root, deps.Store, fileFormats{deps}), nil
}

// fileFormats tells the service what this package knows about the contents of files.
type fileFormats struct{ deps ServerDeps }

func (formats fileFormats) Describe(path string, file *domain.UpsertResourceInput) {
	file.ContentType = contentTypeForUpload(file.OriginalName, file.ContentType)
	file.ResourceKind = resourceKindForContent(file.OriginalName, file.ContentType)
	record := resourceRecord{
		OriginalName: file.OriginalName, ContentType: file.ContentType, ResourceKind: file.ResourceKind,
		SizeBytes: file.SizeBytes, SHA256: file.SHA256,
	}
	if header := uploadImageHeaderMetadataForPath(path, record); len(header) > 0 {
		file.Metadata["image_header"] = header
	}
	if exif := tiffmeta.EXIF(path, file.ContentType); len(exif) > 0 {
		file.Metadata["exif"] = domain.JSONMap(exif)
	}
}

// Adopted orders the tiles of a large image, so that they are ready when somebody looks at it.
func (formats fileFormats) Adopted(ctx context.Context, path string, file domain.ResourceRecord) {
	root, err := formats.deps.resolvedUploadRoot()
	if err == nil {
		formats.deps.ensurePyramidDerivation(ctx, root, resourceRecordFromCatalogState(file, true), path, "upload")
	}
}
