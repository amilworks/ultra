package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// handleBisqueUpload sends files and artifacts, for a person or for the run of a worker.
func (deps ServerDeps) handleBisqueUpload(w http.ResponseWriter, r *http.Request) {
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	authority, authorized := deps.authorizeBisqueRequest(w, r, domain.RemoteMutationIntentBisqueUpload)
	if !authorized {
		return
	}
	var req bisqueUploadRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if len(req.FileIDs) == 0 && len(req.ArtifactIDs) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("at least one file_id or artifact_id is required"))
		return
	}
	if len(req.ArtifactIDs) > 0 && strings.TrimSpace(deps.ArtifactRoot) == "" {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "artifact root is not configured"})
		return
	}
	targets, err := deps.prepareBisqueTargets(r.Context(), authority, req.FileIDs, req.ArtifactIDs)
	if err != nil {
		writeBisqueError(w, err)
		return
	}
	receipt, cached, replayed, err := deps.beginWorkerBisqueMutation(
		r.Context(), authority, "bisque.upload",
		bisqueUploadMutationRequest{Targets: canonicalBisqueUploadTargets(targets)},
	)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if replayed {
		writeJSON(w, http.StatusOK, cached)
		return
	}
	uploads, err := deps.Bisque.upload(r.Context(), targets, authority.Credentials)
	if err != nil {
		deps.markWorkerBisqueMutationAmbiguous(r.Context(), receipt, err)
		writeBisqueError(w, err)
		return
	}
	response := bisqueUploadResponse{Count: len(uploads), Uploads: uploads}
	if err := deps.completeWorkerBisqueMutation(r.Context(), receipt, response); err != nil {
		deps.markWorkerBisqueMutationAmbiguous(r.Context(), receipt, err)
		writeError(w, http.StatusServiceUnavailable, errors.New("BisQue mutation completed upstream but its durable receipt could not be sealed"))
		return
	}
	writeJSON(w, http.StatusOK, response)
}

// handleBisquePush sends files and folders of the library. Every folder becomes a dataset.
func (deps ServerDeps) handleBisquePush(w http.ResponseWriter, r *http.Request) {
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	authority, authorized := deps.authorizeBisqueRequest(w, r)
	if !authorized {
		return
	}
	var req bisquePushRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	fileIDs := uniqueTrimmedStringValues(req.FileIDs)
	folderIDs := uniqueTrimmedStringValues(req.CollectionIDs)
	if len(fileIDs) == 0 && len(folderIDs) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("at least one file_id or collection_id is required"))
		return
	}
	if strings.TrimSpace(authority.Credentials.Username) == "" && strings.TrimSpace(deps.Bisque.username) == "" {
		writeError(w, http.StatusBadRequest, errors.New("link your BisQue account in Settings before pushing resources"))
		return
	}
	datasetName := strings.TrimSpace(req.DatasetName)

	type batch struct {
		targets  []bisqueTarget
		dataset  string // empty if the files become no dataset
		folderID string
	}
	loose, err := deps.prepareBisqueTargets(r.Context(), authority, fileIDs, nil)
	if err != nil {
		writeBisqueError(w, err)
		return
	}
	batches := []batch{{targets: loose}}
	if len(folderIDs) == 0 {
		batches[0].dataset = datasetName
	}
	for _, folderID := range folderIDs {
		folder, members, err := deps.resources.Select(r.Context(), resources.Owner(authority.Principal), folderID)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		if len(members) == 0 {
			writeError(w, http.StatusBadRequest, fmt.Errorf("folder %q has no resources to push", folder.Name))
			return
		}
		memberIDs := make([]string, 0, len(members))
		for _, member := range members {
			memberIDs = append(memberIDs, member.ResourceID)
		}
		targets, err := deps.prepareBisqueTargets(r.Context(), authority, memberIDs, nil)
		if err != nil {
			writeBisqueError(w, err)
			return
		}
		name := firstNonEmpty(folder.Name, "ultra-folder")
		if len(folderIDs) == 1 {
			name = firstNonEmpty(datasetName, name)
		}
		batches = append(batches, batch{targets: targets, dataset: name, folderID: folder.CollectionID})
	}

	response := bisquePushResponse{Uploads: []BisqueUploadRecord{}, Datasets: []BisqueDatasetRecord{}}
	for _, batch := range batches {
		uploads, err := deps.Bisque.upload(r.Context(), batch.targets, authority.Credentials)
		if err != nil {
			writeBisqueError(w, err)
			return
		}
		response.Uploads = append(response.Uploads, uploads...)
		if batch.dataset == "" {
			continue
		}
		dataset, err := deps.Bisque.CreateDataset(r.Context(), batch.dataset, bisqueUploadResourceURIs(uploads), authority.Credentials)
		if err != nil {
			writeBisqueError(w, err)
			return
		}
		dataset.CollectionID = batch.folderID
		response.Datasets = append(response.Datasets, dataset)
	}
	response.Count = len(response.Uploads)
	writeJSON(w, http.StatusOK, response)
}

// bisqueTarget is a file or an artifact that can be sent.
type bisqueTarget struct {
	bisqueMutationUploadTarget
	id   string
	open func() (*os.File, error)
}

// prepareBisqueTargets checks all that a request sends before BisQue gets the first of it: who may read it, whether the
// run of a worker is about it, and whether its content is the stored one. Otherwise one bad file would leave those
// before it in BisQue, and a repeat would send them again.
func (deps ServerDeps) prepareBisqueTargets(ctx context.Context, authority bisqueRequestAuthority, fileIDs, artifactIDs []string) ([]bisqueTarget, error) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		return nil, err
	}
	targets := make([]bisqueTarget, 0, len(fileIDs)+len(artifactIDs))
	for _, id := range uniqueTrimmedStringValues(fileIDs) {
		file, path, err := deps.findUploadResourceForRequest(ctx, root, authority.Principal, id)
		if err != nil {
			return nil, bisqueTargetError{id: id, name: file.OriginalName, err: err}
		}
		if authority.Worker && !workerRunAllowsBisqueResourceRecord(authority.Run, file) {
			return nil, bisqueTargetError{id: id, err: store.ErrNotFound}
		}
		open := func() (*os.File, error) { return os.Open(path) }
		target, err := checkBisqueTarget("resource", id, file.OriginalName, open, file.SHA256, file.SizeBytes)
		if err != nil {
			return nil, err
		}
		targets = append(targets, target)
	}
	for _, id := range uniqueTrimmedStringValues(artifactIDs) {
		artifact, err := deps.Store.GetArtifactForUser(ctx, id, authority.Principal.UserID)
		if err != nil {
			return nil, bisqueTargetError{id: id, err: err}
		}
		if authority.Worker && !workerRunAllowsBisqueArtifact(authority.Run, artifact) {
			return nil, bisqueTargetError{id: id, err: store.ErrNotFound}
		}
		open := func() (*os.File, error) {
			file, _, err := openArtifactFile(deps.ArtifactRoot, artifact)
			return file, err
		}
		target, err := checkBisqueTarget("artifact", id, artifactName(artifact), open, artifact.SHA256, artifact.SizeBytes)
		if err != nil {
			return nil, err
		}
		targets = append(targets, target)
	}
	return targets, nil
}

// checkBisqueTarget compares the content of a file with its recorded digest and size, if it has them.
func checkBisqueTarget(kind, id, name string, open func() (*os.File, error), recordedSHA256 string, recordedSize int64) (bisqueTarget, error) {
	file, err := open()
	if err != nil {
		return bisqueTarget{}, bisqueTargetError{id: id, name: name, err: store.ErrNotFound}
	}
	defer file.Close()
	if info, err := file.Stat(); err == nil && info.IsDir() {
		return bisqueTarget{}, bisqueClientError(fmt.Sprintf(
			"resource %q is a directory bundle (e.g. an OME-Zarr), not a single file; bundle upload to BisQue is not supported", name,
		))
	}
	hasher := sha256.New()
	size, err := resources.Copy(hasher, file)
	digest := hex.EncodeToString(hasher.Sum(nil))
	recordedSHA256 = strings.TrimSpace(recordedSHA256)
	if err == nil && (recordedSize > 0 && size != recordedSize || recordedSHA256 != "" && !strings.EqualFold(digest, recordedSHA256)) {
		err = store.Conflictf("its content is not the stored one")
	}
	if err != nil {
		return bisqueTarget{}, bisqueTargetError{id: id, name: name, err: err}
	}
	return bisqueTarget{
		bisqueMutationUploadTarget: bisqueMutationUploadTarget{Kind: kind, Name: resources.SafeFilename(name), SHA256: digest, SizeBytes: size},
		id:                         id,
		open:                       open,
	}, nil
}

// bisqueTargetError says which file of a request cannot be sent.
type bisqueTargetError struct {
	id   string
	name string
	err  error
}

func (err bisqueTargetError) Error() string {
	return fmt.Sprintf("resource %q is not available for push: %v", firstNonEmpty(err.name, err.id), err.err)
}

func (err bisqueTargetError) Unwrap() error { return err.err }

// upload sends files that prepareBisqueTargets checked.
func (service *BisqueService) upload(ctx context.Context, targets []bisqueTarget, credentials BisqueCredentials) ([]BisqueUploadRecord, error) {
	uploads := make([]BisqueUploadRecord, 0, len(targets))
	for _, target := range targets {
		upload, err := service.uploadFile(ctx, target, credentials)
		if err != nil {
			return nil, err
		}
		uploads = append(uploads, upload)
	}
	return uploads, nil
}

func (service *BisqueService) uploadFile(ctx context.Context, target bisqueTarget, credentials BisqueCredentials) (BisqueUploadRecord, error) {
	form, err := newBisqueFileForm(target)
	if err != nil {
		return BisqueUploadRecord{}, err
	}
	defer form.Close()
	answer, err := service.fetch(ctx, http.MethodPost, service.endpoint("/import/transfer"), form, form.contentType, credentials)
	if err != nil {
		return BisqueUploadRecord{}, err
	}
	stored := service.withLinks(parseBisqueResources(answer))
	if len(stored) == 0 {
		return BisqueUploadRecord{}, bisqueFailed("upload response did not include a resource", errors.New("/import/transfer"))
	}
	upload := BisqueUploadRecord{
		ResourceURI:   stored[0].ResourceURI,
		Name:          stored[0].Name,
		ResourceUniq:  stored[0].ResourceUniq,
		ClientViewURL: stored[0].ClientViewURL,
	}
	if target.Kind == "artifact" {
		upload.ArtifactID = target.id
	} else {
		upload.FileID = target.id
	}
	return upload, nil
}

// bisqueFileForm is the body of a request with one file. It is read from the disk while it is sent, because an image can
// be larger than the memory.
type bisqueFileForm struct {
	io.ReadCloser
	contentType string
	length      int64
	open        func() (io.ReadCloser, error) // reads the body once more, if the request has to be repeated
}

func newBisqueFileForm(target bisqueTarget) (*bisqueFileForm, error) {
	var frame bytes.Buffer
	writer := multipart.NewWriter(&frame)
	if _, err := writer.CreateFormFile("file", target.Name); err != nil {
		return nil, err
	}
	head := frame.Len()
	if err := writer.Close(); err != nil {
		return nil, err
	}
	form := &bisqueFileForm{contentType: writer.FormDataContentType(), length: int64(frame.Len()) + target.SizeBytes}
	form.open = func() (io.ReadCloser, error) {
		file, err := target.open()
		if err != nil {
			return nil, bisqueTargetError{id: target.id, name: target.Name, err: store.ErrNotFound}
		}
		hasher := sha256.New()
		content := io.TeeReader(io.LimitReader(file, target.SizeBytes), hasher)
		// A file that changed since it was checked breaks off the request, so that BisQue does not keep it.
		checked := readerFunc(func(p []byte) (int, error) {
			n, err := content.Read(p)
			if err == io.EOF && hex.EncodeToString(hasher.Sum(nil)) != target.SHA256 {
				err = store.Conflictf("its content is not the stored one")
			}
			if err != nil && err != io.EOF {
				err = bisqueTargetError{id: target.id, name: target.Name, err: err}
			}
			return n, err
		})
		return struct {
			io.Reader
			io.Closer
		}{io.MultiReader(bytes.NewReader(frame.Bytes()[:head]), checked, bytes.NewReader(frame.Bytes()[head:])), file}, nil
	}
	body, err := form.open()
	form.ReadCloser = body
	return form, err
}

type readerFunc func([]byte) (int, error)

func (read readerFunc) Read(p []byte) (int, error) { return read(p) }
