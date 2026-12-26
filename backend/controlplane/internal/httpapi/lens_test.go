package httpapi

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// What the tests of the Lens routes share. Files get in through the real upload API.

// lensTestUser owns all uploads. It is the user of uploadNamedFileForProxyTest.
const (
	lensTestUser = "field-researcher"
	lensTestOrg  = "smithsonian"
)

// lensTestServer is a control plane with the Lens engine switched on.
type lensTestServer struct {
	t       *testing.T
	handler http.Handler
	memory  *store.MemoryStore
	root    string
	engine  *lensEngine
	// archives are the stores that were downloaded last.
	archives *bundleArchives
}

func newLensTestServer(t *testing.T, changes ...func(*ServerDeps)) *lensTestServer {
	t.Helper()
	memory := store.NewMemoryStore()
	deps := ServerDeps{
		Version:           "test-version",
		Runs:              runcontrol.NewService(memory, eventbus.NewMemoryBus()),
		Store:             memory,
		UploadRoot:        t.TempDir(),
		LensEngineEnabled: true,
		LensEngineFormats: []string{lensFormatOMEZarr, lensFormatNIfTI},
		lens:              newLensEngine(),
		bundleArchives:    &bundleArchives{},
	}
	// The tests do not depend on how full the disk of this computer is.
	deps.lens.unpacker.diskFree = func(string) (int64, error) { return 1 << 40, nil }
	for _, change := range changes {
		change(&deps)
	}
	server := &lensTestServer{
		t: t, handler: NewRouter(deps), memory: memory, root: deps.UploadRoot, engine: deps.lens,
		archives: deps.bundleArchives,
	}
	// Copies are written in the background, also after the last answer of a test. They have
	// to end before the directory is removed.
	t.Cleanup(func() {
		for _, job := range server.unpackJobs() {
			<-job.done
		}
	})
	return server
}

func (server *lensTestServer) upload(name string, content []byte) string {
	server.t.Helper()
	return uploadNamedFileForProxyTest(server.t, server.handler, name, content)
}

// uploadBundle sends a directory the way the browser does: file by file, in one session.
func (server *lensTestServer) uploadBundle(name string, files map[string]string) string {
	server.t.Helper()
	create := createUploadSessionRequest{IdempotencyKey: server.t.Name() + name + fmt.Sprint(len(files))}
	paths := slices.Sorted(maps.Keys(files))
	digests := make([]string, len(paths))
	for i, path := range paths {
		sum := sha256.Sum256([]byte(files[path]))
		digests[i] = hex.EncodeToString(sum[:])
		create.TotalBytes += int64(len(files[path]))
		create.Files = append(create.Files, createUploadSessionFileRequest{
			FileToken: fmt.Sprintf("file-%d", i), OriginalName: filepath.Base(path),
			RelativePath: name + "/" + path, ContentType: "application/octet-stream",
			SizeBytes: int64(len(files[path])), DeclaredSHA256: digests[i],
		})
	}
	body, err := json.Marshal(create)
	if err != nil {
		server.t.Fatal(err)
	}
	session := createUploadSessionForTest(
		server.t, server.handler, string(body), lensTestUser, lensTestOrg, http.StatusCreated,
	).Session.SessionID
	for i, path := range paths {
		token := fmt.Sprintf("file-%d", i)
		if files[path] != "" {
			uploadChunkForTest(server.t, server.handler, session, token, 0, 0,
				[]byte(files[path]), digests[i], lensTestUser, lensTestOrg)
		}
		completeUploadSessionFileForTest(
			server.t, server.handler, session, token, lensTestUser, lensTestOrg, http.StatusOK,
		)
	}
	request := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+session+"/finalize-bundle", nil)
	answer := server.send(request, lensTestUser, lensTestOrg)
	var finalized struct {
		Bundles []uploadedFileRecord `json:"bundles"`
	}
	if err := json.Unmarshal(answer.Body.Bytes(), &finalized); err != nil || len(finalized.Bundles) != 1 {
		server.t.Fatalf("finalize = %d %s", answer.Code, answer.Body)
	}
	return finalized.Bundles[0].FileID
}

func (server *lensTestServer) send(
	request *http.Request, user, org string,
) *httptest.ResponseRecorder {
	request.Header.Set("X-Ultra-User-Id", user)
	request.Header.Set("X-Ultra-Org-Id", org)
	answer := httptest.NewRecorder()
	server.handler.ServeHTTP(answer, request)
	return answer
}

// get asks for something below an upload as its owner. Headers are written "Name: value".
func (server *lensTestServer) get(id, path string, headers ...string) *httptest.ResponseRecorder {
	server.t.Helper()
	request := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+id+"/"+path, nil)
	for _, header := range headers {
		name, value, _ := strings.Cut(header, ": ")
		request.Header.Set(name, value)
	}
	return server.send(request, lensTestUser, lensTestOrg)
}

// answer is the status and the body in one line, for tables of refusals.
func (server *lensTestServer) answer(id, path string) string {
	server.t.Helper()
	answer := server.get(id, path)
	return fmt.Sprintf("%d %s", answer.Code, strings.TrimSpace(answer.Body.String()))
}

// document opens an upload that the engine shows.
func (server *lensTestServer) document(id string) lensDocument {
	server.t.Helper()
	return server.picture(id, "lens")
}

func (server *lensTestServer) picture(id, path string) lensDocument {
	server.t.Helper()
	return server.documentIn(path, server.get(id, path))
}

// documentIn reads the document in the answer to a request.
func (server *lensTestServer) documentIn(path string, answer *httptest.ResponseRecorder) lensDocument {
	server.t.Helper()
	if answer.Code != http.StatusOK {
		server.t.Fatalf("GET %s = %d %s, want 200", path, answer.Code, answer.Body)
	}
	var document lensDocument
	decoder := json.NewDecoder(answer.Body)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&document); err != nil {
		server.t.Fatalf("document: %v", err)
	}
	// What may be saved with a file depends on who asks and has tests of its own.
	document.Ultra.Masks = nil
	return document
}

// object reads one object of the store completely.
func (server *lensTestServer) object(id string, document lensDocument, path string) []byte {
	server.t.Helper()
	answer := server.get(id, document.Store+path)
	if answer.Code != http.StatusOK {
		server.t.Fatalf("GET %s = %d %s, want 200", path, answer.Code, answer.Body)
	}
	return answer.Body.Bytes()
}

// stored is the place of an upload on the disk, for tests that damage it.
func (server *lensTestServer) stored(id string) string {
	server.t.Helper()
	resource, err := server.memory.GetResourceForUser(context.Background(), id, lensTestUser, lensTestOrg)
	if err != nil {
		server.t.Fatal(err)
	}
	path, err := resolveCatalogResourcePath(server.root, resource)
	if err != nil {
		server.t.Fatal(err)
	}
	return path
}

// lose removes files or directories of an upload behind the back of the platform.
func (server *lensTestServer) lose(id string, paths ...string) {
	server.t.Helper()
	for _, path := range paths {
		if err := os.RemoveAll(filepath.Join(server.stored(id), path)); err != nil {
			server.t.Fatal(err)
		}
	}
}

func (server *lensTestServer) writeFile(path string, content []byte) {
	server.t.Helper()
	if err := os.WriteFile(path, content, 0o644); err != nil {
		server.t.Fatal(err)
	}
}

// accept tells the catalogue how large a stored file is now, as if it had been uploaded so.
func (server *lensTestServer) accept(id string) {
	server.t.Helper()
	info, err := os.Stat(server.stored(id))
	if err != nil {
		server.t.Fatal(err)
	}
	resource, err := server.memory.GetResourceForUser(context.Background(), id, lensTestUser, lensTestOrg)
	if err != nil {
		server.t.Fatal(err)
	}
	if _, err := server.memory.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID: id, SizeBytes: info.Size(), SHA256: resource.SHA256,
		OriginalName: resource.OriginalName, ContentType: resource.ContentType,
		StorageURI: resource.StorageURI, StoragePath: resource.StoragePath,
		OwnerUserID: resource.OwnerUserID, OwnerOrgID: resource.OwnerOrgID,
		Metadata: resource.Metadata,
	}); err != nil {
		server.t.Fatal(err)
	}
}

func lensTestGzip(t *testing.T, content []byte) []byte {
	t.Helper()
	var packed bytes.Buffer
	writer := gzip.NewWriter(&packed)
	if _, err := writer.Write(content); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return packed.Bytes()
}

// lensTestStore is a small OME-Zarr 0.5 store with one picture of 4 x 4 samples and one
// coarser level. The chunk "0/c/0/1" was left out, as writers do with empty ones.
func lensTestStore() map[string]string {
	return map[string]string{
		"zarr.json":   lensTestGroupV3("0", "1"),
		"0/zarr.json": lensTestArrayV3("[4, 4]", "uint8"),
		"0/c/0/0":     "\x00\x01\x02\x03",
		"0/c/1/0":     "\x20\x21\x22\x23",
		"0/c/1/1":     "\x30\x31\x32\x33",
		"1/zarr.json": lensTestArrayV3("[2, 2]", "uint8"),
		"1/c/0/0":     "\x0a\x0b\x0c\x0d",
	}
}

// lensTestGroupV3 is a zarr.json as zarr-python writes it for OME-Zarr 0.5.
func lensTestGroupV3(levels ...string) string {
	return fmt.Sprintf(`{
  "attributes": {
    "ome": {
      "version": "0.5",
      "multiscales": %s
    }
  },
  "zarr_format": 3,
  "node_type": "group"
}`, lensTestMultiscales(levels...))
}

func lensTestMultiscales(levels ...string) string {
	datasets := make([]string, len(levels))
	for i, level := range levels {
		path, _ := json.Marshal(level)
		datasets[i] = fmt.Sprintf(
			`{"path": %s, "coordinateTransformations": [{"type": "scale", "scale": [%d, %d]}]}`,
			path, 1<<min(i, 20), 1<<min(i, 20),
		)
	}
	return `[{"axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}], "datasets": [` +
		strings.Join(datasets, ", ") + `]}]`
}

func lensTestArrayV3(shape, dataType string) string {
	return fmt.Sprintf(`{
  "shape": %s,
  "data_type": %q,
  "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
  "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
  "fill_value": 0,
  "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
  "attributes": {},
  "dimension_names": ["y", "x"],
  "zarr_format": 3,
  "node_type": "array",
  "storage_transformers": []
}`, shape, dataType)
}

// lensTestNifti is a NIfTI file in the making. A field that is left out has the value a
// writer leaves there if it has nothing to say.
type lensTestNifti struct {
	order              binary.ByteOrder
	magic              string
	dims               []int64 // dim[1] and the following
	pixdim             [8]float64
	datatype           int
	samples            []byte
	offset             int64
	slope, intercept   float64
	calMin, calMax     float64
	units, intent      int
	qform, sform       int
	quaternion, qshift [3]float64
	srow               [12]float64
}

// lensTestNifti1 is struct nifti_1_header of nifti1.h.
type lensTestNifti1 struct {
	SizeofHdr          int32
	_                  [36]byte
	Dim                [8]int16
	_                  [12]byte
	IntentCode         int16
	Datatype           int16
	_                  [4]byte
	Pixdim             [8]float32
	VoxOffset          float32
	SclSlope, SclInter float32
	_                  [3]byte
	XyztUnits          byte
	CalMax, CalMin     float32
	_                  [120]byte
	QformCode          int16
	SformCode          int16
	Quatern, Qoffset   [3]float32
	Srow               [12]float32
	_                  [16]byte
	Magic              [4]byte
}

// lensTestNifti2 is struct nifti_2_header of nifti2.h.
type lensTestNifti2 struct {
	SizeofHdr            int32
	Magic                [8]byte
	Datatype             int16
	_                    [2]byte
	Dim                  [8]int64
	_                    [24]byte
	Pixdim               [8]float64
	VoxOffset            int64
	SclSlope, SclInter   float64
	CalMax, CalMin       float64
	_                    [136]byte
	QformCode, SformCode int32
	Quatern, Qoffset     [3]float64
	Srow                 [12]float64
	_                    [4]byte
	XyztUnits            int32
	IntentCode           int32
	_                    [32]byte
}

// write lays the file out as the given version of the format.
func (file lensTestNifti) write(t *testing.T, version int) []byte {
	t.Helper()
	if file.order == nil {
		file.order = binary.LittleEndian
	}
	if file.magic == "" {
		file.magic = fmt.Sprintf("n+%d", version)
	}
	var header any
	headerBytes := int64(0)
	if version == 1 {
		headerBytes = 348
		header = file.version1()
	} else {
		headerBytes = 540
		header = file.version2()
	}
	var raw bytes.Buffer
	if err := binary.Write(&raw, file.order, header); err != nil {
		t.Fatal(err)
	}
	if int64(raw.Len()) != headerBytes {
		t.Fatalf("the header has %d bytes, want %d", raw.Len(), headerBytes)
	}
	// The samples begin after the four bytes that announce extensions, or later.
	if gap := max(file.offset, headerBytes+4) - headerBytes; gap < 1<<20 {
		raw.Write(make([]byte, gap))
	}
	raw.Write(file.samples)
	return raw.Bytes()
}

func (file lensTestNifti) version1() lensTestNifti1 {
	header := lensTestNifti1{
		SizeofHdr:  348,
		IntentCode: int16(file.intent),
		Datatype:   int16(file.datatype),
		VoxOffset:  float32(file.offset),
		SclSlope:   float32(file.slope),
		SclInter:   float32(file.intercept),
		XyztUnits:  byte(file.units),
		CalMax:     float32(file.calMax),
		CalMin:     float32(file.calMin),
		QformCode:  int16(file.qform),
		SformCode:  int16(file.sform),
	}
	header.Dim[0] = int16(len(file.dims))
	for i, size := range file.dims {
		header.Dim[i+1] = int16(size)
	}
	for i, size := range file.pixdim {
		header.Pixdim[i] = float32(size)
	}
	for i := range 3 {
		header.Quatern[i] = float32(file.quaternion[i])
		header.Qoffset[i] = float32(file.qshift[i])
	}
	for i, value := range file.srow {
		header.Srow[i] = float32(value)
	}
	copy(header.Magic[:], file.magic)
	return header
}

func (file lensTestNifti) version2() lensTestNifti2 {
	header := lensTestNifti2{
		SizeofHdr:  540,
		Datatype:   int16(file.datatype),
		Pixdim:     file.pixdim,
		VoxOffset:  file.offset,
		SclSlope:   file.slope,
		SclInter:   file.intercept,
		CalMax:     file.calMax,
		CalMin:     file.calMin,
		QformCode:  int32(file.qform),
		SformCode:  int32(file.sform),
		Quatern:    file.quaternion,
		Qoffset:    file.qshift,
		Srow:       file.srow,
		XyztUnits:  int32(file.units),
		IntentCode: int32(file.intent),
	}
	header.Dim[0] = int64(len(file.dims))
	copy(header.Dim[1:], file.dims)
	copy(header.Magic[:], file.magic+"\x00\r\n\x1a\n")
	return header
}

// lensTestSamples is a run of bytes in which any two neighbouring chunks differ.
func lensTestSamples(size int) []byte {
	samples := make([]byte, size)
	for i := range samples {
		samples[i] = byte(i*31 + i>>8*7 + i>>16*3)
	}
	return samples
}

// lensTestLog is what the log gets while something happens.
func lensTestLog(happens func()) string {
	before := slog.Default()
	defer slog.SetDefault(before)
	var log bytes.Buffer
	slog.SetDefault(slog.New(slog.NewTextHandler(&log, nil)))
	happens()
	return log.String()
}

// withLensTestFormats switches formats on.
func withLensTestFormats(formats ...string) func(*ServerDeps) {
	return func(deps *ServerDeps) { deps.LensEngineFormats = formats }
}

// finest reads level 0 completely, in the order c t z y x.
func (server *lensTestServer) finest(id string, document lensDocument, bytes int64) (lensTestLevel, []byte) {
	server.t.Helper()
	_, levels := server.levels(document)
	return levels[0], server.read(id, document, levels[0], bytes)
}
