package httpapi

import (
	"cmp"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

var bisqueResourceTypePattern = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

var bisqueScopePattern = regexp.MustCompile(`^[A-Za-z0-9_, -]+$`)

var bisqueSHA256Pattern = regexp.MustCompile(`^[a-f0-9]{64}$`)

type BisqueServiceConfig struct {
	RootURL       string
	DevUsername   string
	DevPassword   string
	AllowedRoots  []string
	HTTPClient    *http.Client
	UploadRoot    string
	MaxImportSize int64
}

type BisqueService struct {
	rootURL       string
	root          *url.URL
	allowedRoots  []*url.URL
	username      string
	password      string
	client        *http.Client
	uploadRoot    string
	maxImportSize int64
}

func NewBisqueService(config BisqueServiceConfig) *BisqueService {
	rootText := strings.TrimSpace(config.RootURL)
	if rootText == "" {
		return nil
	}
	root, err := url.Parse(rootText)
	if err != nil || root.Scheme == "" || root.Host == "" {
		return nil
	}
	allowed := make([]*url.URL, 0, len(config.AllowedRoots)+1)
	allowed = append(allowed, root)
	for _, raw := range config.AllowedRoots {
		parsed, err := url.Parse(strings.TrimSpace(raw))
		if err == nil && parsed.Scheme != "" && parsed.Host != "" {
			allowed = append(allowed, parsed)
		}
	}
	client := *cmp.Or(config.HTTPClient, http.DefaultClient)
	client.Transport = bisqueTransport{cmp.Or(client.Transport, http.DefaultTransport)}
	maxImportSize := config.MaxImportSize
	if maxImportSize <= 0 {
		maxImportSize = 512 << 20
	}
	return &BisqueService{
		rootURL:       strings.TrimRight(root.String(), "/"),
		root:          root,
		allowedRoots:  allowed,
		username:      strings.TrimSpace(config.DevUsername),
		password:      config.DevPassword,
		client:        &client,
		uploadRoot:    strings.TrimSpace(config.UploadRoot),
		maxImportSize: maxImportSize,
	}
}

func (service *BisqueService) VerifyCredentials(ctx context.Context, credentials BisqueCredentials) error {
	if service == nil {
		return bisqueClientError("BisQue credential verification is not configured")
	}
	if strings.TrimSpace(credentials.Username) == "" || credentials.Password == "" {
		return bisqueClientError("BisQue username and password are required")
	}
	verifyURL := service.endpoint("/auth_service/session")
	session, err := service.fetchNoRedirect(ctx, http.MethodGet, verifyURL, nil, "", credentials)
	if err != nil {
		return err
	}
	if !bisqueXMLHasTag(session, "user") {
		return bisqueClientError("BisQue credentials could not be verified")
	}
	return nil
}

func (service *BisqueService) fetchNoRedirect(ctx context.Context, method string, rawURL string, body io.Reader, contentType string, credentials BisqueCredentials) (bisqueXMLResource, error) {
	if service == nil {
		return bisqueXMLResource{}, bisqueClientError("BisQue integration is not configured")
	}
	client := *service.client
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	return service.fetchWithClient(ctx, &client, method, rawURL, body, contentType, credentials)
}

func (service *BisqueService) fetchResource(ctx context.Context, resourceURI string, credentials BisqueCredentials) (BisqueResource, error) {
	answer, err := service.fetch(ctx, http.MethodGet, resourceURI, nil, "", credentials)
	if err != nil {
		return BisqueResource{}, err
	}
	resources := service.withLinks(parseBisqueResources(answer))
	if len(resources) == 0 {
		return BisqueResource{}, bisqueFailed("metadata response did not include a resource", errors.New(resourceURI))
	}
	return resources[0], nil
}

func (service *BisqueService) deepViewURL(resourceURI string) (string, error) {
	normalized, err := service.normalizeAllowedURL(resourceURI)
	if err != nil {
		return "", err
	}
	parsed, err := url.Parse(normalized)
	if err != nil {
		return "", err
	}
	query := parsed.Query()
	query.Set("view", "deep")
	parsed.RawQuery = query.Encode()
	return parsed.String(), nil
}

// fetch gives the answer of BisQue, which is XML for everything but the file of a resource.
func (service *BisqueService) fetch(ctx context.Context, method string, rawURL string, body io.Reader, contentType string, credentials BisqueCredentials) (bisqueXMLResource, error) {
	return service.fetchWithClient(ctx, service.client, method, rawURL, body, contentType, credentials)
}

func (service *BisqueService) fetchWithClient(ctx context.Context, client *http.Client, method string, rawURL string, body io.Reader, contentType string, credentials BisqueCredentials) (bisqueXMLResource, error) {
	answer, _, err := service.openWithClient(ctx, client, method, rawURL, body, contentType, credentials)
	if err != nil {
		return bisqueXMLResource{}, err
	}
	defer answer.Close()
	data, err := io.ReadAll(answer)
	if err != nil {
		return bisqueXMLResource{}, err
	}
	var root bisqueXMLResource
	err = xml.Unmarshal(data, &root)
	if err == nil && strings.EqualFold(root.XMLName.Local, "html") { // its syntax can be that of XML
		err = errors.New("it is a web page")
	}
	if err != nil {
		return bisqueXMLResource{}, bisqueFailed("did not answer with XML", fmt.Errorf("%s: %w", rawURL, err))
	}
	return root, nil
}

// openWithClient sends a request and gives the body of a successful answer, which the caller closes.
func (service *BisqueService) openWithClient(ctx context.Context, client *http.Client, method string, rawURL string, body io.Reader, contentType string, credentials BisqueCredentials) (io.ReadCloser, string, error) {
	normalized, err := service.normalizeAllowedURL(rawURL)
	if err != nil {
		return nil, "", err
	}
	request, err := http.NewRequestWithContext(ctx, method, normalized, body)
	if err != nil {
		return nil, "", err
	}
	// Whoever does not ask for XML is a browser to BisQue and gets its page for signing in, not a refusal.
	request.Header.Set("Accept", "text/xml, */*")
	if contentType != "" {
		request.Header.Set("Content-Type", contentType)
	}
	if form, ok := body.(*bisqueFileForm); ok {
		request.ContentLength, request.GetBody = form.length, form.open
	}
	username, password := service.credentialsForRequest(credentials)
	if username != "" || password != "" {
		request.SetBasicAuth(username, password)
	}
	response, err := client.Do(request)
	var file bisqueTargetError
	switch {
	case errors.As(err, &file): // it broke off the request, not BisQue
		return nil, "", file
	case err != nil:
		return nil, "", bisqueFailed("is not reachable", err)
	}
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		_ = response.Body.Close()
		return nil, "", bisqueUpstreamError{statusCode: response.StatusCode, message: "BisQue upstream returned " + response.Status}
	}
	return &bisqueAnswer{ReadCloser: response.Body, left: service.maxImportSize}, response.Header.Get("Content-Type"), nil
}

// bisqueAnswer is the body of an answer that must not be longer than the import limit.
type bisqueAnswer struct {
	io.ReadCloser
	left int64
}

func (answer *bisqueAnswer) Read(buffer []byte) (int, error) {
	n, err := answer.ReadCloser.Read(buffer)
	if answer.left -= int64(n); answer.left < 0 {
		return n, bisqueClientError("BisQue response exceeded import size limit")
	}
	if err != nil && err != io.EOF {
		err = bisqueFailed("stopped answering", err)
	}
	return n, err
}

func (service *BisqueService) endpoint(path string) string {
	return service.rootURL + "/" + strings.TrimLeft(path, "/")
}

func (service *BisqueService) normalizeAllowedURL(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", bisqueClientError("BisQue URL is required")
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", bisqueClientError("invalid BisQue URL")
	}
	if !parsed.IsAbs() {
		parsed = service.root.ResolveReference(parsed)
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return "", bisqueClientError("BisQue URL must use http or https")
	}
	for _, allowed := range service.allowedRoots {
		if sameURLAuthority(parsed, allowed) && pathWithinURLRoot(parsed.EscapedPath(), allowed.EscapedPath()) {
			return parsed.String(), nil
		}
	}
	return "", bisqueClientError("BisQue URL is outside the configured allowed roots")
}

func (service *BisqueService) blobURL(resource BisqueResource) (string, error) {
	resourceUniq := strings.TrimSpace(resource.ResourceUniq)
	if resourceUniq == "" {
		resourceUniq = pathBaseFromURL(resource.ResourceURI)
	}
	if resourceUniq == "" {
		return "", bisqueClientError("BisQue resource has no resource_uniq for blob download")
	}
	return service.endpoint("/blob_service/" + url.PathEscape(resourceUniq)), nil
}

func (service *BisqueService) withLinks(resources []BisqueResource) []BisqueResource {
	for i := range resources {
		if resources[i].ResourceURI != "" {
			resources[i].ClientViewURL = service.clientViewURL(resources[i].ResourceURI)
		}
		// image_service_url only makes sense for image resources; a mex or
		// dataset has no image-service rendering, so don't fabricate one.
		if resources[i].ResourceUniq != "" && strings.EqualFold(resources[i].ResourceType, "image") {
			resources[i].ImageServiceURL = service.endpoint("/image_service/" + url.PathEscape(resources[i].ResourceUniq))
		}
		service.withParamLinks(resources[i].Inputs)
		service.withParamLinks(resources[i].Outputs)
		if moduleURI := strings.TrimSpace(resources[i].ModuleURI); moduleURI != "" {
			resources[i].ModuleURI = moduleURI
		}
	}
	return resources
}

func (service *BisqueService) withParamLinks(params []BisqueMexParam) {
	for j := range params {
		if strings.TrimSpace(params[j].ResourceURI) != "" {
			params[j].ClientViewURL = service.clientViewURL(params[j].ResourceURI)
		}
	}
}

// clientViewURL builds the canonical BisQue viewer link for a resource. The
// BisQue web UI (bq_ui_upload.js, uploaded.html, every ResourceBrowser code
// path) appends the full resource URI to /client_service/view?resource= without
// percent-encoding it — ':' and '/' are legal in a URL query component, and
// BisQue resource URIs are clean base58 paths, so the raw form is both valid and
// the link users see in BisQue itself. This is uniform across images, tables,
// and datasets. Relative resource URIs are resolved against the configured root
// so the viewer always receives an absolute resource reference.
func (service *BisqueService) clientViewURL(resourceURI string) string {
	resourceURI = strings.TrimSpace(resourceURI)
	if resourceURI == "" {
		return ""
	}
	if !strings.HasPrefix(resourceURI, "http://") && !strings.HasPrefix(resourceURI, "https://") {
		resourceURI = service.rootURL + "/" + strings.TrimLeft(resourceURI, "/")
	}
	return service.endpoint("/client_service/view") + "?resource=" + resourceURI
}

func pathBaseFromURL(raw string) string {
	parsed, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return ""
	}
	return strings.Trim(strings.TrimSpace(filepath.Base(parsed.Path)), "/")
}

func artifactName(artifact domain.ArtifactRecord) string {
	for _, candidate := range []string{
		artifact.Path,
		artifact.SourcePath,
		artifact.PreviewPath,
		fileStoragePath(artifact.StorageURI),
		artifact.Title,
		artifact.ArtifactID,
	} {
		name := strings.TrimSpace(filepath.Base(candidate))
		if name != "" && name != "." && name != string(filepath.Separator) {
			return name
		}
	}
	return "artifact"
}

func sameURLAuthority(a *url.URL, b *url.URL) bool {
	return strings.EqualFold(a.Scheme, b.Scheme) && strings.EqualFold(a.Host, b.Host)
}

func pathWithinURLRoot(candidate string, root string) bool {
	candidate = "/" + strings.TrimLeft(candidate, "/")
	root = "/" + strings.TrimLeft(root, "/")
	if root == "/" {
		return true
	}
	return candidate == root || strings.HasPrefix(candidate, strings.TrimRight(root, "/")+"/")
}

type bisqueUpstreamError struct {
	statusCode int
	message    string
}

func (err bisqueUpstreamError) Error() string {
	return err.message
}

type bisqueClientError string

func (err bisqueClientError) Error() string {
	return string(err)
}

// bisqueNoAnswer is the error for a BisQue that gave no answer that can be used.
type bisqueNoAnswer struct{ publicError }

func bisqueFailed(what string, cause error) *bisqueNoAnswer {
	return &bisqueNoAnswer{serviceFailed("BisQue", what, cause)}
}

func writeBisqueNotConfigured(w http.ResponseWriter) {
	writeJSON(w, http.StatusNotImplemented, map[string]any{
		"status":  "not_configured",
		"service": "bisque",
		"detail":  "BisQue integration is not configured for this control plane",
	})
}

func writeBisqueError(w http.ResponseWriter, err error) {
	var upstream bisqueUpstreamError
	var noAnswer *bisqueNoAnswer
	switch {
	case errors.As(err, &upstream):
		if g, ok := w.(*guardedResponseWriter); ok {
			g.err = err
		}
		writeJSON(w, http.StatusBadGateway, map[string]any{"error": upstream.Error(), "upstream_status": upstream.statusCode})
	case errors.As(err, &noAnswer):
		writeError(w, http.StatusBadGateway, noAnswer)
	case errors.As(err, new(bisqueClientError)):
		writeError(w, http.StatusBadRequest, err)
	default:
		writeStoreError(w, err)
	}
}
