package httpapi

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2BisqueSearchUsesLinkedAccountCredentials(t *testing.T) {
	t.Parallel()

	var gotAuth string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		if r.URL.Path != "/data_service/image/" {
			t.Fatalf("BisQue path = %q, want /data_service/image/", r.URL.Path)
		}
		if r.URL.Query().Get("tag_query") != "species:prairie_dog" {
			t.Fatalf("tag_query = %q", r.URL.Query().Get("tag_query"))
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/abc" name="prairie.jpg" resource_uniq="abc"><tag name="species" value="prairie_dog"/></image></response>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","tag_query":"species:prairie_dog","limit":5}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("ada:secret"))
	if gotAuth != wantAuth {
		t.Fatalf("Authorization = %q, want linked account basic auth", gotAuth)
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if body["count"].(float64) != 1 {
		t.Fatalf("search count = %#v, want 1", body["count"])
	}
	results := body["results"].([]any)
	first := results[0].(map[string]any)
	if first["resource_uri"] != bisque.URL+"/data_service/image/abc" || first["name"] != "prairie.jpg" {
		t.Fatalf("first result = %#v", first)
	}
}

func TestV2BisqueSearchUsesBisqueResponseCountWhenAvailable(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/data_service/image/" {
			t.Fatalf("BisQue path = %q, want /data_service/image/", r.URL.Path)
		}
		if r.URL.Query().Get("limit") != "1" {
			t.Fatalf("limit = %q, want 1", r.URL.Query().Get("limit"))
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<response count="42"><image uri="` + bisque.URL + `/data_service/image/abc" name="prairie.jpg" resource_uniq="abc"/></response>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if body["count"].(float64) != 42 {
		t.Fatalf("search count = %#v, want BisQue response total 42", body["count"])
	}
	results := body["results"].([]any)
	if len(results) != 1 {
		t.Fatalf("results length = %d, want only returned page length 1", len(results))
	}
}

func TestV2BisqueSearchSkipsDataServiceListWrapper(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource uri="` + bisque.URL + `/data_service/image/?limit=1&amp;view=short"><image uri="` + bisque.URL + `/data_service/image/abc" name="prairie.jpg" resource_uniq="abc"/></resource>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if body["count"].(float64) != 1 {
		t.Fatalf("search count = %#v, want only child image counted", body["count"])
	}
	results := body["results"].([]any)
	first := results[0].(map[string]any)
	if first["resource_type"] != "image" || first["resource_uniq"] != "abc" {
		t.Fatalf("first result = %#v, want concrete image child", first)
	}
}

func TestV2BisqueSearchCanCountAllPagesWhenBisqueOmitsTotal(t *testing.T) {
	t.Parallel()

	var requestedOffsets []string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/data_service/image/" {
			t.Fatalf("BisQue path = %q, want /data_service/image/", r.URL.Path)
		}
		if r.URL.Query().Get("tag_query") != "owner:amil" {
			t.Fatalf("tag_query = %q, want owner:amil", r.URL.Query().Get("tag_query"))
		}
		if r.URL.Query().Get("wpublic") != "owner,shared" {
			t.Fatalf("wpublic = %q, want owner,shared", r.URL.Query().Get("wpublic"))
		}
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Query().Get("view") == "count" {
			// Simulate a BisQue that does not answer view=count (no count tag),
			// which forces the paging fallback this test exercises.
			_, _ = w.Write([]byte(`<resource/>`))
			return
		}
		requestedOffsets = append(requestedOffsets, r.URL.Query().Get("offset"))
		switch r.URL.Query().Get("offset") {
		case "":
			if r.URL.Query().Get("limit") != "1" {
				t.Fatalf("preview limit = %q, want 1", r.URL.Query().Get("limit"))
			}
			_, _ = w.Write([]byte(`<resource><image uri="` + bisque.URL + `/data_service/image/first" name="first.jpg" resource_uniq="first"/></resource>`))
		case "0":
			if r.URL.Query().Get("limit") != "700" {
				t.Fatalf("count page limit = %q, want 700", r.URL.Query().Get("limit"))
			}
			_, _ = w.Write([]byte(`<resource><image uri="` + bisque.URL + `/data_service/image/1" name="one.jpg" resource_uniq="one"/><image uri="` + bisque.URL + `/data_service/image/2" name="two.jpg" resource_uniq="two"/></resource>`))
		default:
			t.Fatalf("unexpected count offset %q", r.URL.Query().Get("offset"))
		}
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","tag_query":"owner:amil","limit":1,"count_all":true}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if body["count"].(float64) != 2 {
		t.Fatalf("search count = %#v, want counted total 2", body["count"])
	}
	results := body["results"].([]any)
	if len(results) != 1 {
		t.Fatalf("results length = %d, want preview page length 1", len(results))
	}
	if strings.Join(requestedOffsets, ",") != ",0" {
		t.Fatalf("requested offsets = %#v, want preview then count page", requestedOffsets)
	}
}

func TestV2BisqueSearchSupportsOwnerScopeRecencyAndNameExtensionFilters(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/data_service/image/" {
			t.Fatalf("BisQue path = %q, want /data_service/image/", r.URL.Path)
		}
		if r.URL.Query().Get("wpublic") != "owner" {
			t.Fatalf("wpublic = %q, want owner", r.URL.Query().Get("wpublic"))
		}
		if r.URL.Query().Get("tag_order") != "@ts:desc" {
			t.Fatalf("tag_order = %q, want @ts:desc", r.URL.Query().Get("tag_order"))
		}
		if r.URL.Query().Get("query") != "EnrNE_" {
			t.Fatalf("query = %q, want EnrNE_", r.URL.Query().Get("query"))
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource total="3">
			<image uri="` + bisque.URL + `/data_service/image/png" name="EnrNE_recent.PNG" resource_uniq="png"/>
			<image uri="` + bisque.URL + `/data_service/image/jpg" name="EnrNE_old.jpg" resource_uniq="jpg"/>
			<image uri="` + bisque.URL + `/data_service/image/other" name="Other_recent.PNG" resource_uniq="other"/>
		</resource>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","scope":"owner","sort":"recent","name_contains":"EnrNE_","extensions":["png"],"limit":10}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if body["count"].(float64) != 1 {
		t.Fatalf("search count = %#v, want filtered total 1", body["count"])
	}
	results := body["results"].([]any)
	if len(results) != 1 {
		t.Fatalf("results length = %d, want 1 filtered PNG", len(results))
	}
	first := results[0].(map[string]any)
	if first["name"] != "EnrNE_recent.PNG" {
		t.Fatalf("first result = %#v, want only matching PNG", first)
	}
}

func TestV2BisqueSearchFiltersNiftiFileExtensions(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/data_service/file/" {
			t.Fatalf("BisQue path = %q, want /data_service/file/", r.URL.Path)
		}
		if r.URL.Query().Get("wpublic") != "owner" {
			t.Fatalf("wpublic = %q, want owner", r.URL.Query().Get("wpublic"))
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource>
			<file uri="` + bisque.URL + `/data_service/file/nii" name="brain.NII" resource_uniq="nii"/>
			<file uri="` + bisque.URL + `/data_service/file/niigz" name="mask.nii.gz" resource_uniq="niigz"/>
			<file uri="` + bisque.URL + `/data_service/file/nifti" name="atlas.nifti" resource_uniq="nifti"/>
			<file uri="` + bisque.URL + `/data_service/file/txt" name="notes.txt" resource_uniq="txt"/>
		</resource>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"file","scope":"owner","extensions":["nii","nii.gz","nifti"],"limit":10}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if body["count"].(float64) != 3 {
		t.Fatalf("search count = %#v, want 3 filtered NIfTI files", body["count"])
	}
	results := body["results"].([]any)
	names := make([]string, 0, len(results))
	for _, result := range results {
		names = append(names, result.(map[string]any)["name"].(string))
	}
	if strings.Join(names, ",") != "brain.NII,mask.nii.gz,atlas.nifti" {
		t.Fatalf("result names = %v, want only NIfTI files", names)
	}
}

func TestV2BisqueSearchNumericMetadataFilterBeatsLexicalComparison(t *testing.T) {
	t.Parallel()

	var gotView string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotView = r.URL.Query().Get("view")
		if r.URL.Query().Get("tag_query") != "modality:CT" {
			t.Fatalf("tag_query = %q, want modality:CT", r.URL.Query().Get("tag_query"))
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(ctScanFixtureXML(bisque.URL)))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	searchNames := func(payload string) []string {
		req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
		}
		var body map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("decode search response: %v", err)
		}
		results := body["results"].([]any)
		names := make([]string, 0, len(results))
		for _, result := range results {
			names = append(names, result.(map[string]any)["name"].(string))
		}
		return names
	}

	gt50 := searchNames(`{"resource_type":"image","tag_query":"modality:CT","metadata_filters":[{"tag":"age","op":"gt","value":"50"}],"count_all":true,"limit":25}`)
	if gotView != "full" {
		t.Fatalf("view = %q, want full so tags are serialized for client-side filtering", gotView)
	}
	// Numerically correct: 52, 61, 100. NOT 7 (lexically "7">"50") and includes
	// 100 (lexically "100"<"50"). 44 and 50 excluded.
	if strings.Join(gt50, ",") != "ct_head_age52.nii.gz,ct_abdomen_age61.nii.gz,ct_spine_age100.nii.gz" {
		t.Fatalf("age>50 results = %v, want {52,61,100}", gt50)
	}

	gte50 := searchNames(`{"resource_type":"image","tag_query":"modality:CT","metadata_filters":[{"tag":"age","op":"gte","value":"50"}],"count_all":true,"limit":25}`)
	// Server-order preserved: 52, 61, 100, 50 (knee=50 now included vs the gt case).
	if strings.Join(gte50, ",") != "ct_head_age52.nii.gz,ct_abdomen_age61.nii.gz,ct_spine_age100.nii.gz,ct_knee_age50.nii.gz" {
		t.Fatalf("age>=50 results = %v, want {52,61,100,50}", gte50)
	}

	pediatric := searchNames(`{"resource_type":"image","tag_query":"modality:CT","metadata_filters":[{"tag":"age","op":"lt","value":"18"}],"count_all":true,"limit":25}`)
	if strings.Join(pediatric, ",") != "ct_pelvis_age7.nii.gz" {
		t.Fatalf("age<18 results = %v, want only age 7", pediatric)
	}

	band := searchNames(`{"resource_type":"image","tag_query":"modality:CT","metadata_filters":[{"tag":"age","op":"gte","value":"44"},{"tag":"age","op":"lte","value":"52"}],"count_all":true,"limit":25}`)
	if strings.Join(band, ",") != "ct_chest_age44.nii.gz,ct_head_age52.nii.gz,ct_knee_age50.nii.gz" {
		t.Fatalf("44<=age<=52 results = %v, want {44,52,50}", band)
	}
}

func TestBisqueClientViewURLIsCanonicalUnescaped(t *testing.T) {
	t.Parallel()

	service := NewBisqueService(BisqueServiceConfig{
		RootURL:      "https://bisque2.ece.ucsb.edu",
		AllowedRoots: []string{"https://bisque2.ece.ucsb.edu"},
		HTTPClient:   http.DefaultClient,
	})

	got := service.clientViewURL("https://bisque2.ece.ucsb.edu/data_service/00-LLkbXPVgwiddnNQcTSPEKk")
	want := "https://bisque2.ece.ucsb.edu/client_service/view?resource=https://bisque2.ece.ucsb.edu/data_service/00-LLkbXPVgwiddnNQcTSPEKk"
	if got != want {
		t.Fatalf("clientViewURL = %q, want canonical unescaped %q", got, want)
	}
	if strings.Contains(got, "%3A") || strings.Contains(got, "%2F") {
		t.Fatalf("client view URL must not percent-encode the resource reference: %q", got)
	}

	// A relative resource URI is resolved against the configured root so the
	// viewer always receives an absolute resource reference.
	rel := service.clientViewURL("/data_service/00-REL")
	if rel != "https://bisque2.ece.ucsb.edu/client_service/view?resource=https://bisque2.ece.ucsb.edu/data_service/00-REL" {
		t.Fatalf("relative resource URI not resolved to absolute view URL: %q", rel)
	}
}

func TestV2BisqueSearchResultsCarryCanonicalViewURL(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource><image uri="` + bisque.URL + `/data_service/00-abc" name="scan.png" resource_uniq="00-abc"/></resource>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body bisqueSearchResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if len(body.Results) != 1 {
		t.Fatalf("results = %+v, want one", body.Results)
	}
	want := bisque.URL + "/client_service/view?resource=" + bisque.URL + "/data_service/00-abc"
	if body.Results[0].ClientViewURL != want {
		t.Fatalf("client_view_url = %q, want canonical unescaped %q", body.Results[0].ClientViewURL, want)
	}
}

func TestV2BisqueSearchEnrichesMexStatusAndModule(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/data_service/mex/" {
			t.Fatalf("path = %q, want /data_service/mex/", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource>` +
			`<mex uri="` + bisque.URL + `/data_service/00-A" resource_uniq="00-A" name="nph_prediction_V2" type="` + bisque.URL + `/data_service/00-MOD" value="FINISHED" created="2026-06-12T01:07:16"/>` +
			`<mex uri="` + bisque.URL + `/data_service/00-B" resource_uniq="00-B" name="CellSegment3DUnet" type="` + bisque.URL + `/data_service/00-MOD2" value="FAILED" created="2023-03-01T03:37:50"/>` +
			`</resource>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"mex","scope":"owner","sort":"recent","limit":10}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body bisqueSearchResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode search response: %v", err)
	}
	if len(body.Results) != 2 {
		t.Fatalf("results = %+v, want two mex runs", body.Results)
	}
	if body.Results[0].Status != "FINISHED" || body.Results[0].ModuleName != "nph_prediction_V2" {
		t.Fatalf("first run = %+v, want enriched status+module", body.Results[0])
	}
	if body.Results[1].Status != "FAILED" {
		t.Fatalf("second run status = %q, want FAILED", body.Results[1].Status)
	}
	if body.Results[0].ImageServiceURL != "" {
		t.Fatalf("mex search result must not get image_service_url: %q", body.Results[0].ImageServiceURL)
	}
}

func TestV2BisqueSearchRejectsNonNumericRelationalFilter(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       "https://bisque.example.test",
			HTTPClient:    http.DefaultClient,
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","metadata_filters":[{"tag":"age","op":"gt","value":"old"}]}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d body=%s, want 400 for non-numeric relational filter", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "numeric value") {
		t.Fatalf("error body = %s, want numeric-value guidance", rec.Body.String())
	}
}

func TestV2BisqueSearchPrefersLinkedSessionCredentialsOverFallback(t *testing.T) {
	t.Parallel()

	var gotAuth string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="linked-user"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/session" name="session-owned.jpg" resource_uniq="session"/></response>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "fallback-user",
			DevPassword:   "fallback-secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"linked-user","password":"linked-secret"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	if len(loginRec.Result().Cookies()) == 0 {
		t.Fatalf("login did not set linked-account cookie")
	}

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
	req.Header.Set("Content-Type", "application/json")
	req.AddCookie(loginRec.Result().Cookies()[0])
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("linked-user:linked-secret"))
	if gotAuth != wantAuth {
		t.Fatalf("Authorization = %q, want linked session credentials", gotAuth)
	}
	if strings.Contains(gotAuth, "fallback") {
		t.Fatalf("Authorization unexpectedly used fallback credentials: %q", gotAuth)
	}
}

func TestWorkerBisqueSearchUsesRunScopedSessionInWorkOSMode(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	gotAuths := []string{}
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		gotAuths = append(gotAuths, r.Header.Get("Authorization"))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource><image uri="` + bisque.URL + `/data_service/00-abc" name="scan.png" resource_uniq="00-abc"/></resource>`))
	}))
	defer bisque.Close()

	memory := store.NewMemoryStore()
	thread, err := memory.CreateThread(context.Background(), domain.CreateThreadInput{Title: "worker"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{4}, 32), "worker-test-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	credentialStore := NewPersistentBisqueCredentialStore(memory, cipher, bisque.URL)
	sessionID, err := credentialStore.PutLinked(context.Background(), BisqueCredentialLinkInput{
		Credentials: BisqueCredentials{Username: "amil", Password: "bean123"},
		UserID:      "workos:user_e2e",
		OrgID:       "workos-org",
		RootURL:     bisque.URL,
	})
	if err != nil {
		t.Fatalf("PutLinked: %v", err)
	}
	run, err := memory.CreateRun(context.Background(), domain.CreateRunInput{
		ThreadID: thread.ThreadID,
		UserID:   "workos:user_e2e",
		Goal:     "bisque worker test",
		Metadata: testRunAuthorityMetadata("workos:user_e2e", "workos-org", bisque.URL, sessionID),
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	lease := startTestWorkerRunLease(t, memory, run.RunID, "worker-a")

	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             memory,
		WorkerToken:       "worker-secret",
		WorkOS:            testWorkOSAuth(t, WorkOSAuthConfig{}),
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	makeSearch := func(workerToken string, runID string, bisqueSession string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
		req.Header.Set("Content-Type", "application/json")
		if workerToken != "" {
			req.Header.Set("X-Ultra-Worker-Token", workerToken)
		}
		if runID != "" {
			req.Header.Set("X-Ultra-Run-Id", runID)
		}
		if bisqueSession != "" {
			req.Header.Set("X-Ultra-Bisque-Session-Id", bisqueSession)
		}
		if runID != "" {
			req.Header.Set("X-Ultra-Worker-Id", "worker-a")
			req.Header.Set("X-Ultra-Run-Lease-Token", lease.LeaseToken)
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// Without any credentials the protected group rejects the request.
	if rec := makeSearch("", "", ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous search status = %d, want 401", rec.Code)
	}
	// A valid worker token alone (no run) is not enough for bisque endpoints.
	if rec := makeSearch("worker-secret", "", sessionID); rec.Code != http.StatusUnauthorized {
		t.Fatalf("worker search without run status = %d, want 401", rec.Code)
	}
	// Worker token + run whose metadata matches the session uses linked credentials.
	if rec := makeSearch("worker-secret", run.RunID, sessionID); rec.Code != http.StatusOK {
		t.Fatalf("worker search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("amil:bean123"))
	mu.Lock()
	lastAuth := gotAuths[len(gotAuths)-1]
	mu.Unlock()
	if lastAuth != wantAuth {
		t.Fatalf("Authorization = %q, want linked run-scoped credentials", lastAuth)
	}
	// A session id that does not match the immutable run binding fails closed.
	if rec := makeSearch("worker-secret", run.RunID, "bisque_session_stolen"); rec.Code != http.StatusUnauthorized {
		t.Fatalf("mismatched session search status = %d, want 401", rec.Code)
	}
	// An invalid worker token is rejected outright.
	if rec := makeSearch("wrong-secret", run.RunID, sessionID); rec.Code != http.StatusUnauthorized {
		t.Fatalf("invalid worker token status = %d, want 401", rec.Code)
	}
}

func TestV2BisqueSearchIgnoresWorkerSessionHeaderWithoutWorkerAuthority(t *testing.T) {
	t.Parallel()

	var gotAuth string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="linked-user"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/linked" name="linked.jpg" resource_uniq="linked"/></response>`))
	}))
	defer bisque.Close()

	credentialStore := NewBisqueCredentialStore()
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "fallback-user",
			DevPassword:   "fallback-secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"linked-user","password":"linked-secret"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	sessionID := linkedBisqueSessionIDFromCookie(t, loginRec.Result().Cookies())
	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-Run-Id", "run-linked")
	req.Header.Set("X-Ultra-Bisque-Session-Id", sessionID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("fallback-user:fallback-secret"))
	if gotAuth != wantAuth {
		t.Fatalf("Authorization = %q, want direct-user fallback credentials", gotAuth)
	}
	if strings.Contains(gotAuth, "linked-secret") {
		t.Fatalf("worker-only session header leaked linked credentials into a direct request: %q", gotAuth)
	}
}
