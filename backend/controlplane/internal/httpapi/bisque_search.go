package httpapi

import (
	"context"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

type bisqueSearchRequest struct {
	ResourceType    string                 `json:"resource_type"`
	TagQuery        string                 `json:"tag_query"`
	TagOrder        string                 `json:"tag_order"`
	Query           string                 `json:"query"`
	NameContains    string                 `json:"name_contains"`
	Extensions      []string               `json:"extensions"`
	FileExtensions  []string               `json:"file_extensions"`
	MetadataFilters []bisqueMetadataFilter `json:"metadata_filters"`
	Scope           string                 `json:"scope"`
	Sort            string                 `json:"sort"`
	Limit           int                    `json:"limit"`
	Offset          int                    `json:"offset"`
	CountAll        bool                   `json:"count_all"`
}

// bisqueMetadataFilter compares a resource tag against a value. Numeric
// comparisons (gt/gte/lt/lte) are evaluated client-side because BisQue's
// tag_query compares numeric tags lexically ("7" > "50", "100" < "50"), which
// silently returns wrong results for relational queries such as "age above 50".
type bisqueMetadataFilter struct {
	Tag   string `json:"tag"`
	Op    string `json:"op"`
	Value string `json:"value"`
}

type bisqueSearchResponse struct {
	Count   int              `json:"count"`
	Results []BisqueResource `json:"results"`
}

func (deps ServerDeps) handleBisqueSearch(w http.ResponseWriter, r *http.Request) {
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	authority, authorized := deps.authorizeBisqueRequest(w, r)
	if !authorized {
		return
	}
	var req bisqueSearchRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	response, err := deps.Bisque.Search(r.Context(), req, authority.Credentials)
	if err != nil {
		writeBisqueError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, response)
}

func (service *BisqueService) Search(ctx context.Context, req bisqueSearchRequest, credentials BisqueCredentials) (bisqueSearchResponse, error) {
	resourceType := strings.TrimSpace(req.ResourceType)
	if resourceType == "" {
		resourceType = "image"
	}
	if !bisqueResourceTypePattern.MatchString(resourceType) {
		return bisqueSearchResponse{}, bisqueClientError("unsafe BisQue resource type")
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 25
	}
	if limit > 100 {
		limit = 100
	}
	if _, err := resolveBisqueMetadataFilters(req.MetadataFilters); err != nil {
		return bisqueSearchResponse{}, err
	}
	filters := bisqueSearchFiltersFromRequest(req)
	if filters.enabled() {
		results, total, err := service.filteredSearchResults(ctx, resourceType, req, filters, limit, credentials)
		if err != nil {
			return bisqueSearchResponse{}, err
		}
		return bisqueSearchResponse{Count: total, Results: service.withLinks(results)}, nil
	}
	searchURL, err := service.searchURL(resourceType, req, limit, req.Offset, false)
	if err != nil {
		return bisqueSearchResponse{}, err
	}
	answer, err := service.fetch(ctx, http.MethodGet, searchURL, nil, "", credentials)
	if err != nil {
		return bisqueSearchResponse{}, err
	}
	results, total := parseBisqueSearchResponse(answer)
	if req.CountAll {
		// Prefer BisQue's authoritative view=count total (one request); fall back
		// to paging only if the server doesn't answer with a count tag. The old
		// paging-and-sum path is O(N) requests and over-counted by one at exact
		// page-size multiples.
		if counted, ok, cerr := service.countViaViewCount(ctx, resourceType, req, credentials); cerr == nil && ok {
			total = counted
		} else {
			total, err = service.countAllSearchResults(ctx, resourceType, req, credentials)
			if err != nil {
				return bisqueSearchResponse{}, err
			}
		}
	}
	results = service.withLinks(results)
	return bisqueSearchResponse{Count: total, Results: results}, nil
}

func (service *BisqueService) searchURL(resourceType string, req bisqueSearchRequest, limit int, offset int, includeZeroOffset bool) (string, error) {
	endpoint := service.endpoint("/data_service/" + resourceType + "/")
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return "", err
	}
	query := parsed.Query()
	if tagQuery := strings.TrimSpace(req.TagQuery); tagQuery != "" {
		query.Set("tag_query", tagQuery)
	}
	if tagOrder := bisqueTagOrder(req); tagOrder != "" {
		query.Set("tag_order", tagOrder)
	}
	filters := bisqueSearchFiltersFromRequest(req)
	if textQuery := bisqueServerTextQuery(req, filters); textQuery != "" {
		query.Set("query", textQuery)
	}
	query.Set("wpublic", bisqueWPublicScope(req.Scope))
	if len(filters.metadata) > 0 {
		// Tag values are only serialized at view=full; client-side metadata
		// filtering needs them present in each resource element.
		query.Set("view", "full")
	}
	query.Set("limit", strconv.Itoa(limit))
	if offset > 0 || includeZeroOffset {
		query.Set("offset", strconv.Itoa(offset))
	}
	parsed.RawQuery = query.Encode()
	return parsed.String(), nil
}

func (service *BisqueService) filteredSearchResults(ctx context.Context, resourceType string, req bisqueSearchRequest, filters bisqueSearchFilters, limit int, credentials BisqueCredentials) ([]BisqueResource, int, error) {
	pageLimit := limit
	if req.CountAll || pageLimit < 100 {
		pageLimit = 100
	}
	if pageLimit > 700 {
		pageLimit = 700
	}
	preview := []BisqueResource{}
	total := 0
	for offset := max(0, req.Offset); ; offset += pageLimit {
		searchURL, err := service.searchURL(resourceType, req, pageLimit, offset, offset == 0 && req.Offset > 0)
		if err != nil {
			return nil, 0, err
		}
		answer, err := service.fetch(ctx, http.MethodGet, searchURL, nil, "", credentials)
		if err != nil {
			return nil, 0, err
		}
		resources := parseBisqueResources(answer)
		for _, resource := range resources {
			if !filters.matches(resource) {
				continue
			}
			if len(preview) < limit {
				preview = append(preview, resource)
			}
			total++
		}
		if !req.CountAll && len(preview) >= limit {
			return preview, len(preview), nil
		}
		if len(resources) < pageLimit {
			if req.CountAll {
				return preview, total, nil
			}
			return preview, len(preview), nil
		}
	}
}

func (service *BisqueService) countAllSearchResults(ctx context.Context, resourceType string, req bisqueSearchRequest, credentials BisqueCredentials) (int, error) {
	const pageLimit = 700
	total := 0
	for offset := 0; ; offset += pageLimit {
		searchURL, err := service.searchURL(resourceType, req, pageLimit, offset, true)
		if err != nil {
			return 0, err
		}
		answer, err := service.fetch(ctx, http.MethodGet, searchURL, nil, "", credentials)
		if err != nil {
			return 0, err
		}
		resources := parseBisqueResources(answer)
		total += len(resources)
		if len(resources) < pageLimit {
			return total, nil
		}
	}
}

type bisqueSearchFilters struct {
	nameContains string
	extensions   []string
	metadata     []bisqueResolvedMetadataFilter
}

func bisqueSearchFiltersFromRequest(req bisqueSearchRequest) bisqueSearchFilters {
	metadata, _ := resolveBisqueMetadataFilters(req.MetadataFilters)
	return bisqueSearchFilters{
		nameContains: strings.ToLower(strings.TrimSpace(req.NameContains)),
		extensions:   bisqueNormalizedExtensions(append(req.Extensions, req.FileExtensions...)),
		metadata:     metadata,
	}
}

func (filters bisqueSearchFilters) enabled() bool {
	return filters.nameContains != "" || len(filters.extensions) > 0 || len(filters.metadata) > 0
}

func (filters bisqueSearchFilters) matches(resource BisqueResource) bool {
	haystack := strings.ToLower(strings.Join([]string{
		resource.Name,
		resource.ResourceURI,
		resource.ResourceUniq,
		resource.ResourceType,
	}, " "))
	if filters.nameContains != "" && !strings.Contains(haystack, filters.nameContains) {
		return false
	}
	for _, filter := range filters.metadata {
		if !filter.matches(resource) {
			return false
		}
	}
	if len(filters.extensions) == 0 {
		return true
	}
	name := strings.ToLower(strings.TrimSpace(resource.Name))
	if name == "" {
		name = strings.ToLower(pathBaseFromURL(resource.ResourceURI))
	}
	for _, extension := range filters.extensions {
		if strings.HasSuffix(name, extension) {
			return true
		}
	}
	return false
}

var bisqueMetadataFilterOps = map[string]bool{
	"eq": true, "ne": true, "gt": true, "gte": true, "lt": true, "lte": true, "contains": true,
}

type bisqueResolvedMetadataFilter struct {
	tag      string
	op       string
	value    string
	valueLow string
	numeric  bool
	numValue float64
}

// resolveBisqueMetadataFilters validates and normalizes the requested metadata
// filters. Relational ops require a numeric value because they are evaluated
// numerically client-side (BisQue's lexical tag comparison is the bug this
// path exists to avoid).
func resolveBisqueMetadataFilters(raw []bisqueMetadataFilter) ([]bisqueResolvedMetadataFilter, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	resolved := make([]bisqueResolvedMetadataFilter, 0, len(raw))
	for _, filter := range raw {
		tag := strings.TrimSpace(filter.Tag)
		if tag == "" {
			return nil, bisqueClientError("BisQue metadata filter requires a tag name")
		}
		op := strings.ToLower(strings.TrimSpace(filter.Op))
		if op == "" {
			op = "eq"
		}
		if !bisqueMetadataFilterOps[op] {
			return nil, bisqueClientError("unsupported BisQue metadata filter op: " + op)
		}
		value := strings.TrimSpace(filter.Value)
		resolvedFilter := bisqueResolvedMetadataFilter{
			tag:      tag,
			op:       op,
			value:    value,
			valueLow: strings.ToLower(value),
		}
		if num, err := strconv.ParseFloat(value, 64); err == nil {
			resolvedFilter.numeric = true
			resolvedFilter.numValue = num
		}
		switch op {
		case "gt", "gte", "lt", "lte":
			if !resolvedFilter.numeric {
				return nil, bisqueClientError("BisQue metadata filter op " + op + " requires a numeric value")
			}
		}
		resolved = append(resolved, resolvedFilter)
	}
	return resolved, nil
}

func (filter bisqueResolvedMetadataFilter) matches(resource BisqueResource) bool {
	raw, ok := bisqueTagValue(resource, filter.tag)
	if !ok {
		return false
	}
	trimmed := strings.TrimSpace(raw)
	switch filter.op {
	case "contains":
		return strings.Contains(strings.ToLower(trimmed), filter.valueLow)
	case "eq":
		if filter.numeric {
			if num, err := strconv.ParseFloat(trimmed, 64); err == nil {
				return num == filter.numValue
			}
		}
		return strings.EqualFold(trimmed, filter.value)
	case "ne":
		if filter.numeric {
			if num, err := strconv.ParseFloat(trimmed, 64); err == nil {
				return num != filter.numValue
			}
		}
		return !strings.EqualFold(trimmed, filter.value)
	case "gt", "gte", "lt", "lte":
		num, err := strconv.ParseFloat(trimmed, 64)
		if err != nil {
			return false
		}
		switch filter.op {
		case "gt":
			return num > filter.numValue
		case "gte":
			return num >= filter.numValue
		case "lt":
			return num < filter.numValue
		case "lte":
			return num <= filter.numValue
		}
	}
	return false
}

func bisqueTagValue(resource BisqueResource, tag string) (string, bool) {
	if len(resource.Tags) == 0 {
		return "", false
	}
	if value, ok := resource.Tags[tag]; ok {
		return value, true
	}
	for name, value := range resource.Tags {
		if strings.EqualFold(name, tag) {
			return value, true
		}
	}
	return "", false
}

func bisqueNormalizedExtensions(rawExtensions []string) []string {
	seen := map[string]bool{}
	normalized := []string{}
	for _, raw := range rawExtensions {
		cleaned := strings.TrimSpace(strings.ToLower(raw))
		if cleaned == "" {
			continue
		}
		cleaned = strings.TrimPrefix(cleaned, ".")
		candidates := []string{cleaned}
		if cleaned == "nifti" {
			candidates = []string{"nii", "nii.gz", "nifti"}
		}
		for _, candidate := range candidates {
			candidate = "." + strings.TrimPrefix(strings.TrimSpace(candidate), ".")
			if candidate == "." || seen[candidate] {
				continue
			}
			seen[candidate] = true
			normalized = append(normalized, candidate)
		}
	}
	return normalized
}

func bisqueServerTextQuery(req bisqueSearchRequest, filters bisqueSearchFilters) string {
	if textQuery := strings.TrimSpace(req.Query); textQuery != "" {
		return textQuery
	}
	if nameContains := strings.TrimSpace(req.NameContains); nameContains != "" {
		return nameContains
	}
	if len(filters.extensions) == 1 {
		return filters.extensions[0]
	}
	return ""
}

func bisqueTagOrder(req bisqueSearchRequest) string {
	if tagOrder := strings.TrimSpace(req.TagOrder); tagOrder != "" {
		return tagOrder
	}
	switch strings.ToLower(strings.TrimSpace(req.Sort)) {
	case "recent", "newest", "latest", "modified_desc", "created_desc":
		return "@ts:desc"
	case "oldest", "modified_asc", "created_asc":
		return "@ts:asc"
	case "name", "name_asc":
		return "@name"
	case "name_desc":
		return "@name:desc"
	default:
		return ""
	}
}

func bisqueWPublicScope(scope string) string {
	cleaned := strings.ToLower(strings.TrimSpace(scope))
	switch cleaned {
	case "", "default", "owner,shared", "shared,owner":
		return "owner,shared"
	case "owner", "mine", "my":
		return "owner"
	case "shared":
		return "shared"
	case "public":
		return "1"
	case "all":
		return "owner,shared,1"
	default:
		if bisqueScopePattern.MatchString(cleaned) {
			return strings.ReplaceAll(cleaned, " ", "")
		}
		return "owner,shared"
	}
}
