package store

import (
	"cmp"
	"encoding/json"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// collectionResourceFilter turns the request for the files of a folder into one for the library, so that both lists
// have one filter. A folder shows active files only.
func collectionResourceFilter(input domain.ResourceCollectionResourceListInput) domain.ResourceListInput {
	return domain.ResourceListInput{
		UserID:          input.UserID,
		OrgID:           input.OrgID,
		Query:           input.Query,
		Kind:            input.Kind,
		Source:          input.Source,
		ProjectID:       input.ProjectID,
		Sharing:         input.Sharing,
		Tags:            input.Tags,
		Descriptors:     input.Descriptors,
		MetadataFilters: input.MetadataFilters,
		CreatedAfter:    input.CreatedAfter,
		CreatedBefore:   input.CreatedBefore,
		Status:          domain.ResourceStatusActive,
		Limit:           input.Limit,
		Offset:          input.Offset,
	}
}

func resourceFilterStatus(input domain.ResourceListInput) string {
	return cmp.Or(strings.TrimSpace(input.Status), domain.ResourceStatusActive)
}

// resourceMatchesFilter tells whether a file has what a list asks for, as resourceFilterSQL does in PostgreSQL. Who
// may see the file, and how it is shared, depends on the reader and is not decided here.
func resourceMatchesFilter(resource domain.ResourceRecord, input domain.ResourceListInput) bool {
	asked := func(want string, have string) bool {
		want = strings.TrimSpace(want)
		return want == "" || want == have
	}
	return strings.TrimSpace(resource.Status) == resourceFilterStatus(input) &&
		asked(input.Kind, resource.ResourceKind) &&
		asked(input.Source, resource.SourceType) &&
		asked(input.ProjectID, resource.ProjectID) &&
		resourceMatchesCreatedRange(resource, input.CreatedAfter, input.CreatedBefore) &&
		resourceMatchesTags(resource, input.Tags) &&
		resourceMatchesDescriptors(resource, input.Descriptors) &&
		resourceMatchesMetadataFilters(resource, input.MetadataFilters) &&
		resourceRecordMatchesQuery(resource, input.Query)
}

func resourceMatchesCreatedRange(resource domain.ResourceRecord, createdAfter time.Time, createdBefore time.Time) bool {
	return (createdAfter.IsZero() || !resource.CreatedAt.Before(createdAfter)) &&
		(createdBefore.IsZero() || !resource.CreatedAt.After(createdBefore))
}

func resourceMatchesTags(resource domain.ResourceRecord, required []string) bool {
	return containsAll(resourceTagKeys(tagsForResource(resource)), resourceTagKeys(required))
}

func containsAll(have []string, wanted []string) bool {
	return !slices.ContainsFunc(wanted, func(value string) bool { return !slices.Contains(have, value) })
}

func resourceRecordMatchesQuery(resource domain.ResourceRecord, query string) bool {
	return resourceMatchesParsedSearchQuery(resource, parseResourceSearchQuery(query))
}

// resourceDescriptorPaths are the places in the metadata of a file that describe what it shows.
var resourceDescriptorPaths = []string{
	"label",
	"labels",
	"descriptor",
	"descriptors",
	"scientific_descriptor",
	"scientific_descriptors",
	"diagnosis",
	"diagnoses",
	"modality",
	"organism",
	"species",
	"data_agent.caption_resources.caption",
	"data_agent.caption_resources.summary",
	"data_agent.extract_metadata.caption",
	"data_agent.extract_metadata.summary",
	"data_agent.extract_metadata.label",
	"data_agent.extract_metadata.labels",
	"data_agent.extract_metadata.descriptor",
	"data_agent.extract_metadata.descriptors",
	"data_agent.extract_metadata.scientific_descriptor",
	"data_agent.extract_metadata.scientific_descriptors",
	"data_agent.quality_check_resources.summary",
	"data_agent.organize_resources.summary",
}

// resourceMatchesDescriptors tells whether each descriptor is a tag of the file or part of a text that describes it.
func resourceMatchesDescriptors(resource domain.ResourceRecord, required []string) bool {
	wanted := resourceTagKeys(required)
	if len(wanted) == 0 {
		return true
	}
	tags := resourceTagKeys(tagsForResource(resource))
	metadata := plainJSON(resource.Metadata)
	var texts []string
	for _, path := range resourceDescriptorPaths {
		value, _ := metadataAt(metadata, strings.Split(path, "."))
		elements, isList := value.([]any)
		if !isList {
			elements = []any{value}
		}
		for _, element := range elements {
			texts = append(texts, metadataText(element))
		}
	}
	return !slices.ContainsFunc(wanted, func(descriptor string) bool {
		return !slices.Contains(tags, descriptor) &&
			!slices.ContainsFunc(texts, func(text string) bool { return strings.Contains(text, descriptor) })
	})
}

// metadataCondition is a metadata filter, ready to compare.
type metadataCondition struct {
	Path     []string
	Operator string
	Text     string   // in lower case
	Number   *float64 // when the text is one
}

func metadataConditions(filters []domain.ResourceMetadataFilter) []metadataCondition {
	conditions := make([]metadataCondition, 0, len(filters))
	for _, filter := range filters {
		condition := metadataCondition{
			Path:     strings.Split(strings.TrimSpace(filter.Path), "."),
			Operator: strings.ToLower(strings.TrimSpace(filter.Operator)),
			Text:     strings.ToLower(strings.TrimSpace(filter.Value)),
		}
		if number, ok := parseLooseResourceSearchNumber(condition.Text); ok {
			condition.Number = &number
		}
		conditions = append(conditions, condition)
	}
	return conditions
}

func resourceMatchesMetadataFilters(resource domain.ResourceRecord, filters []domain.ResourceMetadataFilter) bool {
	conditions := metadataConditions(filters)
	if len(conditions) == 0 {
		return true
	}
	metadata := plainJSON(resource.Metadata)
	return !slices.ContainsFunc(conditions, func(condition metadataCondition) bool { return !condition.holds(metadata) })
}

func (condition metadataCondition) holds(metadata any) bool {
	value, found := metadataAt(metadata, condition.Path)
	if condition.Operator == "exists" {
		return found
	}
	if value == nil {
		return false
	}
	text := metadataText(value)
	if condition.Operator == "contains" {
		return strings.Contains(text, condition.Text)
	}
	if condition.Operator == "eq" && text == condition.Text {
		return true
	}
	number, isNumber := metadataNumber(value)
	return isNumber && condition.Number != nil && compareResourceSearchNumber(number, condition.Operator, *condition.Number)
}

// plainJSON gives metadata the types that it has when it comes back from the database.
func plainJSON(metadata domain.JSONMap) any {
	var plain any
	encoded, err := json.Marshal(metadata)
	if err != nil || json.Unmarshal(encoded, &plain) != nil {
		return nil
	}
	return plain
}

// metadataAt follows a path like acquisition.channels.0.name.
func metadataAt(value any, path []string) (any, bool) {
	for _, part := range path {
		switch parent := value.(type) {
		case map[string]any:
			child, ok := parent[part]
			if !ok {
				return nil, false
			}
			value = child
		case []any:
			position, err := strconv.Atoi(part)
			if err != nil || position < 0 || position >= len(parent) {
				return nil, false
			}
			value = parent[position]
		default:
			return nil, false
		}
	}
	return value, true
}

// metadataText returns a value as text in lower case: null as nothing, lists and objects as JSON.
func metadataText(value any) string {
	switch typed := value.(type) {
	case nil:
		return ""
	case string:
		return strings.ToLower(typed)
	case float64:
		return strconv.FormatFloat(typed, 'f', -1, 64)
	}
	encoded, _ := json.Marshal(value)
	return strings.ToLower(string(encoded))
}

const plainNumberPattern = `^[+-]?[0-9]+(\.[0-9]+)?$`

var plainNumber = regexp.MustCompile(plainNumberPattern)

// metadataNumber reads a number, also one that was stored as text.
func metadataNumber(value any) (float64, bool) {
	switch typed := value.(type) {
	case float64:
		return typed, true
	case string:
		if plainNumber.MatchString(typed) {
			return parseLooseResourceSearchNumber(typed)
		}
	}
	return 0, false
}
