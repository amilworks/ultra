package httpapi

import (
	"encoding/xml"
	"errors"
	"net/http"
	"strconv"
	"strings"
)

type bisqueDatasetMemberXML struct {
	XMLName xml.Name `xml:"value"`
	Index   int      `xml:"index,attr"`
	Type    string   `xml:"type,attr"`
	URI     string   `xml:",chardata"`
}

type bisqueDatasetXML struct {
	XMLName xml.Name                 `xml:"dataset"`
	Name    string                   `xml:"name,attr"`
	Members []bisqueDatasetMemberXML `xml:"value"`
}

func bisqueFirstMexResource(resources []BisqueResource) *BisqueResource {
	for i := range resources {
		if strings.EqualFold(resources[i].ResourceType, "mex") {
			return &resources[i]
		}
	}
	return nil
}

type bisqueXMLResource struct {
	XMLName      xml.Name
	Count        string              `xml:"count,attr"`
	Total        string              `xml:"total,attr"`
	Type         string              `xml:"type,attr"`
	URI          string              `xml:"uri,attr"`
	Name         string              `xml:"name,attr"`
	Value        string              `xml:"value,attr"`
	Created      string              `xml:"created,attr"`
	TS           string              `xml:"ts,attr"`
	ResourceUniq string              `xml:"resource_uniq,attr"`
	Tags         []bisqueXMLTag      `xml:"tag"`
	Children     []bisqueXMLResource `xml:",any"`
}

// bisqueXMLTag is recursive so nested MEX containers — <tag name="outputs">
// holding <tag name="Segmentation" type="image" value="...">  — are preserved
// rather than flattened away.
type bisqueXMLTag struct {
	Name  string         `xml:"name,attr"`
	Type  string         `xml:"type,attr"`
	Value string         `xml:"value,attr"`
	Tags  []bisqueXMLTag `xml:"tag"`
}

func bisqueXMLHasTag(resource bisqueXMLResource, name string) bool {
	for _, tag := range resource.Tags {
		if strings.EqualFold(strings.TrimSpace(tag.Name), name) {
			return true
		}
	}
	for _, child := range resource.Children {
		if bisqueXMLHasTag(child, name) {
			return true
		}
	}
	return false
}

func parseBisqueResources(root bisqueXMLResource) []BisqueResource {
	resources := []BisqueResource{}
	collectBisqueResources(root, &resources)
	return resources
}

func parseBisqueSearchResponse(root bisqueXMLResource) ([]BisqueResource, int) {
	resources := parseBisqueResources(root)
	return resources, bisqueSearchCount(root, len(resources))
}

func bisqueSearchCount(root bisqueXMLResource, fallback int) int {
	for _, candidate := range []string{root.Total, root.Count} {
		total, err := strconv.Atoi(strings.TrimSpace(candidate))
		if err == nil && total >= 0 {
			return total
		}
	}
	return fallback
}

func collectBisqueResources(parsed bisqueXMLResource, resources *[]BisqueResource) {
	if isBisqueResourceElement(parsed.XMLName.Local) && !isBisqueWrapperResource(parsed) {
		tags := map[string]string{}
		for _, tag := range parsed.Tags {
			if tag.Name != "" {
				tags[tag.Name] = tag.Value
			}
		}
		resource := BisqueResource{
			ResourceURI:  strings.TrimSpace(parsed.URI),
			Name:         strings.TrimSpace(parsed.Name),
			ResourceUniq: strings.TrimSpace(parsed.ResourceUniq),
			ResourceType: parsed.XMLName.Local,
			Tags:         tags,
		}
		if strings.EqualFold(parsed.XMLName.Local, "mex") {
			enrichBisqueMexResource(&resource, parsed)
		}
		*resources = append(*resources, resource)
	}
	for _, child := range parsed.Children {
		collectBisqueResources(child, resources)
	}
}

// enrichBisqueMexResource lifts a module run's status, module reference, and
// nested input/output parameters out of the raw XML. Status is the mex element's
// own value attribute and the module is its type attribute (a module URI) — both
// of which the generic resource parser drops. Inputs/outputs are only present at
// view=deep; in list (short) views they are absent and these slices stay empty.
func enrichBisqueMexResource(resource *BisqueResource, parsed bisqueXMLResource) {
	resource.Status = strings.TrimSpace(parsed.Value)
	resource.ModuleName = strings.TrimSpace(parsed.Name)
	if moduleURI := strings.TrimSpace(parsed.Type); strings.Contains(moduleURI, "/data_service/") {
		resource.ModuleURI = moduleURI
	}
	resource.CreatedAt = firstNonEmpty(strings.TrimSpace(parsed.Created), strings.TrimSpace(parsed.TS))
	for _, tag := range parsed.Tags {
		switch strings.ToLower(strings.TrimSpace(tag.Name)) {
		case "inputs":
			resource.Inputs = bisqueMexParamsFromContainer(tag)
		case "outputs":
			resource.Outputs = bisqueMexParamsFromContainer(tag)
		case "start-time":
			resource.StartedAt = strings.TrimSpace(tag.Value)
		}
	}
}

func bisqueMexParamsFromContainer(container bisqueXMLTag) []BisqueMexParam {
	params := make([]BisqueMexParam, 0, len(container.Tags))
	for _, tag := range container.Tags {
		name := strings.TrimSpace(tag.Name)
		if name == "" {
			continue
		}
		paramType := strings.TrimSpace(tag.Type)
		value := strings.TrimSpace(tag.Value)
		param := BisqueMexParam{Name: name, Type: paramType, Value: value}
		if bisqueParamIsResourceReference(paramType, value) {
			param.ResourceURI = value
			param.ResourceUniq = pathBaseFromURL(value)
		}
		params = append(params, param)
	}
	return params
}

// bisqueParamIsResourceReference reports whether a MEX param value points at a
// BisQue resource (so it gets a viewable link and can be downloaded) rather than
// being a scalar like a number or threshold.
func bisqueParamIsResourceReference(paramType string, value string) bool {
	if !strings.Contains(value, "/data_service/") {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(paramType)) {
	case "image", "file", "table", "dataset", "resource", "mex":
		return true
	default:
		// Some inputs (e.g. resource_url) are typed by the referenced resource
		// kind; trust the data_service URI shape when the value clearly is one.
		return true
	}
}

func isBisqueWrapperResource(parsed bisqueXMLResource) bool {
	if !strings.EqualFold(parsed.XMLName.Local, "resource") ||
		strings.TrimSpace(parsed.ResourceUniq) != "" {
		return false
	}
	if strings.EqualFold(strings.TrimSpace(parsed.Type), "uploaded") &&
		strings.TrimSpace(parsed.URI) == "" {
		return true
	}
	// A bare <resource> envelope with no uniq/type/name is the data_service
	// list wrapper, whether or not it carries children. The previous guard
	// required len(Children) > 0, so an EMPTY result body (`<resource uri=…/>`,
	// zero children) fell through and the wrapper itself was counted as one
	// resource — making every zero-result search report count=1 (and emit a
	// phantom empty resource). Dropping the children requirement makes an empty
	// search correctly report 0 while still skipping a populated wrapper (whose
	// real children are collected by the recursion).
	return strings.TrimSpace(parsed.Type) == "" &&
		strings.TrimSpace(parsed.Name) == ""
}

func isBisqueResourceElement(name string) bool {
	switch strings.ToLower(name) {
	case "image", "dataset", "resource", "file", "mex", "table", "gobject":
		return true
	default:
		return false
	}
}

// isBisqueFailure reports whether an error is about BisQue itself, and not only about the resource that it was asked
// for. BisQue refuses a resource with 4xx, but with 408 and 429 it was only too slow or too busy.
func isBisqueFailure(err error) bool {
	var upstream bisqueUpstreamError
	if errors.As(err, &upstream) {
		return upstream.statusCode < 400 || upstream.statusCode >= 500 ||
			upstream.statusCode == http.StatusRequestTimeout || upstream.statusCode == http.StatusTooManyRequests
	}
	return errors.As(err, new(*bisqueNoAnswer))
}
