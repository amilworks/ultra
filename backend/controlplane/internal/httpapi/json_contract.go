package httpapi

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// readJSONObject fills the structure that into points to from an object of a decoded JSON document. Every key that the
// structure names must be there with a value, unless its tag says omitempty. It returns how many other keys there are.
func readJSONObject(value, into any) (unknown int, ok bool) {
	object, ok := jsonObject(value)
	if !ok {
		return 0, false
	}
	named := map[string]any{}
	structure := reflect.TypeOf(into).Elem()
	for index := range structure.NumField() {
		key, option, _ := strings.Cut(structure.Field(index).Tag.Get("json"), ",")
		item, present := object[key]
		if present {
			named[key] = item
		}
		if holdsNull(item) && (present || option != "omitempty") {
			return 0, false
		}
	}
	data, err := json.Marshal(named)
	if err != nil || json.Unmarshal(data, into) != nil {
		return 0, false
	}
	return len(object) - len(named), true
}

// readExactJSONObject also refuses an object with other keys.
func readExactJSONObject(value, into any) bool {
	unknown, ok := readJSONObject(value, into)
	return ok && unknown == 0
}

// holdsNull finds what json.Unmarshal would quietly take for a zero.
func holdsNull(value any) bool {
	list, _ := value.([]any)
	return value == nil || slices.ContainsFunc(list, holdsNull)
}

// storedJSON is a structure in the form in which the stores keep metadata.
func storedJSON(value any) (domain.JSONMap, error) {
	data, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var object domain.JSONMap
	return object, json.Unmarshal(data, &object)
}
