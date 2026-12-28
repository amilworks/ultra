package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// readJSONObject fills the structure that into points to from an object of a decoded JSON document. Every key that the
// structure names must be there with a value, unless its tag says omitempty, and the same holds for the structures
// inside it, but not for those in a list. It returns how many other keys the object has.
func readJSONObject(value, into any) (unknown int, err error) {
	object, ok := jsonObject(value)
	if !ok {
		return 0, errors.New("not an object")
	}
	unknown = len(object)
	plain := map[string]any{}
	structure := reflect.ValueOf(into).Elem()
	for _, field := range reflect.VisibleFields(structure.Type()) {
		if field.Anonymous {
			continue
		}
		key, option, _ := strings.Cut(field.Tag.Get("json"), ",")
		item, present := object[key]
		if present {
			unknown--
		} else if option == "omitempty" {
			continue
		}
		if holdsNull(item) {
			return 0, fmt.Errorf("%s is missing", key)
		}
		if field.Type.Kind() != reflect.Struct {
			plain[key] = item
			continue
		}
		others, err := readJSONObject(item, structure.FieldByIndex(field.Index).Addr().Interface())
		if err != nil {
			return 0, fmt.Errorf("%s: %w", key, err)
		}
		unknown += others
	}
	data, err := json.Marshal(plain)
	if err != nil {
		return 0, err
	}
	return unknown, json.Unmarshal(data, into)
}

// readExactJSONObject also refuses an object with other keys.
func readExactJSONObject(value, into any) bool {
	unknown, err := readJSONObject(value, into)
	return err == nil && unknown == 0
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
	err = json.Unmarshal(data, &object)
	return object, err
}

func jsonObject(value any) (map[string]any, bool) {
	switch object := value.(type) {
	case map[string]any:
		return object, true
	case domain.JSONMap:
		return map[string]any(object), true
	default:
		return nil, false
	}
}

// jsonInt coerces a decoded JSON number to an int. It rejects fractions,
// infinities, and values outside the platform int range.
func jsonInt(v any) (int, bool) {
	switch n := v.(type) {
	case float64:
		if math.IsNaN(n) || math.IsInf(n, 0) || math.Trunc(n) != n {
			return 0, false
		}
		intLimit := math.Ldexp(1, strconv.IntSize-1)
		if n < -intLimit || n >= intLimit {
			return 0, false
		}
		return int(n), true
	case int:
		return n, true
	case json.Number:
		parsed, err := strconv.ParseInt(string(n), 10, 64)
		if err != nil ||
			strconv.IntSize == 32 && (parsed > math.MaxInt32 || parsed < math.MinInt32) {
			return 0, false
		}
		return int(parsed), true
	}
	return 0, false
}
