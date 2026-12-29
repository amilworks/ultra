package httpapi

import (
	"cmp"
	"encoding/json"
	"errors"
	"io/fs"
	"regexp"
	"slices"
	"strings"
)

// A plate lists its wells, and each well its fields, which are the pictures. Only the well that is opened
// is read: a plate may have 1536 of them. `engine/docs/wire.md`, section 1

// lensMaxTriedWells is how many wells are looked at for one that can be opened. It ends sooner if they have
// more metadata than a document may hold.
const lensMaxTriedWells = 100

// lensPlateText is what OME-Zarr says about a plate. The indexes of a well are not read: its path names its
// row and its column, and before version 0.4 there is nothing else.
type lensPlateText struct {
	Name         lensWord          `json:"name"`
	Rows         []lensNamed       `json:"rows"`
	Columns      []lensNamed       `json:"columns"`
	Acquisitions []lensAcquisition `json:"acquisitions"`
	Wells        []struct {
		Path string `json:"path"`
	} `json:"wells"`
}

type lensNamed struct {
	Name lensWord `json:"name"`
}

// lensWellText is what a well says about its fields.
type lensWellText struct {
	Images []lensField `json:"images"`
}

// lensPlate is a plate in the document, with the fields of the well that is open.
type lensPlate struct {
	Name    lensWord `json:"name,omitempty"`
	Rows    []string `json:"rows"`
	Columns []string `json:"columns"`
	// Wells are the paths of those that hold a picture, row by row.
	Wells        []string          `json:"wells"`
	Acquisitions []lensAcquisition `json:"acquisitions,omitempty"`
	Fields       []lensField       `json:"fields"`
	// places say where the wells lie: their row and their column, counted from 0.
	places map[string][2]int
}

// lensAcquisition is one of the times that the plate was under the microscope.
type lensAcquisition struct {
	ID   lensWord `json:"id"`
	Name lensWord `json:"name,omitempty"`
}

type lensField struct {
	Path        string   `json:"path"`
	Acquisition lensWord `json:"acquisition,omitempty"`
}

// lensWord is a name or a number. Writers differ in which of the two they write.
type lensWord string

func (word *lensWord) UnmarshalJSON(text []byte) error {
	var name string
	var number json.Number
	if json.Unmarshal(text, &name) != nil && json.Unmarshal(text, &number) == nil {
		name = number.String()
	}
	*word = lensWord(strings.TrimSpace(name))
	return nil
}

// describePlate describes the field that is asked for, or the first one of a well. If nothing is asked for,
// it is a well in the middle of the plate: the edge is often empty, and the contrast of all wells begins
// with the one that is seen first.
func (zarr *lensZarrStore) describePlate(text *lensPlateText, image string) (lensDocument, error) {
	plate, err := zarr.plate(text)
	if err != nil {
		return lensDocument{}, err
	}
	if image != "" {
		row, rest, _ := strings.Cut(image, "/")
		column, _, _ := strings.Cut(rest, "/")
		return zarr.describeWell(plate, row+"/"+column, image)
	}
	var failure error
	for _, well := range plate.fromMiddle()[:min(len(plate.Wells), lensMaxTriedWells)] {
		if zarr.bytes >= lensDocumentBytes {
			break
		}
		document, err := zarr.describeWell(plate, well, "")
		var refusal lensRefusal
		switch {
		case err == nil:
			return document, nil
		case errors.Is(err, fs.ErrNotExist): // It has no field, which is no fault.
		case !errors.As(err, &refusal) && !errors.Is(err, errLensDamaged):
			return lensDocument{}, err // This says nothing about the well.
		case failure == nil:
			failure = err
		}
	}
	if failure == nil {
		failure = lensUnsupported(lensReasonFormat)
	}
	return lensDocument{}, failure
}

// describeWell describes a picture of a well: the field with this path or what lies inside of one, such as
// its labels, or else the first field.
func (zarr *lensZarrStore) describeWell(plate *lensPlate, path, image string) (lensDocument, error) {
	if !slices.Contains(plate.Wells, path) {
		return lensDocument{}, fs.ErrNotExist
	}
	well, err := zarr.group(path)
	if err != nil {
		return lensDocument{}, err
	}
	open := ""
	plate.Fields = nil
	for _, field := range well.ome.Well.Images {
		name, err := lensMetadataPath(strings.TrimSpace(field.Path))
		if err != nil || name == "" {
			continue
		}
		field.Path = lensJoin(path, name)
		// Some writers list fields that nobody has looked at.
		holds, err := zarr.bundle.wasUploaded(field.Path + "/")
		if err != nil {
			return lensDocument{}, err
		}
		if !holds {
			continue
		}
		plate.Fields = append(plate.Fields, field)
		if open == "" {
			open = field.Path
		}
		if strings.HasPrefix(image+"/", field.Path+"/") {
			open = image
		}
	}
	if open == "" {
		return lensDocument{}, fs.ErrNotExist
	}
	picture, err := zarr.group(open)
	if err != nil {
		return lensDocument{}, err
	}
	if len(picture.levels()) == 0 {
		return lensDocument{}, fs.ErrNotExist
	}
	document, err := zarr.describe(picture)
	if err == nil {
		document.Ultra.Plate = plate
		// Its wells are there to be compared, so a saved threshold holds for a channel in all fields and
		// names none of them.
		document.picture.isField = true
	}
	return document, err
}

// plate reads the list of the wells. Names of rows and columns that only the path of a well has are added.
func (zarr *lensZarrStore) plate(text *lensPlateText) (*lensPlate, error) {
	list, err := zarr.bundle.list()
	if err != nil {
		return nil, err
	}
	plate := &lensPlate{Name: text.Name, Acquisitions: text.Acquisitions}
	for _, row := range text.Rows {
		plate.Rows = append(plate.Rows, string(row.Name))
	}
	for _, column := range text.Columns {
		plate.Columns = append(plate.Columns, string(column.Name))
	}
	for _, well := range text.Wells {
		path, err := lensMetadataPath(strings.TrimSpace(well.Path))
		row, column, ok := strings.Cut(path, "/")
		if err != nil || !ok || strings.Contains(column, "/") {
			continue
		}
		plate.Rows, plate.Columns = append(plate.Rows, row), append(plate.Columns, column)
		plate.Wells = append(plate.Wells, path)
	}
	plate.Rows, plate.Columns = lensEdge(plate.Rows), lensEdge(plate.Columns)
	rows, columns := lensNumbered(plate.Rows), lensNumbered(plate.Columns)
	plate.places = make(map[string][2]int, len(plate.Wells))
	for _, well := range plate.Wells {
		row, column, _ := strings.Cut(well, "/")
		plate.places[well] = [2]int{rows[row], columns[column]}
	}
	slices.SortFunc(plate.Wells, func(a, b string) int {
		one, other := plate.places[a], plate.places[b]
		return slices.Compare(one[:], other[:])
	})
	// Some writers list wells that nobody has looked at. To see that takes longer the more files a well has,
	// so it is done once for each, however often it is listed.
	plate.Wells = slices.DeleteFunc(slices.Compact(plate.Wells), func(well string) bool {
		return !list.hasFolders(well)
	})
	return plate, nil
}

func lensNumbered(names []string) map[string]int {
	numbers := make(map[string]int, len(names))
	for number, name := range names {
		numbers[name] = number
	}
	return numbers
}

// fromMiddle are the wells from the middle of those that hold a picture outwards.
func (plate *lensPlate) fromMiddle() []string {
	rows, columns := 0, 0
	for _, well := range plate.Wells {
		rows, columns = rows+plate.places[well][0], columns+plate.places[well][1]
	}
	// The middle is a mean, so distances are counted in parts of a well.
	count := len(plate.Wells)
	distance := func(well string) int {
		down, right := count*plate.places[well][0]-rows, count*plate.places[well][1]-columns
		return down*down + right*right
	}
	wells := slices.Clone(plate.Wells)
	slices.SortStableFunc(wells, func(a, b string) int { return cmp.Compare(distance(a), distance(b)) })
	return wells
}

// lensPlainEdge are names that everybody puts in the same order: numbers, and A to Z and then AA.
var lensPlainEdge = regexp.MustCompile(`^(?:\d+|[A-Z]{1,2}|[a-z]{1,2})$`)

// lensEdge are the names at an edge of a plate, each once. Some writers list them in the order in which they
// have met them. Names that say nothing about their order keep that of the file.
func lensEdge(names []string) []string {
	seen := map[string]bool{"": true}
	var edge []string
	isPlain := true
	for _, name := range names {
		if !seen[name] {
			seen[name] = true
			edge = append(edge, name)
			isPlain = isPlain && lensPlainEdge.MatchString(name)
		}
	}
	if isPlain {
		slices.SortStableFunc(edge, func(a, b string) int {
			return cmp.Or(cmp.Compare(len(a), len(b)), cmp.Compare(a, b))
		})
	}
	return edge
}
