package coarse

// rows are all rows of level 0 that a row of blocks covers. A picture that is narrow and long can
// have as many of them as samples. So this says where they are and does not list them.
type rows struct {
	// base begins with the first row.
	base []byte
	// length is that of a row. The other two are the distances from one row to the next and from
	// one plane to the next. All are in bytes.
	length, line, plane int
	// lines is the number of rows in each plane.
	lines, planes int
}

func (rows rows) count() int { return rows.lines * rows.planes }

// all yields the rows in the order in which they lie in memory.
func (rows rows) all(yield func([]byte) bool) {
	for plane := range rows.planes {
		for line := range rows.lines {
			if !yield(rows.base[plane*rows.plane+line*rows.line:][:rows.length]) {
				return
			}
		}
	}
}

// part is the same part of every row, from one byte to another.
func (rows rows) part(from, to int) rows {
	rows.base, rows.length = rows.base[from:], to-from
	return rows
}
