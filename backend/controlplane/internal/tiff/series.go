package tiff

// series makes a stack of pages that hold its planes in order. If there is only one page, the
// other planes have to follow the first one in the file without pages of their own. That is how
// ImageJ gets around the limit of 4 GiB.
func (parser *parser) series(pages []page, count int64, size, stride [3]int64) (*stack, error) {
	made := &stack{size: size, planes: planes{stride: stride}, pages: make([]int, len(pages))}
	if len(pages) == 1 && count > 1 {
		var err error
		if made.behind, err = parser.distance(&pages[0], count); err != nil {
			return nil, err
		}
	} else if int64(len(pages)) != count {
		return nil, errMetadata
	}
	for i := range pages {
		if pages[i].layout.numbers() != pages[0].layout.numbers() {
			return nil, errMetadata
		}
		made.pages[i] = i
	}
	return made, nil
}

// distance returns how many bytes the planes are apart that follow a page. They can only do
// that if they are not packed, and if the strips of the page lie side by side.
func (parser *parser) distance(page *page, count int64) (int64, error) {
	layout := page.layout
	if layout.trouble.kind != nil || layout.isPacked() || layout.isTiled {
		return 0, errMetadata
	}
	if page.lengths.count > 0 {
		length, err := parser.number(page.lengths)
		if err != nil {
			return 0, err
		}
		// If the first strip has another length than its rows, the size of the page is wrong.
		if length != layout.storedRow()*layout.blockHeight {
			return 0, errMetadata
		}
	}
	strips := ceil(layout.height, layout.blockHeight) * layout.perPixel / layout.storedTogether()
	reader := reader{parser: parser}
	var start, end int64
	for first := int64(0); first < strips; first += maxRun {
		blocks, err := reader.list(samplesOf{page: page}, first, min(maxRun, strips-first))
		if err != nil {
			return 0, err
		}
		if first == 0 {
			start, end = blocks[0].at, blocks[0].at
		}
		for _, block := range blocks {
			if block.at == 0 || block.at != end {
				return 0, errMetadata
			}
			end += block.length
		}
	}
	together, fits := product(count, end-start)
	if !fits || together > parser.file.size-start {
		return 0, errMetadata
	}
	// If something else lies where the planes should be, there are fewer.
	directory, err := parser.directory(page.directory)
	if err != nil {
		return 0, err
	}
	isBeside := func(at, bytes int64) bool { return at+bytes <= start || at >= start+together }
	areThere := isBeside(page.directory, directory.bytes) && isBeside(directory.next, 1)
	for _, entry := range directory.entries {
		areThere = areThere && isBeside(entry.at, entry.count*kindBytes[entry.kind])
	}
	if !areThere {
		return 0, errMetadata
	}
	return end - start, nil
}
