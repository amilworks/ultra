package tiff

import (
	"errors"
	"slices"
)

// maxPages is far more than anybody looks through.
const maxPages = 1 << 20

// firstBlockBytes is how much of a strip or tile is looked at to learn whether anybody can read it. In
// a progressive JPEG that only shows behind the first of several scans.
const firstBlockBytes = 64 << 10

// page is what is needed to read the samples of a page. The tables stay in the file, because
// there can be a hundred thousand pages.
type page struct {
	directory int64 // its place in the file, which serves as its name
	layout    *layout
	offsets   entry // where the strips or tiles are
	lengths   entry // how many bytes they have
	extra     entry // the colours of a palette, or the tables that all JPEG blocks share
	children  entry // the directories of the same plane at coarser resolutions

	isReduced   bool // it is a coarser resolution of another page
	isSeparate  bool // it says that it is a page of its own
	isDescribed bool // there is a text about it
}

// pages follows the chain of pages from the first one on.
func (parser *parser) pages(at int64) ([]page, error) {
	var pages []page
	together := int64(0)
	// If the chain runs in a circle it comes back to the anchor, which moves on whenever the
	// number of pages has doubled, and so gets into the circle.
	anchor, moves := int64(0), 1
	for at != 0 {
		if at == anchor {
			return nil, damaged("its pages run in a circle")
		}
		if len(pages) == moves {
			anchor, moves = at, 2*moves
		}
		if len(pages) == maxPages {
			return nil, unsupported("more than a million pages")
		}
		page, directory, err := parser.page(at)
		if err != nil {
			return nil, err
		}
		if len(pages) == 0 && page.layout.isMask {
			parser.file.hasNoMasks = true
			plain := *page.layout
			plain.isMask = false
			clear(parser.layouts) // No page is of the kind with the mark.
			page.layout = parser.shared(plain)
		}
		// This keeps a small file from having the same bytes read a million times.
		if together += directory.bytes; together > parser.file.size {
			return nil, damaged("its pages overlap")
		}
		if len(parser.layouts) > maxPictures {
			return nil, unsupported("more than 10000 kinds of pages")
		}
		if err := parser.checkFirst(&page); err != nil {
			return nil, err
		}
		if len(pages) == cap(pages) {
			// Doubling copies the pages less often than append does.
			pages = slices.Grow(pages, len(pages)+1)
		}
		pages = append(pages, page)
		at = directory.next
	}
	return pages, nil
}

// checkFirst looks into the first strip or tile of a page, if it is the first of its kind. Which kind of
// LZW or JPEG it is only stands there. If nobody can read it, that is known before anything is shown,
// and not part by part afterwards.
func (parser *parser) checkFirst(page *page) error {
	layout := page.layout
	if parser.file.isOnlyDescribed || layout.isChecked || layout.trouble.kind != nil ||
		layout.compression != lzwCompressed && layout.compression != jpegCompressed {
		return nil
	}
	layout.isChecked = true
	reader := reader{parser: parser}
	blocks, err := reader.list(samplesOf{page: page}, 0, 1)
	if errors.Is(err, ErrDamaged) || err == nil && blocks[0].at == 0 {
		return nil // The others may be all right.
	} else if err != nil {
		return err
	}
	tables, err := reader.extra(page)
	if err != nil && !errors.Is(err, ErrDamaged) {
		return err
	}
	packed, err := parser.bytes(blocks[0].at, min(blocks[0].length, firstBlockBytes))
	if err != nil {
		return err
	}
	if layout.compression == lzwCompressed {
		if isOlderLZW(packed) {
			layout.trouble = trouble{ErrUnsupported, "LZW in the way of before 1992"}
		}
	} else if _, _, _, err := layout.openJPEG(packed, tables); errors.Is(err, ErrUnsupported) {
		layout.trouble = trouble{ErrUnsupported, "kind of JPEG"}
	}
	return nil
}

func (parser *parser) page(at int64) (page, directory, error) {
	directory, err := parser.directory(at)
	if err != nil {
		return page{}, directory, err
	}
	layout, err := parser.layout(directory)
	if err != nil {
		return page{}, directory, err
	}
	tags := tagReader{parser: parser, directory: directory}
	kind, olderKind := tags.number(tagSubfileType, 0), tags.number(tagOldSubfileType, 0)
	_, hasNumber := directory.find(tagPageNumber)
	page := page{
		directory:  at,
		layout:     parser.shared(layout),
		isReduced:  kind&1 != 0 || olderKind == 2,
		isSeparate: kind&2 != 0 || olderKind == 3 || hasNumber,
	}
	page.offsets, page.lengths = tags.blocks()
	_, page.isDescribed = directory.find(tagDescription)
	page.children, _ = directory.find(tagChildren)
	page.extra, _ = directory.find(tagJPEGTables)
	if layout.photometric == palette {
		page.extra, _ = directory.find(tagColorMap)
	}
	return page, directory, tags.err
}

// child reads one of the coarser resolutions of a page.
func (parser *parser) child(parent *page, index int64) (page, error) {
	places, err := parser.numbers(parent.children, index, 1)
	if err != nil {
		return page{}, err
	}
	child, _, err := parser.page(places[0])
	if photometric := parent.layout.photometric; err == nil && photometric < rgb {
		// Where a page gives its numbers, its levels do too.
		child.layout = parser.shared(child.layout.withoutPalette(photometric))
	}
	return child, err
}

// tagReader reads the numbers of a directory. After an error it reads no more.
type tagReader struct {
	parser    *parser
	directory directory
	err       error
}

// number returns the first value of a tag, or another one if the page does not have the tag.
func (tags *tagReader) number(tag uint16, otherwise int64) int64 {
	entry, ok := tags.directory.find(tag)
	if !ok || tags.err != nil {
		return otherwise
	}
	number, err := tags.parser.number(entry)
	tags.err = err
	return number
}

// fraction returns the value of a tag that is a fraction, or 0 if the page does not have one.
func (tags *tagReader) fraction(tag uint16) float64 {
	entry, ok := tags.directory.find(tag)
	if !ok || entry.kind != kindFraction || tags.err != nil {
		return 0
	}
	fraction, err := tags.parser.fraction(entry, 0)
	tags.err = err
	return fraction
}

// same returns the value of a tag that has one for every sample of a pixel. Some programs write
// it once for all of them. It returns false if the values differ.
func (tags *tagReader) same(tag uint16, otherwise, perPixel int64) (int64, bool) {
	entry, ok := tags.directory.find(tag)
	if !ok || tags.err != nil {
		return otherwise, true
	}
	numbers, err := tags.parser.numbers(entry, 0, max(min(entry.count, perPixel), 1))
	if err != nil {
		tags.err = err
		return otherwise, true
	}
	for _, number := range numbers {
		if number != numbers[0] {
			return otherwise, false
		}
	}
	return numbers[0], true
}

// blocks returns the tables that say where the strips or tiles are, and how long. Some programs
// use the tags of strips for tiles.
func (tags *tagReader) blocks() (offsets, lengths entry) {
	for _, pair := range [][2]uint16{{tagTileOffsets, tagTileBytes}, {tagStripOffsets, tagStripBytes}} {
		if offsets, ok := tags.directory.find(pair[0]); ok {
			lengths, _ := tags.directory.find(pair[1])
			return offsets, lengths
		}
	}
	return entry{}, entry{}
}
