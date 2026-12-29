package hdf5

import (
	"fmt"
	"math/bits"
	"slices"
)

// Kinds of the index that says where the pieces of a data set are. The oldest one is a tree of version 1.
const (
	indexOldTree    = 0
	indexSingle     = 1 // There is only one piece.
	indexImplicit   = 2 // The pieces lie behind each other.
	indexFixed      = 3 // a list
	indexExtensible = 4 // a list that can grow along one axis
	indexNewTree    = 5
)

type index struct {
	kind uint64
	// single is the only piece, if it is packed.
	single place
	// keepsEdges means that the pieces at the end of an axis are not packed.
	keepsEdges bool
}

// place is where a piece is in the file.
type place struct {
	at    int64 // or nowhere
	bytes uint32
	// skipped has a bit for each filter that was not applied to this piece.
	skipped uint32
}

// index reads the part of the layout that says what kind of an index there is.
func (cursor *cursor) index(flags uint64) index {
	found := index{kind: cursor.number(1), keepsEdges: flags&1 != 0}
	switch found.kind {
	case indexSingle:
		if flags&2 != 0 {
			found.single = place{bytes: cursor.packedSize(cursor.file.lengthBytes), skipped: uint32(cursor.number(4))}
		}
	case indexImplicit:
	case indexFixed:
		cursor.take(1)
	case indexExtensible:
		cursor.take(5)
	case indexNewTree:
		cursor.take(6)
	default:
		cursor.err = unsupported("an index of a later version")
	}
	return found
}

// packedSize takes the size of a packed piece. One of 4 GiB or more has no place in memory.
func (cursor *cursor) packedSize(bytes int64) uint32 {
	size := cursor.size(bytes)
	if size > 1<<32-1 {
		cursor.err = unsupported("a piece of 4 GiB or more")
		return 0
	}
	return uint32(size)
}

// CanRead returns an error if the numbers of a data set are elsewhere, packed in a way that is not known, or
// cut into too many pieces. The header tells that, so nothing is read from the file.
func (dataset *Dataset) CanRead() error {
	if dataset.layout.kind == elsewhere {
		return unsupported("the numbers are in other data sets or files")
	}
	for _, filter := range dataset.filters {
		if !filter.IsKnown() {
			return unsupported(fmt.Sprintf("filter %d", filter.ID))
		}
	}
	if count, ok := product(dataset.counts()...); !ok || count > maxChunks {
		return errPieces
	}
	return nil
}

var errPieces = unsupported("more than 1048576 pieces")

// counts are how many pieces there are along each axis, or nil if the numbers are not cut into pieces.
func (dataset *Dataset) counts() []int64 {
	if dataset.layout.kind != chunked {
		return nil
	}
	counts := make([]int64, len(dataset.Shape))
	for axis, length := range dataset.Shape {
		counts[axis] = parts(length, dataset.layout.chunk[axis])
	}
	return counts
}

// Find reads where the pieces of a data set are.
func (dataset *Dataset) Find(file *File) error {
	if err := dataset.CanRead(); err != nil {
		return err
	}
	layout := &dataset.layout
	if layout.kind != chunked {
		return nil
	}
	counts := dataset.counts()
	count, _ := product(counts...)
	if count > maxChunks-file.chunks {
		return errPieces
	}
	file.chunks += count
	layout.places = make([]place, count)
	for i := range layout.places {
		layout.places[i].at = nowhere
	}
	if layout.at == nowhere || count == 0 {
		return nil
	}
	found := &finder{file: file, dataset: dataset, counts: counts}
	return found.find()
}

// finder reads the index of a data set.
type finder struct {
	file    *File
	dataset *Dataset
	// counts are how many pieces there are along each axis.
	counts []int64
}

// put keeps the place of a piece. A data set may have become smaller, so there can be some outside.
func (finder *finder) put(position []int64, place place) error {
	number := int64(0)
	for axis, index := range position {
		if index >= finder.counts[axis] {
			return nil
		}
		number = number*finder.counts[axis] + index
	}
	finder.dataset.layout.places[number] = place
	return nil
}

// whole is how many bytes a piece has that is not packed.
func (finder *finder) whole() (uint32, error) {
	bytes, _ := product(append(slices.Clone(finder.dataset.layout.chunk), finder.dataset.elements.bytes)...)
	if bytes > 1<<32-1 {
		return 0, unsupported("a piece of 4 GiB or more")
	}
	return uint32(bytes), nil
}

func (finder *finder) find() error {
	layout := &finder.dataset.layout
	bytes, err := finder.whole()
	if err != nil {
		return err
	}
	isPacked := len(finder.dataset.filters) > 0
	switch layout.index.kind {
	case indexOldTree:
		return finder.inOldTree()
	case indexNewTree:
		return finder.inNewTree(isPacked, bytes)
	case indexSingle:
		single := layout.index.single
		if single.at = layout.at; !isPacked || single.bytes == 0 {
			single.bytes = bytes
		}
		return finder.put(make([]int64, len(finder.counts)), single)
	case indexImplicit:
		numbers := finder.numbering(0)
		for number := range int64(len(layout.places)) {
			// The list has a place for each piece that there can ever be.
			position := make([]int64, len(finder.counts))
			for axis, rest := len(position)-1, number; axis >= 0; axis-- {
				position[axis], rest = rest%finder.counts[axis], rest/finder.counts[axis]
			}
			if err := finder.put(position, place{at: layout.at + numbers.of(position)*int64(bytes), bytes: bytes}); err != nil {
				return err
			}
		}
		return nil
	case indexFixed:
		return finder.inFixed(bytes)
	default:
		return finder.inExtensible(bytes)
	}
}

func (finder *finder) inOldTree() error {
	rank := int64(len(finder.counts))
	position := make([]int64, rank)
	return finder.file.oldTree(finder.dataset.layout.at, treeChunks, 8+8*(rank+1), func(key *cursor, at int64) (bool, error) {
		place := place{at: at, bytes: uint32(key.number(4)), skipped: uint32(key.number(4))}
		for axis, length := range finder.dataset.layout.chunk {
			first := key.size(8)
			if first%length != 0 {
				return false, damaged("a piece is not where it should be")
			}
			position[axis] = first / length
		}
		return true, finder.put(position, place)
	})
}

func (finder *finder) inNewTree(isPacked bool, bytes uint32) error {
	kind := uint64(recordChunk)
	if isPacked {
		kind = recordPackedChunk
	}
	position := make([]int64, len(finder.counts))
	return finder.file.newTree(finder.dataset.layout.at, kind, maxChunks, func(record *cursor) error {
		// How many bytes the size of a piece has is written down nowhere. It is what is left.
		more := int64(len(record.data)) - finder.file.placeBytes - 8*int64(len(position))
		place := record.chunk(more, bytes)
		for axis := range position {
			position[axis] = record.size(8)
		}
		if record.err != nil {
			return record.err
		}
		return finder.put(position, place)
	})
}

// chunk takes the place of a piece. Behind it, more bytes stand for its size and its filters, or none if
// it is not packed.
func (cursor *cursor) chunk(more int64, whole uint32) place {
	place := place{at: cursor.place(), bytes: whole}
	if more > 0 {
		place.bytes = cursor.packedSize(more - 4)
		place.skipped = uint32(cursor.number(4))
	}
	return place
}

// numbering gives each piece the number that it has in a list. The list may have room for pieces that
// are not there yet.
type numbering struct {
	axes  []int   // from the one that changes last
	steps []int64 // by axis
}

// numbering makes one in which the axis that can grow changes last.
func (finder *finder) numbering(growing int) numbering {
	rank := len(finder.counts)
	numbers := numbering{axes: []int{growing}, steps: make([]int64, rank)}
	for axis := range rank {
		if axis != growing {
			numbers.axes = append(numbers.axes, axis)
		}
	}
	step := int64(1)
	for _, axis := range slices.Backward(numbers.axes) {
		numbers.steps[axis] = step
		limit := finder.dataset.limits[axis]
		if limit < 0 {
			limit = finder.dataset.Shape[axis]
		}
		if next, ok := product(step, parts(limit, finder.dataset.layout.chunk[axis])); ok {
			step = next
		}
	}
	return numbers
}

func (numbers *numbering) of(position []int64) (number int64) {
	for axis, index := range position {
		number += index * numbers.steps[axis]
	}
	return number
}

// position is the piece with a number.
func (numbers *numbering) position(number int64) []int64 {
	position := make([]int64, len(numbers.steps))
	for _, axis := range numbers.axes {
		if step := numbers.steps[axis]; step > 0 {
			position[axis], number = number/step, number%step
		}
	}
	return position
}

// inFixed reads a list of pieces that cannot grow.
func (finder *finder) inFixed(whole uint32) error {
	file := finder.file
	header, err := file.block(finder.dataset.layout.at, 4+4+file.lengthBytes+file.placeBytes+checksumBytes, "FAHD")
	if err != nil {
		return err
	}
	header.expect(0)
	header.take(1)
	list := &list{finder: finder, whole: whole, numbers: finder.numbering(0)}
	list.element = header.size(1)
	pageBits := header.size(1)
	count, at := header.length(), header.place()
	if header.err != nil {
		return header.err
	}
	if count < 0 || pageBits > 32 {
		return damaged("a list is wrong")
	}
	if at == nowhere {
		return nil
	}
	return list.read(at, "FADB", 0, 0, count, 1<<pageBits)
}

// list is where the elements of a list of pieces go.
type list struct {
	finder  *finder
	whole   uint32
	element int64 // bytes of one
	numbers numbering
	// left is how many elements there may still be.
	left int64
}

// read reads a block of a list. If it has more elements than fit on a page, they are on pages, each of
// which has a checksum of its own. between is how many bytes stand before them.
func (list *list) read(at int64, name string, between, first, count, page int64) error {
	file := list.finder.file
	bytes, ok := product(count, list.element)
	if !ok || count > 1<<32 {
		return damaged("a list is too long")
	}
	before := 4 + 1 + 1 + file.placeBytes + between
	if count <= page {
		content, err := file.block(at, before+bytes+checksumBytes, name)
		if err != nil {
			return err
		}
		content.expect(0)
		content.take(before - 5)
		return list.put(content, first, count)
	}
	pages := parts(count, page)
	if name == "FADB" { // It says which pages have been written.
		before += parts(pages, 8)
	}
	content, err := file.block(at, before+checksumBytes, name)
	if err != nil {
		return err
	}
	content.expect(0)
	content.take(1 + file.placeBytes)
	return list.pages(at+before+checksumBytes, content.data, 0, first, count, page)
}

// pages reads the elements that are on pages. Those of which written has no bit have never been used.
// The bits of these pages begin at firstBit.
func (list *list) pages(at int64, written []byte, firstBit, first, count, page int64) error {
	file := list.finder.file
	for number := int64(0); number*page < count; number++ {
		here := min(page, count-number*page)
		if bit := firstBit + number; bit/8 < int64(len(written)) && written[bit/8]>>(7-bit%8)&1 != 0 {
			data, err := file.bytes(at, here*list.element+checksumBytes)
			if err != nil {
				return err
			}
			if err := file.verify(data); err != nil {
				return err
			}
			if err := list.put(&cursor{file: file, data: data}, first+number*page, here); err != nil {
				return err
			}
		}
		at += page*list.element + checksumBytes
	}
	return nil
}

// put takes elements of a list, of which the first has a number.
func (list *list) put(content *cursor, first, count int64) error {
	for number := first; number < first+count; number++ {
		place := content.chunk(list.element-content.file.placeBytes, list.whole)
		if content.err != nil {
			return content.err
		}
		if place.at == nowhere {
			continue
		}
		if err := list.finder.put(list.numbers.position(number), place); err != nil {
			return err
		}
	}
	return nil
}

// inExtensible reads a list of pieces that can grow. Its first elements are in a block of their own,
// which then lists blocks with elements, and after these blocks that list others.
func (finder *finder) inExtensible(whole uint32) error {
	file := finder.file
	header, err := file.block(finder.dataset.layout.at, 4+8+6*file.lengthBytes+file.placeBytes+checksumBytes, "EAHD")
	if err != nil {
		return err
	}
	growing := max(slices.Index(finder.dataset.limits, -1), 0)
	list := &list{finder: finder, whole: whole, numbers: finder.numbering(growing)}
	header.expect(0)
	header.take(1)
	list.element = header.size(1)
	mostBits, inIndex, smallest, fewest, pageBits := header.size(1), header.size(1), header.size(1), header.size(1), header.size(1)
	header.take(4 * file.lengthBytes)
	used := header.length()
	header.take(file.lengthBytes)
	at := header.place()
	if header.err != nil {
		return header.err
	}
	isPower := func(number int64) bool { return number > 0 && bits.OnesCount64(uint64(number)) == 1 }
	if mostBits > 60 || mostBits < log2(smallest) || pageBits > 32 || used < 0 || !isPower(smallest) || !isPower(fewest) {
		return damaged("a list is wrong")
	}
	if at == nowhere {
		return nil
	}
	grown := &grownList{list: list, page: 1 << pageBits, used: used, offsetBytes: parts(mostBits, 8), smallest: smallest}
	return grown.read(at, inIndex, 2*log2(fewest), 2*(fewest-1), 1+mostBits-log2(smallest))
}

type grownList struct {
	*list
	page, used, offsetBytes, smallest int64
}

// read reads the first block. inIndex elements are in it. Then come the places of direct blocks, which
// belong to the first groups, and then those of blocks that list the blocks of the other groups.
func (grown *grownList) read(at, inIndex, groupsInIndex, direct, groups int64) error {
	file := grown.finder.file
	count := inIndex*grown.element + (direct+groups-groupsInIndex)*file.placeBytes
	content, err := file.block(at, 4+2+file.placeBytes+count+checksumBytes, "EAIB")
	if err != nil {
		return err
	}
	content.expect(0)
	content.take(1 + file.placeBytes)
	if err := grown.put(content, 0, inIndex); err != nil {
		return err
	}
	first := inIndex
	for group := range groups {
		if first >= grown.used {
			break
		}
		// Each second group has twice as many blocks, and each other one blocks that are twice as large.
		blocks, inBlock := int64(1)<<(group/2), grown.smallest<<((group+1)/2)
		places := content
		var written []byte
		if group >= groupsInIndex {
			if places, written, err = grown.group(content.place(), blocks, inBlock); err != nil {
				return err
			}
			if places == nil {
				first += blocks * inBlock
				continue
			}
		}
		for block := range blocks {
			at := places.place()
			if places.err != nil {
				return places.err
			}
			if at != nowhere && first < grown.used {
				if inBlock <= grown.page {
					err = grown.list.read(at, "EADB", grown.offsetBytes, first, inBlock, grown.page)
				} else {
					before := 4 + 2 + file.placeBytes + grown.offsetBytes + checksumBytes
					err = grown.pages(at+before, written, block*parts(inBlock, grown.page), first, inBlock, grown.page)
				}
				if err != nil {
					return err
				}
			}
			first += inBlock
		}
	}
	return content.err
}

// group reads a block that lists others. written has a bit for each page in these, one after the other. It
// has more room than they need.
func (grown *grownList) group(at, blocks, inBlock int64) (places *cursor, written []byte, err error) {
	if at == nowhere {
		return nil, nil, nil
	}
	file := grown.finder.file
	bitmaps := int64(0)
	if inBlock > grown.page {
		bitmaps = blocks * parts(parts(inBlock, grown.page), 8)
	}
	content, err := file.block(at, 4+2+file.placeBytes+grown.offsetBytes+bitmaps+blocks*file.placeBytes+checksumBytes, "EASB")
	if err != nil {
		return nil, nil, err
	}
	content.expect(0)
	content.take(1 + file.placeBytes + grown.offsetBytes)
	written = content.take(bitmaps)
	return content, written, content.err
}
