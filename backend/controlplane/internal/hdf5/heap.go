package hdf5

// inHeap calls visit for each message that a group or an object keeps in a heap of its own, because
// there are many. The tree lists them in the order of a checksum of their names. visit gets an error for one
// that cannot be read, such as an attribute of more than 64 KiB, which is not in the heap itself.
func (file *File) inHeap(heapAt, treeAt int64, kind uint64, most int64, visit func(*cursor, error) error) error {
	if treeAt == nowhere {
		return damaged("a list is missing")
	}
	heap, err := file.heap(heapAt)
	if err != nil {
		return err
	}
	return file.newTree(treeAt, kind, most, func(record *cursor) error {
		isShared := false
		if kind == recordLinkName {
			record.take(4) // the checksum
		}
		id := record.take(heap.idBytes)
		if kind == recordAttributeName {
			isShared = record.number(1)&2 != 0
		}
		if record.err != nil {
			return record.err
		}
		if isShared {
			return nil // It is in a heap for all objects.
		}
		return visit(heap.object(id))
	})
}

// heap is a fractal heap. Its objects lie in blocks, whose sizes double from row to row.
type heap struct {
	file *File
	// idBytes is how long the names of the objects are, of which offsetBytes say where one is.
	idBytes, offsetBytes, sizeBytes int64
	columns, first, largest         int64 // blocks in a row, bytes of the first and of the largest block
	root                            int64
	rows                            int64 // of blocks below the root, or 0 if it is a block itself
	isChecked                       bool  // Each block has a checksum.
	// blocks are those that were read, by their places.
	blocks map[int64][]byte
}

func (file *File) heap(at int64) (*heap, error) {
	placeBytes, lengthBytes := file.placeBytes, file.lengthBytes
	header, err := file.bytes(at, 22+12*lengthBytes+3*placeBytes+checksumBytes)
	if err != nil {
		return nil, err
	}
	cursor := &cursor{file: file, data: header}
	if string(cursor.take(4)) != "FRHP" {
		return nil, damaged("a heap is not where it should be")
	}
	cursor.expect(0)
	heap := &heap{file: file, blocks: map[int64][]byte{}}
	heap.idBytes = cursor.size(2)
	if cursor.number(2) != 0 {
		return nil, unsupported("a packed heap")
	}
	if err := file.verify(header); err != nil {
		return nil, err
	}
	heap.isChecked = cursor.number(1)&2 != 0
	mostBytes := cursor.size(4)
	// Then come objects that are too large for blocks, the room in the blocks, and what is in use.
	cursor.take(2*(lengthBytes+placeBytes) + 8*lengthBytes)
	heap.columns, heap.first, heap.largest = cursor.size(2), cursor.length(), cursor.length()
	mostBits := cursor.size(2)
	cursor.take(2)
	heap.root, heap.rows = cursor.place(), cursor.size(2)
	if cursor.err != nil {
		return nil, cursor.err
	}
	if heap.columns < 1 || heap.first < 1 || heap.largest < heap.first || heap.largest > maxStructure ||
		mostBytes < 1 || mostBits > 60 || log2(heap.first*heap.columns)+heap.rows-1 > mostBits {
		return nil, damaged("a heap is wrong")
	}
	heap.offsetBytes = parts(mostBits, 8)
	heap.sizeBytes = min(parts(log2(heap.largest), 8), bytesFor(mostBytes))
	return heap, nil
}

// object returns what lies in a heap under a name, which says where it is.
func (heap *heap) object(id []byte) (*cursor, error) {
	name := &cursor{file: heap.file, data: id}
	switch flags := name.number(1); flags >> 4 {
	case 0:
	case 2: // It is so short that it is in the name itself.
		content := name.take(int64(flags&15) + 1)
		return &cursor{file: heap.file, data: content}, name.err
	default:
		return nil, unsupported("a heap with large objects")
	}
	offset, size := name.size(heap.offsetBytes), name.size(heap.sizeBytes)
	if name.err != nil {
		return nil, name.err
	}
	if err := heap.file.spend(size); err != nil {
		return nil, err // Many names may stand for the same object.
	}
	block, start, err := heap.blockWith(offset)
	if err != nil {
		return nil, err
	}
	if inBlock := offset - start; inBlock+size <= int64(len(block)) {
		return &cursor{file: heap.file, data: block[inBlock:][:size]}, nil
	}
	return nil, damaged("an object does not fit into its heap")
}

// blockWith returns the block with a place in the heap, and where in the heap it begins.
func (heap *heap) blockWith(offset int64) (block []byte, start int64, err error) {
	at, bytes, rows := heap.root, heap.first, heap.rows
	if rows == 0 {
		block, err = heap.block(at, heap.first)
		return block, 0, err
	}
	for {
		// In the first two rows the blocks are as large as the first one, and then twice as large in
		// each row. Rows with blocks that would be too large consist of blocks with rows of their own.
		row, inRows := int64(0), start
		for bytes = heap.first; row < rows && offset >= inRows+heap.columns*bytes; row++ {
			inRows += heap.columns * bytes
			if row > 0 {
				bytes *= 2
			}
		}
		if row == rows {
			return nil, 0, damaged("a name in a heap is wrong")
		}
		column := (offset - inRows) / bytes
		start = inRows + column*bytes
		number := row*heap.columns + column
		if at, err = heap.child(at, rows, number); err != nil {
			return nil, 0, err
		}
		if bytes <= heap.largest {
			block, err = heap.block(at, bytes)
			return block, start, err
		}
		// The rows of a block that has as many bytes as a block of this row.
		rows = log2(bytes/(heap.first*heap.columns)) + 1
	}
}

// child returns the place of a block that is listed in another one.
func (heap *heap) child(at, rows, number int64) (int64, error) {
	block, err := heap.list(at, rows)
	if err != nil {
		return 0, err
	}
	cursor := &cursor{file: heap.file, data: block}
	cursor.take(number * heap.file.placeBytes)
	child := cursor.place()
	return child, cursor.err
}

// list returns the places in a block that lists others.
func (heap *heap) list(at, rows int64) ([]byte, error) {
	if block, ok := heap.blocks[at]; ok {
		return block, nil
	}
	before := 1 + heap.file.placeBytes + heap.offsetBytes
	places := rows * heap.columns * heap.file.placeBytes
	content, err := heap.file.block(at, 4+before+places+checksumBytes, "FHIB")
	if err != nil {
		return nil, err
	}
	content.expect(0)
	content.take(before - 1)
	if content.err != nil {
		return nil, content.err
	}
	heap.blocks[at] = content.data
	return content.data, nil
}

// block returns a block with objects. Their places count from its beginning.
func (heap *heap) block(at, bytes int64) ([]byte, error) {
	if block, ok := heap.blocks[at]; ok {
		return block, nil
	}
	block, err := heap.file.bytes(at, bytes)
	if err != nil {
		return nil, err
	}
	before := 4 + 1 + heap.file.placeBytes + heap.offsetBytes
	if bytes < before+checksumBytes || string(block[:4]) != "FHDB" {
		return nil, damaged("a part of a heap is not where it should be")
	}
	if heap.isChecked && !heap.file.ignoresChecksums {
		// It was worked out before it was written into its place, which was 0 then.
		found := little.Uint32(block[before:])
		clear(block[before:][:checksumBytes])
		if found != checksum(block) {
			return nil, damaged("a checksum is wrong")
		}
	}
	heap.blocks[at] = block
	return block, nil
}
