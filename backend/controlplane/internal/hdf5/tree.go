package hdf5

import "math/bits"

// Kinds of trees of version 1.
const (
	treeGroup  = 0
	treeChunks = 1
)

// oldTree calls visit for each entry of a tree of version 1, in its order, until that has enough. key is
// what stands before the entry.
func (file *File) oldTree(
	at int64, kind uint64, keyBytes int64, visit func(key *cursor, at int64) (isMore bool, err error),
) error {
	_, err := file.oldNode(at, kind, keyBytes, -1, visit)
	return err
}

// oldNode does that for a node. Its level is the one that is given, except for the first node.
func (file *File) oldNode(
	at int64, kind uint64, keyBytes, level int64, visit func(key *cursor, at int64) (bool, error),
) (isMore bool, err error) {
	before := 8 + 2*file.placeBytes
	start, err := file.bytes(at, before)
	if err != nil {
		return false, err
	}
	cursor := &cursor{file: file, data: start}
	if string(cursor.take(4)) != "TREE" || cursor.number(1) != kind {
		return false, damaged("a tree is not where it should be")
	}
	found := int64(cursor.number(1))
	if level >= 0 && found != level {
		return false, damaged("a tree goes round in circles")
	}
	count := int64(cursor.number(2))
	if cursor.data, err = file.bytes(at+before, count*(keyBytes+file.placeBytes)); err != nil {
		return false, err
	}
	for range count {
		key := *cursor
		key.data = cursor.take(keyBytes)
		child := cursor.place()
		if found > 0 {
			isMore, err = file.oldNode(child, kind, keyBytes, found-1, visit)
		} else {
			isMore, err = visit(&key, child)
		}
		if err != nil || !isMore {
			return false, err
		}
	}
	return true, cursor.err
}

// Kinds of the records in trees of version 2.
const (
	recordLinkName      = 5
	recordAttributeName = 8
	recordChunk         = 10
	recordPackedChunk   = 11
)

// newTree is a tree of version 2. All nodes have records, not only the last ones.
type newTree struct {
	file                  *File
	kind                  uint64
	nodeBytes, recordSize int64
	visit                 func(record *cursor) error
	left                  int64 // how many records there may still be
	// levels says for each height above the last nodes how many bytes the number of all records below
	// takes. countBytes is how many the number of those in a node takes.
	levels     []int64
	countBytes int64
}

// newTree calls visit for each record of a tree of version 2, in its order. If there are more than most,
// the tree is not read.
func (file *File) newTree(at int64, kind uint64, most int64, visit func(record *cursor) error) error {
	header, err := file.block(at, 4+12+file.placeBytes+2+file.lengthBytes+checksumBytes, "BTHD")
	if err != nil {
		return err
	}
	header.expect(0)
	if header.number(1) != kind {
		return damaged("a tree is of another kind")
	}
	tree := &newTree{file: file, kind: kind, visit: visit}
	tree.nodeBytes, tree.recordSize = header.size(4), header.size(2)
	depth := header.size(2)
	header.take(2)
	root, count := header.place(), header.size(2)
	tree.left = header.length()
	switch {
	case header.err != nil:
		return header.err
	case tree.recordSize < 1 || tree.nodeBytes < 1 || depth > 32:
		return damaged("a tree is wrong")
	case tree.left > most:
		return unsupported("a tree with too many entries")
	case root == nowhere || count == 0:
		return nil
	}
	tree.measure(depth)
	return tree.node(root, count, depth)
}

// nodeAround is how many bytes of a node are no records.
const nodeAround = 4 + 1 + 1 + checksumBytes

// measure finds out how many bytes the numbers in the nodes have. It follows from the most records that
// fit into a node, and is written down nowhere.
func (tree *newTree) measure(depth int64) {
	most := max((tree.nodeBytes-nodeAround)/tree.recordSize, 1)
	below := most // records in a node and all nodes below it
	tree.countBytes = bytesFor(most)
	tree.levels = append(tree.levels, 0)
	for range depth {
		pointer := tree.file.placeBytes + tree.countBytes + tree.levels[len(tree.levels)-1]
		most = max((tree.nodeBytes-nodeAround-pointer)/(tree.recordSize+pointer), 1)
		if all, ok := product(most+1, below); ok {
			below = all + most
		}
		tree.levels = append(tree.levels, bytesFor(below))
	}
}

func (tree *newTree) node(at, count, height int64) error {
	name := "BTLF"
	if height > 0 {
		name = "BTIN"
	}
	if tree.left -= count; tree.left < 0 {
		return damaged("a tree has more entries than it says")
	}
	used := tree.used(count, height)
	if used > tree.nodeBytes {
		return damaged("a tree is wrong")
	}
	content, err := tree.file.block(at, used, name)
	if err != nil {
		return err
	}
	content.expect(0)
	if content.number(1) != tree.kind {
		return damaged("a tree is of another kind")
	}
	records := *content
	records.data = content.take(count * tree.recordSize)
	for i := range count + 1 {
		if height > 0 {
			child, inChild := content.place(), content.size(tree.countBytes)
			content.take(tree.levels[height-1])
			if content.err != nil {
				return content.err
			}
			if err := tree.node(child, inChild, height-1); err != nil {
				return err
			}
		}
		if i == count {
			break
		}
		record := records
		record.data = records.take(tree.recordSize)
		if err := tree.visit(&record); err != nil {
			return err
		}
	}
	return content.err
}

// used is how many bytes of a node have a meaning. Its checksum follows them at once.
func (tree *newTree) used(count, height int64) int64 {
	bytes := nodeAround + count*tree.recordSize
	if height > 0 {
		bytes += (count + 1) * (tree.file.placeBytes + tree.countBytes + tree.levels[height-1])
	}
	return bytes
}

// bytesFor is how many bytes the library uses for numbers up to this one.
func bytesFor(most int64) int64 { return log2(most)/8 + 1 }

// log2 rounds down.
func log2(number int64) int64 { return int64(bits.Len64(uint64(number))) - 1 }
