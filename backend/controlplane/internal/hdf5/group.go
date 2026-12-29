package hdf5

import (
	"bytes"
	"cmp"
	"slices"
	"strings"
)

const (
	// maxNodes, maxChildren and maxDepth are how much of a file is gone through: so many objects, of
	// each group so many, and so many groups inside each other. They are the limits of the older viewer,
	// see imaging/hdf5.py, so that both know the same objects.
	maxNodes    = 4000
	maxChildren = 512
	maxDepth    = 64
	// maxPath is the most bytes in the path of an object.
	maxPath = 4096
	// maxHops is how many links may lead to each other.
	maxHops = 16
	// maxLinks is the most links that are read of a group.
	maxLinks = 1 << 16
	// linkBytes is about what one takes in memory. Several groups can have the same list of links.
	linkBytes = 64
)

// link is an entry of a group.
type link struct {
	name string
	// at is where the header of the object is. If it is nowhere, path leads to it, or it is in another
	// file, and path is empty.
	at    int64
	path  string
	order uint64 // in which the links were made
}

// Node is an object with the name under which it was found.
type Node struct {
	*Object
	Name     string
	Path     string // with all names from the first group on, such as /entry/data
	Children []*Node
	// IsIncomplete means that something in this group is not among the children, because it cannot be read,
	// or there is more than anybody goes through.
	IsIncomplete bool
}

// Child returns the object with a name in a group, or nil.
func (node *Node) Child(name string) *Node {
	for _, child := range node.Children {
		if child.Name == name {
			return child
		}
	}
	return nil
}

// Tree goes through the groups. Every object is in it once, under the first name that leads to it. What
// cannot be read is left out, and its group is incomplete.
func (file *File) Tree() (*Node, error) {
	object, err := file.object(file.root)
	if err != nil {
		return nil, err
	}
	root := &Node{Object: object, Path: "/"}
	walk := walk{file: file, seen: map[int64]bool{file.root: true}}
	return root, walk.into(root, 1)
}

type walk struct {
	file *File
	seen map[int64]bool // the places of the headers
}

func (walk *walk) into(group *Node, depth int) error {
	links, err := walk.file.links(group.Object)
	if err != nil {
		group.IsIncomplete = true
		return skipped(err)
	}
	for i, entry := range links {
		if i == maxChildren || len(walk.seen) > maxNodes {
			group.IsIncomplete = true
			return nil
		}
		object, err := walk.file.follow(group.Object, entry, 0)
		if err != nil {
			if skipped(err) != nil {
				return err
			}
			group.IsIncomplete = true
			continue
		}
		if object == nil || walk.seen[object.at] {
			continue
		}
		path := strings.TrimSuffix(group.Path, "/") + "/" + entry.name
		if len(path) > maxPath {
			group.IsIncomplete = true
			continue
		}
		walk.seen[object.at] = true
		node := &Node{Object: object, Name: entry.name, Path: path}
		group.Children = append(group.Children, node)
		if !object.IsGroup() {
			continue
		}
		if depth == maxDepth {
			node.IsIncomplete = true
			continue
		}
		if err := walk.into(node, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// skipped returns nil for an error that is only about one object.
func skipped(err error) error {
	if isAbout(err) {
		return nil
	}
	return err
}

// Lookup returns the object at a path such as /entry/data, or nil if there is none in this file. Of the
// groups on the way only the names are read. So it is the way into a file whose structure is known, which
// can have more objects than Tree goes through.
func (file *File) Lookup(path string) (*Object, error) {
	return file.follow(nil, link{at: nowhere, path: "/" + path}, 0)
}

// Names returns the names in a group, in the order in which other programs list them.
func (object *Object) Names() ([]string, error) {
	links, err := object.file.links(object)
	names := make([]string, len(links))
	for i, link := range links {
		names[i] = link.name
	}
	return names, err
}

// follow returns the object that a link leads to, or nil if there is none in this file.
func (file *File) follow(group *Object, entry link, hops int) (*Object, error) {
	if entry.at != nowhere {
		return file.object(entry.at)
	}
	if entry.path == "" || hops == maxHops {
		return nil, nil
	}
	if err := file.spend(int64(len(entry.path))); err != nil {
		return nil, err
	}
	if strings.HasPrefix(entry.path, "/") {
		root, err := file.object(file.root)
		if err != nil {
			return nil, err
		}
		group = root
	}
	for name := range strings.SplitSeq(entry.path, "/") {
		if name == "" || name == "." {
			continue
		}
		links, err := file.links(group)
		if err != nil {
			return nil, err
		}
		// Long names may differ only at their ends. Eight bytes are compared as fast as one.
		if err := file.spend(int64(len(links)) * (1 + int64(len(name))/8)); err != nil {
			return nil, err
		}
		next := slices.IndexFunc(links, func(link link) bool { return link.name == name })
		if next < 0 {
			return nil, nil
		}
		if group, err = file.follow(group, links[next], hops+1); err != nil || group == nil {
			return nil, err
		}
	}
	return group, nil
}

// links returns the links in a group, in the order in which other programs list them: by their names, or
// as they were made if the file keeps that.
func (file *File) links(group *Object) ([]link, error) {
	if links, ok := file.groups[group.at]; ok {
		return links, nil
	}
	links, err := group.links()
	if err == nil {
		err = file.spend(linkBytes * int64(len(links)))
	}
	if err != nil {
		return nil, err
	}
	file.groups[group.at] = links
	return links, nil
}

func (object *Object) links() ([]link, error) {
	if table, err := object.find(messageTable); err != nil {
		return nil, err
	} else if table != nil {
		return object.file.table(table)
	}
	var links []link
	add := func(content *cursor, err error) error {
		if err != nil {
			return err
		}
		entry, err := content.link()
		links = append(links, entry)
		return err
	}
	for _, message := range object.messages {
		if message.kind != messageLink {
			continue
		}
		if err := add(object.open(message)); err != nil {
			return nil, err
		}
	}
	isOrdered := false
	if info, err := object.find(messageLinks); err != nil {
		return nil, err
	} else if info != nil {
		info.expect(0)
		flags := info.number(1)
		if isOrdered = flags&1 != 0; isOrdered {
			info.take(8)
		}
		heap, names := info.place(), info.place()
		if info.err != nil {
			return nil, info.err
		}
		if heap != nowhere {
			if err := object.file.inHeap(heap, names, recordLinkName, maxLinks, add); err != nil {
				return nil, err
			}
		}
	}
	slices.SortFunc(links, func(a, b link) int {
		if isOrdered {
			return cmp.Compare(a.order, b.order)
		}
		return cmp.Compare(a.name, b.name)
	})
	return links, nil
}

// link reads a link message.
func (cursor *cursor) link() (link, error) {
	entry := link{at: nowhere}
	cursor.expect(1)
	flags := cursor.number(1)
	kind := uint64(0)
	if flags&0x08 != 0 {
		kind = cursor.number(1)
	}
	if flags&0x04 != 0 {
		entry.order = cursor.number(8)
	}
	if flags&0x10 != 0 {
		cursor.take(1) // Names are ASCII or UTF-8, which has it in it.
	}
	entry.name = string(cursor.take(cursor.size(1 << (flags & 3))))
	switch kind {
	case 0:
		entry.at = cursor.place()
	case 1:
		entry.path = string(cursor.take(cursor.size(2)))
	}
	return entry, cursor.err
}

// table reads the links of a group in the old form: a tree of nodes with entries, whose names are in a
// heap.
func (file *File) table(message *cursor) ([]link, error) {
	tree, heap := message.place(), message.place()
	if message.err != nil {
		return nil, message.err
	}
	names, err := file.localHeap(heap)
	if err != nil {
		return nil, err
	}
	var links []link
	err = file.oldTree(tree, treeGroup, file.lengthBytes, func(_ *cursor, at int64) (bool, error) {
		entries, err := file.tableNode(at, names)
		links = append(links, entries...)
		return len(links) < maxLinks, err
	})
	return links, err
}

// localHeap returns the names in a group of the old form.
func (file *File) localHeap(at int64) ([]byte, error) {
	header, err := file.bytes(at, 8+2*file.lengthBytes+file.placeBytes)
	if err != nil {
		return nil, err
	}
	cursor := &cursor{file: file, data: header}
	if string(cursor.take(4)) != "HEAP" {
		return nil, damaged("the names of a group are missing")
	}
	cursor.take(4)
	size := cursor.length()
	cursor.length() // where there is room
	names := cursor.place()
	if cursor.err != nil {
		return nil, cursor.err
	}
	return file.bytes(names, size)
}

// tableNode reads some of the entries of a group in the old form.
func (file *File) tableNode(at int64, names []byte) ([]link, error) {
	const (
		before = 8
		soft   = 2 // An entry of this kind has the path of another object.
	)
	start, err := file.bytes(at, before)
	if err != nil {
		return nil, err
	}
	if string(start[:4]) != "SNOD" {
		return nil, damaged("a part of a group is not where it should be")
	}
	count := int64(little.Uint16(start[6:]))
	data, err := file.bytes(at+before, count*(2*file.placeBytes+24))
	if err != nil {
		return nil, err
	}
	cursor := &cursor{file: file, data: data}
	links := make([]link, 0, count)
	for range count {
		name, err := file.textAt(names, cursor.size(file.placeBytes))
		if err != nil {
			return nil, err
		}
		entry := link{name: name, at: cursor.place()}
		kind := cursor.number(4)
		cursor.take(4)
		more := cursor.take(16)
		if kind == soft {
			entry.at = nowhere
			if entry.path, err = file.textAt(names, int64(little.Uint32(more))); err != nil {
				return nil, err
			}
		}
		links = append(links, entry)
	}
	return links, cursor.err
}

// textAt returns a text that ends before a 0. Several links may have the same one.
func (file *File) textAt(heap []byte, at int64) (string, error) {
	if at < 0 || at >= int64(len(heap)) {
		return "", damaged("a name is missing")
	}
	end := bytes.IndexByte(heap[at:], 0)
	if end < 0 {
		return "", damaged("a name has no end")
	}
	if err := file.spend(int64(end)); err != nil {
		return "", err
	}
	return string(heap[at:][:end]), nil
}
