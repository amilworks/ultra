package hdf5

// Kinds of the messages in the header of an object that are read.
const (
	messageSpace      = 0x01 // the shape of a data set
	messageLinks      = 0x02 // where the links of a large group are
	messageType       = 0x03
	messageOldFill    = 0x04
	messageFill       = 0x05
	messageLink       = 0x06
	messageExternal   = 0x07 // the numbers are in other files
	messageLayout     = 0x08
	messageGroup      = 0x0a
	messageFilters    = 0x0b
	messageAttribute  = 0x0c
	messageMore       = 0x10 // where the header goes on
	messageTable      = 0x11 // the links of a group in the old form
	messageAttributes = 0x15 // where the attributes are, if there are many
)

// message is a part of the header of an object.
type message struct {
	kind uint64
	data []byte
	// isShared means that data only says where the message is.
	isShared bool
}

// Object is a group, a data set, or something else that has a header.
type Object struct {
	file     *File
	at       int64
	messages []message
}

const (
	// maxBlocks is how many parts a header may have. Each comes from a message that does not fit into the
	// one before.
	maxBlocks = 1024
	// messageBytes is what a message takes in memory besides its content.
	messageBytes = 40
)

// object reads the header at a place.
func (file *File) object(at int64) (*Object, error) {
	object := &Object{file: file, at: at}
	start, err := file.some(at, 32)
	if err != nil {
		return nil, err
	}
	if len(start) >= 4 && string(start[:4]) == "OHDR" {
		return object, object.readNew(start)
	}
	return object, object.readOld(start)
}

// span is a part of the file.
type span struct{ at, bytes int64 }

// readOld reads a header of version 1.
func (object *Object) readOld(start []byte) error {
	cursor := &cursor{file: object.file, data: start}
	if cursor.number(1) != 1 {
		return damaged("there is no object where one should be")
	}
	cursor.take(1)
	count := cursor.number(2)
	cursor.take(4) // how often it is linked
	bytes := cursor.size(4)
	if cursor.err != nil {
		return cursor.err
	}
	const before = 16 // bytes before the first message
	blocks := []span{{object.at + before, bytes}}
	for i := 0; i < len(blocks); i++ {
		data, err := object.file.bytes(blocks[i].at, blocks[i].bytes)
		if err != nil {
			return err
		}
		cursor.data = data
		// What is left at the end is too short for a message.
		for ; count > 0 && len(cursor.data) >= 8; count-- {
			kind, size := cursor.number(2), cursor.size(2)
			flags := cursor.number(1)
			cursor.take(3)
			if blocks, err = object.add(blocks, kind, flags, cursor.take(size)); err != nil {
				return err
			}
		}
		if cursor.err != nil {
			return cursor.err
		}
	}
	return nil
}

// readNew reads a header of version 2.
func (object *Object) readNew(start []byte) error {
	cursor := &cursor{file: object.file, data: start[len("OHDR"):]}
	if cursor.number(1) != 2 {
		return unsupported("a header of a later version")
	}
	flags := cursor.number(1)
	if flags&0x20 != 0 {
		cursor.take(16) // when it was made and changed
	}
	if flags&0x10 != 0 {
		cursor.take(4)
	}
	bytes := cursor.size(1 << (flags & 3))
	if cursor.err != nil {
		return cursor.err
	}
	before := int64(len(start) - len(cursor.data))
	data, err := object.file.bytes(object.at, before+bytes+checksumBytes)
	if err != nil {
		return err
	}
	if err := object.file.verify(data); err != nil {
		return err
	}
	first := int64(4) // bytes of a message before its content
	if flags&0x04 != 0 {
		first += 2
	}
	var blocks []span
	cursor.data = data[before : before+bytes]
	for i := 0; ; i++ {
		// What is left at the end is too short for a message.
		for int64(len(cursor.data)) >= first {
			kind, size, flags := cursor.number(1), cursor.size(2), cursor.number(1)
			cursor.take(first - 4)
			if blocks, err = object.add(blocks, kind, flags, cursor.take(size)); err != nil {
				return err
			}
		}
		if cursor.err != nil || i == len(blocks) {
			return cursor.err
		}
		if cursor, err = object.file.block(blocks[i].at, blocks[i].bytes, "OCHK"); err != nil {
			return err
		}
	}
}

// add keeps a message, or adds the part of the header that it leads to.
func (object *Object) add(blocks []span, kind, flags uint64, data []byte) ([]span, error) {
	if kind != messageMore {
		object.messages = append(object.messages, message{kind, data, flags&2 != 0})
		return blocks, object.file.spend(messageBytes)
	}
	cursor := &cursor{file: object.file, data: data}
	more := span{cursor.place(), cursor.length()}
	if len(blocks) == maxBlocks {
		return nil, damaged("a header has no end")
	}
	return append(blocks, more), cursor.err
}

// find returns the first message of a kind, or nil if there is none.
func (object *Object) find(kind uint64) (*cursor, error) {
	for _, message := range object.messages {
		if message.kind == kind {
			return object.open(message)
		}
	}
	return nil, nil
}

// open returns the content of a message. If several objects share it, it is in the header of another one.
func (object *Object) open(message message) (*cursor, error) {
	content := &cursor{file: object.file, data: message.data}
	if !message.isShared {
		return content, nil
	}
	other, err := object.file.shared(content)
	if err != nil {
		return nil, err
	}
	for _, theirs := range other.messages {
		if theirs.kind == message.kind && !theirs.isShared {
			return &cursor{file: object.file, data: theirs.data}, nil
		}
	}
	return nil, damaged("a shared part is missing")
}

// shared returns the object that has a shared message.
func (file *File) shared(cursor *cursor) (*Object, error) {
	version, kind := cursor.number(1), cursor.number(1)
	switch {
	case version == 1:
		cursor.take(6)
	case version == 2, version == 3 && kind == 2:
	default:
		return nil, unsupported("parts of headers that lie in a heap")
	}
	at := cursor.place()
	if cursor.err != nil {
		return nil, cursor.err
	}
	return file.object(at)
}

// IsGroup reports whether an object has links to others.
func (object *Object) IsGroup() bool {
	return object.has(messageTable) || object.has(messageLinks) || object.has(messageLink) || object.has(messageGroup)
}

// IsDataset reports whether an object has numbers, or something else in rows.
func (object *Object) IsDataset() bool {
	return object.has(messageSpace) && object.has(messageType) && object.has(messageLayout)
}

func (object *Object) has(kind uint64) bool {
	for _, message := range object.messages {
		if message.kind == kind {
			return true
		}
	}
	return false
}
