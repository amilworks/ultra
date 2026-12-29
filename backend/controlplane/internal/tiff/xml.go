package tiff

import (
	"bufio"
	"bytes"
	"errors"
	"html"
	"io"
	"strings"
	"unicode/utf8"
)

// longestTag is more than any tag of a description has.
const longestTag = 64 << 10

// maxDepth is more than elements of a description lie inside of each other.
const maxDepth = 100

// errXML means that a text is no XML, or uses a part of XML that is not known here.
var errXML = errors.New("no XML")

// elements goes through the elements of an XML text. It knows just enough of XML for what
// microscopes write. The decoder of the standard library needs seconds for a description that
// lists a hundred thousand planes.
type elements struct {
	text *bufio.Reader
	// open has the names of the elements that have begun and not ended yet, one behind the
	// other, and ends the place where each of the names ends.
	open []byte
	ends []int
	// tag is what stands between the angle brackets of the element that began last.
	tag        []byte
	isEmpty    bool // it ends where it begins
	attributes []attribute
	isSplit    bool // attributes are those of the element
	err        error
}

type attribute struct{ name, value []byte }

func newElements(text io.Reader) *elements {
	return &elements{text: bufio.NewReaderSize(text, longestTag)}
}

// child goes to the next element that is directly inside of the one at a depth, where the
// outermost element has the depth 1. It returns false when that one has ended, or after an
// error.
func (elements *elements) child(depth int) bool {
	if elements.isEmpty {
		elements.isEmpty = false
		elements.leave()
	}
	for elements.err == nil && len(elements.ends) >= depth {
		tag, err := elements.next()
		if err != nil {
			elements.fail(err)
			return false
		}
		if name, isEnd := bytes.CutPrefix(tag, []byte("/")); isEnd {
			name = bytes.TrimRight(name, " \t\r\n")
			if len(elements.ends) == 0 || !bytes.Equal(name, elements.innermost()) {
				elements.fail(errXML)
				return false
			}
			elements.leave()
			continue
		}
		tag, isEmpty := bytes.CutSuffix(tag, []byte("/"))
		if len(elements.ends) == depth {
			elements.enter(tag)
			elements.tag, elements.isEmpty, elements.isSplit = tag, isEmpty, false
			return true
		}
		if !isEmpty {
			elements.enter(tag)
		}
	}
	return false
}

// fail notes an error. If the text ends too early, or has a tag that is too long, that is the
// fault of the text and not of its reader.
func (elements *elements) fail(err error) {
	if err == io.EOF || err == bufio.ErrBufferFull {
		err = errXML
	}
	elements.err = err
}

func (elements *elements) enter(tag []byte) {
	if len(elements.ends) == maxDepth {
		elements.fail(errXML)
		return
	}
	name := tag
	if end := bytes.IndexAny(tag, " \t\r\n"); end >= 0 {
		name = tag[:end]
	}
	elements.open = append(elements.open, name...)
	elements.ends = append(elements.ends, len(elements.open))
}

func (elements *elements) leave() {
	elements.open = elements.open[:len(elements.open)-len(elements.innermost())]
	elements.ends = elements.ends[:len(elements.ends)-1]
}

// innermost returns the name of the element that began last and has not ended.
func (elements *elements) innermost() []byte {
	start := 0
	if last := len(elements.ends) - 1; last > 0 {
		start = elements.ends[last-1]
	}
	return elements.open[start:]
}

// name returns the name of the element without the prefix of its namespace.
func (elements *elements) name() string {
	name := elements.innermost()
	return string(name[bytes.LastIndexByte(name, ':')+1:])
}

// next returns what stands between the next angle brackets. It skips comments and the like.
func (elements *elements) next() ([]byte, error) {
	for {
		if err := elements.skip("<"); err != nil {
			return nil, err
		}
		start, err := elements.text.Peek(3)
		if err != nil {
			return nil, err
		}
		switch {
		case start[0] == '?':
			err = elements.skip("?>")
		case string(start) == "!--":
			err = elements.skip("-->")
		case string(start) == "![C": // CDATA, a text that may contain brackets
			err = elements.skip("]]>")
		case start[0] == '!': // the declaration of a document type
			err = errXML
		default:
			return elements.bracket()
		}
		if err != nil {
			return nil, err
		}
	}
}

// skip goes on behind a mark.
func (elements *elements) skip(mark string) error {
	for {
		if _, err := elements.text.ReadSlice(mark[0]); err == bufio.ErrBufferFull {
			continue
		} else if err != nil {
			return err
		}
		rest, err := elements.text.Peek(len(mark) - 1)
		if err != nil {
			return err
		}
		if string(rest) == mark[1:] {
			_, err = elements.text.Discard(len(rest))
			return err
		}
	}
}

// bracket reads up to the bracket that closes a tag. The values of attributes may contain
// brackets.
func (elements *elements) bracket() ([]byte, error) {
	quote := byte(0) // the mark that ends the value which is being read, or 0
	for length := 0; ; {
		if _, err := elements.text.Peek(length + 1); err != nil {
			return nil, err
		}
		text, _ := elements.text.Peek(elements.text.Buffered())
		for ; length < len(text); length++ {
			switch letter := text[length]; {
			case letter == quote:
				quote = 0
			case quote != 0:
			case letter == '"' || letter == '\'':
				quote = letter
			case letter == '>':
				_, err := elements.text.Discard(length + 1)
				return text[:length], err
			}
		}
	}
}

// attribute returns the value of an attribute of the element, or "" without one.
func (elements *elements) attribute(name string) string {
	if !elements.isSplit {
		elements.split()
	}
	for _, attribute := range elements.attributes {
		if string(attribute.name) == name {
			return html.UnescapeString(readable(attribute.value))
		}
	}
	return ""
}

func (elements *elements) split() {
	elements.isSplit = true
	elements.attributes = elements.attributes[:0]
	_, rest, _ := bytes.Cut(elements.tag, elements.innermost())
	for {
		name, value, ok := bytes.Cut(rest, []byte("="))
		value = bytes.TrimLeft(value, " \t\r\n")
		if !ok {
			return
		}
		if len(value) == 0 || (value[0] != '"' && value[0] != '\'') {
			elements.fail(errXML)
			return
		}
		value, rest, _ = bytes.Cut(value[1:], value[:1])
		elements.attributes = append(elements.attributes, attribute{bytes.TrimSpace(name), value})
	}
}

// content returns the text at the beginning of the element.
func (elements *elements) content() string {
	if elements.isEmpty {
		return ""
	}
	text, err := elements.text.ReadSlice('<')
	if err != nil {
		elements.fail(err)
		return ""
	}
	content := html.UnescapeString(readable(text[:len(text)-1]))
	elements.err = elements.text.UnreadByte()
	return strings.TrimSpace(content)
}

// readable returns a text from a file. If it is not UTF-8 it is taken for the older Latin-1,
// in which a micrometre is still written now and then.
func readable(text []byte) string {
	if utf8.Valid(text) {
		return string(text)
	}
	letters := make([]rune, len(text))
	for i, letter := range text {
		letters[i] = rune(letter)
	}
	return string(letters)
}
