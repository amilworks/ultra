package microscope

import (
	"encoding/xml"
	"errors"
	"io"
	"unicode/utf16"
	"unicode/utf8"
)

// maxTags is more than any description has. What is kept of each can take a hundred bytes of memory.
const maxTags = 1 << 20

// readXML reads a text in UTF-8 into a structure that names the elements it wants.
func readXML(text io.Reader, into any) error {
	letters := &xmlLetters{source: text}
	decoder := xml.NewDecoder(letters)
	decoder.Strict = false
	// Whatever the first line says, the text is in UTF-8.
	decoder.CharsetReader = func(_ string, input io.Reader) (io.Reader, error) { return input, nil }
	err := decoder.Decode(into)
	if err != nil && letters.err != nil && !errors.Is(letters.err, io.EOF) {
		return letters.err
	} else if err != nil {
		return damaged("its description cannot be read")
	}
	return nil
}

// xmlLetters reads a text, and counts the tags in it. XML knows no control characters, but some programs
// write them. Each becomes a blank.
type xmlLetters struct {
	source io.Reader
	tags   int
	err    error
}

func (letters *xmlLetters) Read(into []byte) (int, error) {
	count, err := letters.source.Read(into)
	for i, letter := range into[:count] {
		if letter == '<' {
			letters.tags++
		} else if letter < ' ' && letter != '\n' && letter != '\r' && letter != '\t' {
			into[i] = ' '
		}
	}
	if letters.tags > maxTags {
		count, err = 0, unsupported("a description with more than a million tags")
	}
	letters.err = err
	return count, err
}

// utf16Letters turns a text whose letters have two bytes into UTF-8.
type utf16Letters struct {
	source io.Reader
	raw    [4096]byte
	high   rune // the first half of a letter that takes twice as much, or 0
}

func (letters *utf16Letters) Read(into []byte) (int, error) {
	const most = 3 // bytes that one of two bytes becomes
	if len(into) < most {
		return 0, io.ErrShortBuffer
	}
	count, err := io.ReadFull(letters.source, letters.raw[:min(len(into)/most*2, len(letters.raw))])
	text := into[:0]
	for at := 0; at+2 <= count; at += 2 {
		letter := rune(little.Uint16(letters.raw[at:]))
		if letters.high != 0 {
			letter, letters.high = utf16.DecodeRune(letters.high, letter), 0
		} else if utf16.IsSurrogate(letter) {
			letters.high = letter
			continue
		}
		text = utf8.AppendRune(text, letter)
	}
	if err == io.ErrUnexpectedEOF {
		err = nil // The next call finds the end.
	}
	return len(text), err
}

// decodeUTF16 reads a short text whose letters have two bytes, up to the first that is 0.
func decodeUTF16(raw []byte) string {
	letters := make([]uint16, 0, len(raw)/2)
	for ; len(raw) >= 2; raw = raw[2:] {
		letter := little.Uint16(raw)
		if letter == 0 {
			break
		}
		letters = append(letters, letter)
	}
	return string(utf16.Decode(letters))
}
