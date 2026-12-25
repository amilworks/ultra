package tiff

import (
	"bufio"
	"io"
	"os"
	"strings"
	"testing"
	"testing/iotest"
)

func TestElementsAreFoundAtTheirDepth(t *testing.T) {
	const text = `<?xml version="1.0"?>
		<!-- <not> an <element/> --><?nor <this/> ?><![CDATA[ </a:root> or <that/> ]]>
		<a:root x="1">
			<first/>text<second y='"two" > 1'><second y="inside"><deep/></second></second >
			<third
				z = "&lt;&#181;&amp;&quot;"
				w="" />
		</a:root>`
	// The result does not depend on how much the reader gives at once.
	for _, reader := range []io.Reader{strings.NewReader(text), iotest.OneByteReader(strings.NewReader(text))} {
		elements := newElements(reader)
		if !elements.child(0) {
			t.Fatal(elements.err)
		}
		is(t, "the outermost element", elements.name()+elements.attribute("x"), "root1")
		var children []string
		for elements.child(1) {
			children = append(children, elements.name()+":"+elements.attribute("y")+elements.attribute("z"))
		}
		is(t, "its children", children, []string{"first:", `second:"two" > 1`, `third:<` + "\u00b5" + `&"`})
		is(t, "the error", elements.err, nil)
		is(t, "whether there is more", elements.child(0), false)
	}
}

func TestAnAttributeIsTakenByItsWholeName(t *testing.T) {
	elements := newElements(strings.NewReader(`<a SizeXY="1" SizeX="2"/>`))
	is(t, "whether there is an element", elements.child(0), true)
	is(t, "the attribute", elements.attribute("SizeX"), "2")
	is(t, "one that is not there", elements.attribute("Size"), "")
}

func TestTheContentOfAnElementIsText(t *testing.T) {
	elements := newElements(strings.NewReader("<a><b> one &gt; none </b><b/>no<b>\xb5m</b><b>\u00b5m</b></a>"))
	elements.child(0)
	var contents []string
	for elements.child(1) {
		contents = append(contents, elements.content())
	}
	is(t, "the contents", contents, []string{"one > none", "", "\u00b5m", "\u00b5m"})
	is(t, "the error", elements.err, nil)
}

func TestATextThatIsNoXMLIsNoticed(t *testing.T) {
	// readAll goes through the outermost element of a text.
	readAll := func(text string) error {
		elements := newElements(strings.NewReader(text))
		if elements.child(0) {
			elements.attribute("x")
			for elements.child(1) {
				elements.content()
			}
		}
		return elements.err
	}
	nested := func(depth int) string { return strings.Repeat(`<a>`, depth) + strings.Repeat(`</a>`, depth) }
	for _, text := range []string{
		``, `text`, `<a`, `<a>`, `<a><b></a>`, `<a></b>`, `</a>`, `<a><b></c></a>`, `<a><!-- </a>`,
		`<a><![CDATA[ </a> ]]>`, `<!DOCTYPE a [<!ENTITY b "c">]><a></a>`, `<a x="1></a>`, `<a x=1></a>`, `<a x=></a>`,
		`<a><`, `<a><b>`, `<a><b>text`, `<a x="` + strings.Repeat("1", longestTag) + `"></a>`, nested(maxDepth + 1),
	} {
		if err := readAll(text); err != errXML {
			t.Errorf("%.40q: %v", text, err)
		}
	}
	for _, text := range []string{
		`<a></a>`, `<a x="1"><b>text</b></a>`, `<a><b><![CDATA[text]]></b></a>`, nested(maxDepth),
	} {
		if err := readAll(text); err != nil {
			t.Errorf("%.40q: %v", text, err)
		}
	}
}

func TestACommentEndsWhereverItsMarkLies(t *testing.T) {
	// The mark is read in two parts if it lies across the end of the buffer.
	for length := longestTag - 10; length <= longestTag; length++ {
		elements := newElements(strings.NewReader("<a><!--" + strings.Repeat("-", length) + "--><b/><!-- --></a>"))
		is(t, "whether there is an element", elements.child(0), true)
		is(t, "whether there is one behind the comment", elements.child(1), true)
	}
}

func TestAnErrorOfTheReaderIsNoFaultOfTheText(t *testing.T) {
	reader := io.MultiReader(strings.NewReader(`<a><b/>`), iotest.ErrReader(os.ErrClosed))
	elements := newElements(bufio.NewReader(reader))
	elements.child(0)
	for elements.child(1) {
	}
	is(t, "the error", elements.err, os.ErrClosed)
}
