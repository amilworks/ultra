//! JSON as Zarr writers produce it.

use serde_json::Value;

/// Words that Python writes for numbers that are none. JSON does not know them.
const WORDS: [&str; 3] = ["NaN", "-Infinity", "Infinity"];

/// Reads a metadata file. A bare `NaN` or `Infinity` becomes a string, which is how Zarr 3
/// spells it. `None` if the text is no JSON even then.
#[must_use]
pub fn parse(text: &str) -> Option<Value> {
    serde_json::from_str(text).or_else(|_| serde_json::from_str(&quote_words(text))).ok()
}

fn quote_words(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut rest = text;
    let mut in_string = false;
    loop {
        let word = WORDS.iter().find_map(|word| Some((word, rest.strip_prefix(word)?)));
        if let Some((word, after)) = word.filter(|_| !in_string) {
            out.extend(["\"", word, "\""]);
            rest = after;
            continue;
        }
        let mut chars = rest.chars();
        let Some(char) = chars.next() else { return out };
        out.push(char);
        match char {
            '"' => in_string = !in_string,
            '\\' if in_string => out.extend(chars.next()),
            _ => {}
        }
        rest = chars.as_str();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn python_numbers_that_are_none_are_understood() {
        let text = r#"{"fill_value": NaN, "a": [-Infinity, Infinity, 1.5], "NaN": "a \" NaN \\"}"#;
        let expected = json!({
            "fill_value": "NaN", "a": ["-Infinity", "Infinity", 1.5], "NaN": "a \" NaN \\",
        });
        assert_eq!(parse(text), Some(expected));
    }

    #[test]
    fn what_is_no_json_stays_none() {
        for text in ["", "{", "{\"a\": nan}", "\"NaN", "NaNNaN", "\\"] {
            assert_eq!(parse(text), None, "{text:?}");
        }
        assert_eq!(parse("\u{e4}"), None);
        assert_eq!(parse("\"\u{e4}\""), Some(json!("\u{e4}")));
    }

    /// A deeply nested file must not use up the stack.
    #[test]
    fn deep_nesting_is_refused() {
        assert_eq!(parse(&"[".repeat(100_000)), None);
    }
}
