//! What the program writes to the terminal.

use std::io::{self, ErrorKind, Write as _};

use anyhow::{Context as _, Result};

/// Says one sentence on standard error. If nobody reads that, there is nobody to tell.
pub(crate) fn say(sentence: &str) {
    let _ = writeln!(io::stderr(), "lens: {}", plain(sentence));
}

/// Writes a result to standard output.
pub(crate) fn print(text: &str) -> Result<()> {
    match writeln!(io::stdout(), "{text}") {
        // Such as `head`, which has seen enough.
        Err(error) if error.kind() == ErrorKind::BrokenPipe => Ok(()),
        written => written.context("cannot write to standard output"),
    }
}

/// Text for one line. Names come from the file, and a terminal obeys control characters.
pub(crate) fn plain(text: &str) -> String {
    text.chars().map(|c| if c.is_control() { char::REPLACEMENT_CHARACTER } else { c }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_cannot_control_the_terminal() {
        assert_eq!(plain("a\u{1b}[2Jb\nc µm"), "a\u{fffd}[2Jb\u{fffd}c µm");
    }
}
