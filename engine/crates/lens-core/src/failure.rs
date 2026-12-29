//! Why data does not arrive.

use serde::{Deserialize, Serialize};

/// Why something could not be loaded, as far as it matters for what to do next. The later
/// ones are the more serious ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Failure {
    /// The server had a problem with this request, or did not answer. It is worth trying
    /// again a few times.
    Server,
    /// The data cannot be decoded.
    Damaged,
    /// The server cannot be reached. Everything waits and is tried again.
    Offline,
    /// The user may not see the file. Nothing more is requested.
    NotAllowed,
    /// The session has ended. Nothing more is requested until somebody has signed in.
    SignedOut,
    /// The file has been replaced since it was opened. Nothing more is requested.
    Changed,
}

impl Failure {
    /// Whether every other request would fail in the same way.
    #[must_use]
    pub const fn concerns_all(self) -> bool {
        !matches!(self, Self::Server | Self::Damaged)
    }
}
