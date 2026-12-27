//! Closed selection for pose and decoding jobs. No custom command or shell
//! adapter. Filename lookup belongs to application, after this decision.

use crate::admission::{self, Action, Component, Denial};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frontend {
    Colmap,
    Glomap,
    LoopMap,
    Ffmpeg,
}

impl Frontend {
    /// Return the discovery name only for an admitted local invocation.
    /// #120 currently rejects every invocation, including manual paths.
    pub fn authorize(self, manual: Option<&Path>) -> Result<&'static str, Denial> {
        let (component, name) = match self {
            Self::Colmap => (Component::Colmap, "colmap"),
            Self::Glomap => (Component::Glomap, "glomap"),
            Self::LoopMap => (Component::LoopMap, "loopmap-infer"),
            Self::Ffmpeg => (Component::Ffmpeg, "ffmpeg"),
        };
        admission::authorize(component, Action::Invoke(manual.map(Path::to_owned)))?;
        if self == Self::LoopMap {
            // A grant to start the interpreter alone would not authorize NPZ output.
            admission::authorize(component, Action::Format)?;
        }
        Ok(name)
    }
}
