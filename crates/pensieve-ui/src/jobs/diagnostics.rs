//! Raw technical data is confined to explicit details and clipboard actions.
use serde_json::Value;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Problem {
    Ply,
    Sog,
    Import,
    Runtime,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    problem: Problem,
    fields: Value,
}

impl Diagnostic {
    pub fn new(problem: Problem, fields: Value) -> Self {
        Self { problem, fields }
    }

    /// Only trusted text appears on the card, even when a producer's Display
    /// implementation embeds Rust Debug output or arbitrary file contents.
    pub fn summary(&self) -> &'static str {
        match self.problem {
            Problem::Ply => match self.fields["problem"].as_str() {
                Some("Truncated") => "The PLY ends early. Check that the download finished.",
                Some("Missing") => "A required PLY field is missing. Check the export settings.",
                Some("NonFinite" | "InvalidNumber") => "Invalid PLY number. Check the vertex data.",
                _ => "Cannot parse this PLY. Check the header and vertex data.",
            },
            Problem::Sog => "Cannot decode this SOG. Check that the package is complete.",
            Problem::Import => match self.fields["source"].as_str() {
                Some("budget") => "Not enough memory. Close unused assets and retry.",
                Some("read") => "Cannot read the file. Check the path and permissions.",
                _ => "Import failed. Check the file and available memory.",
            },
            Problem::Runtime => "Operation failed. Review the details before retrying.",
        }
    }

    // Compact JSON preserves newlines, quotes and absent fields unambiguously.
    pub fn details(&self) -> String {
        self.fields.to_string()
    }
}

pub const LOG_LIMIT: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Warning,
    Error,
}

#[derive(Default)]
pub struct Log(VecDeque<(Level, String)>);

impl Log {
    pub fn push(&mut self, level: Level, text: &str) {
        for line in text.lines().chain(text.is_empty().then_some("")) {
            if self.0.len() == LOG_LIMIT {
                self.0.pop_front();
            }
            self.0.push_back((level, line.to_owned()));
        }
    }

    pub fn filter(
        &self,
        level: Option<Level>,
        keyword: &str,
    ) -> impl Iterator<Item = (Level, &str)> {
        let keyword = keyword.to_lowercase();
        self.0
            .iter()
            .filter(move |(l, text)| {
                level.is_none_or(|wanted| *l == wanted)
                    && (keyword.is_empty() || text.to_lowercase().contains(&keyword))
            })
            .map(|(l, text)| (*l, text.as_str()))
    }
}
