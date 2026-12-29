//! One presentation and selection policy for command line and desktop.
//! Generation numbers are local to a project. Retain the inspected storage
//! evidence until the user makes a choice, never resolve from a directory scan.
use super::{Coordinator, SaveBackend, Source};
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Candidate {
    pub current: bool,
    pub generation: i64,
    pub name: Option<String>,
    /// None for publications predating source/time stamps.
    pub source: Option<Source>,
    pub unix_ms: Option<u64>,
    pub healthy: bool,
    pub diagnostic: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Report {
    pub candidates: Vec<Candidate>,
    pub diagnostics: Vec<String>,
}

impl Report {
    pub fn read_only(&self) -> bool {
        !self.candidates.iter().any(|c| c.healthy)
    }
    pub fn current_healthy(&self) -> bool {
        self.candidates.iter().any(|c| c.current && c.healthy)
    }
}

/// Storage owns validation of the original observation under the writer lock.
pub trait RecoveryBackend: Sized {
    type Evidence;
    type Session: ProjectEditor;
    fn inspect(path: &Path) -> Result<(Report, Self::Evidence), String>;
    fn apply(evidence: &Self::Evidence, candidate: &Candidate) -> Result<Self, String>;
    fn into_editor(self) -> Result<Coordinator<Self::Session>, String>;
}

pub trait ProjectEditor: SaveBackend {
    fn name(&self) -> &str;
    fn rename(&mut self, name: &str) -> Result<(), Self::Error>;
    fn scene_summary(&self) -> String;
    fn history_step(&mut self, redo: bool) -> Result<(), String>;
}

pub struct Recovery<B: RecoveryBackend> {
    report: Report,
    evidence: B::Evidence,
}

impl<B: RecoveryBackend> Recovery<B> {
    pub fn check(path: &Path) -> Result<Self, String> {
        let (report, evidence) = B::inspect(path)?;
        Ok(Self { report, evidence })
    }
    pub fn report(&self) -> &Report {
        &self.report
    }
    pub fn recover(&self, generation: i64) -> Result<B, String> {
        let candidate = self
            .report
            .candidates
            .iter()
            .find(|c| c.generation == generation && c.healthy)
            .ok_or("generation unavailable or damaged")?;
        B::apply(&self.evidence, candidate)
    }
}
