//! Synchronous boundary for a background worker. Only a reviewed frontend can
//! reach discovery. An output is a private, temporary candidate for a later
//! format review and import. No project or reconstruction is mutated here.

use pensieve_core::Cancellation;
use pensieve_reconstruction::admission::Denial;
use pensieve_reconstruction::external::Frontend;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(unix)]
mod process;
#[cfg(unix)]
pub(crate) use process::{monitor_solver, monitor_tool};
#[cfg(all(test, unix))]
mod tests;

pub struct Job {
    source: Source,
    pub input: PathBuf,
    /// Shared by discovery, version check and execution.
    pub timeout: Duration,
}

enum Source {
    Tool(Frontend, Option<PathBuf>),
    #[cfg(target_os = "macos")]
    Research([u8; 32]),
    #[cfg(all(test, unix))]
    Fixture(tests::Fixture),
}

impl Job {
    /// Personal research is supervised separately and cannot enter the fixture wizard.
    #[cfg(target_os = "macos")]
    pub(super) fn is_research(&self) -> bool {
        matches!(self.source, Source::Research(_))
    }

    /// #125 private job root. No caller-supplied executable or options.
    #[cfg(target_os = "macos")]
    pub fn loopmap_research(input: PathBuf, local: [u8; 32]) -> Self {
        Self {
            input,
            source: Source::Research(local),
            timeout: Duration::from_secs(600),
        }
    }

    pub fn new(
        frontend: Frontend,
        manual_path: Option<PathBuf>,
        input: PathBuf,
        timeout: Duration,
    ) -> Self {
        Self {
            source: Source::Tool(frontend, manual_path),
            input,
            timeout,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Admission,
    Discovery,
    Prepare,
    Version,
    Run,
    Output,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Failure {
    pub stage: Stage,
    pub problem: Problem,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Problem {
    Denied(Denial),
    UnsupportedPlatform,
    UnsupportedProtocol,
    MissingExecutable(PathBuf),
    NotExecutable(PathBuf),
    Io(io::ErrorKind),
    InvalidVersion,
    Exit {
        code: Option<i32>,
        signal: Option<i32>,
    },
    Descendants,
    Cleanup(io::ErrorKind),
    Cancelled,
    TimedOut,
    InvalidOutput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Stdout,
    Stderr,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Resolved(PathBuf),
    Version(String),
    /// Lines over 8 KiB are split. Invalid UTF-8 is replaced for display.
    Log {
        stage: Stage,
        stream: Stream,
        text: String,
    },
    Progress(u8),
}

#[derive(Debug)]
pub struct Candidate {
    pub executable: PathBuf,
    pub version: String,
    output: PathBuf,
    _workspace: tempfile::TempDir,
}

impl Candidate {
    /// Valid for the lifetime of this candidate. This is not an import grant.
    pub fn output(&self) -> &Path {
        &self.output
    }
}

/// None preserves the existing-data path without discovery or fallback.
/// The observer runs synchronously and should enqueue events without blocking.
pub fn run(
    job: Option<&Job>,
    cancellation: &Cancellation,
    mut observe: impl FnMut(Event),
) -> Result<Option<Candidate>, Failure> {
    let Some(job) = job else { return Ok(None) };
    let (name, manual) = match &job.source {
        Source::Tool(frontend, manual) => {
            let name = frontend
                .authorize(manual.as_deref())
                .map_err(|denial| Failure {
                    stage: Stage::Admission,
                    problem: Problem::Denied(denial),
                })?;
            // loopmap-infer has neither --version nor --input. Never send
            // the generic protocol, even if the review changes independently.
            if *frontend == Frontend::LoopMap {
                return Err(Failure {
                    stage: Stage::Admission,
                    problem: Problem::UnsupportedProtocol,
                });
            }
            (name, manual.as_deref())
        }
        #[cfg(all(test, unix))]
        Source::Fixture(fixture) => fixture.program(),
        #[cfg(target_os = "macos")]
        Source::Research(local) => {
            use pensieve_reconstruction::admission::{Action, research_review};
            for action in [Action::Invoke(None), Action::Format] {
                research_review(action, local).map_err(|denial| Failure {
                    stage: Stage::Admission,
                    problem: Problem::Denied(denial),
                })?;
            }
            (
                "python3.11",
                Some(Path::new(
                    "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11",
                )),
            )
        }
    };
    #[cfg(unix)]
    {
        process::execute(job, name, manual, cancellation, &mut observe).map(Some)
    }
    #[cfg(not(unix))]
    {
        let _ = (name, manual, cancellation, &mut observe);
        Err(Failure {
            stage: Stage::Discovery,
            problem: Problem::UnsupportedPlatform,
        })
    }
}

#[cfg(all(test, unix))]
pub(crate) use tests::fixture_job;
