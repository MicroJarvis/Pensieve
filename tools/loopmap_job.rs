//! #125 single-use driver. stdout is a private pipe to the parent verifier.
#![forbid(unsafe_code)]
use pensieve_application::external::{self, Event, Job, Stream};
use pensieve_core::Cancellation;
use pensieve_reconstruction::admission::{Action, research_review};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::{fs, path::PathBuf, process::ExitCode};

fn run() -> Result<(), String> {
    let root = PathBuf::from(std::env::args_os().nth(1).ok_or("job")?);
    let mut local = [0; 32];
    std::io::stdin()
        .read_exact(&mut local)
        .map_err(|_| "permission")?;
    let job = Job::loopmap_research(root, local);
    let candidate = external::run(Some(&job), &Cancellation::default(), |event| {
        if let Event::Log { stream, text, .. } = event {
            eprintln!(
                "{} {}",
                if stream == Stream::Stdout {
                    "out"
                } else {
                    "err"
                },
                text
            );
        }
    })
    .map_err(|failure| format!("{failure:?}"))?
    .ok_or("no job")?;
    research_review(Action::Format, &local).map_err(|_| "format")?;
    let path = candidate.output();
    let info = fs::read(path.parent().unwrap().parent().unwrap().join("launch.json"))
        .map_err(|_| "launch")?;
    let bytes = fs::read(path).map_err(|_| "result")?;
    let mut output = std::io::stdout().lock();
    writeln!(
        output,
        "{} {:x} {:x}",
        info.len(),
        Sha256::digest(&info),
        Sha256::digest(&bytes)
    )
    .and_then(|_| output.write_all(&info))
    .and_then(|_| output.write_all(&bytes))
    .map_err(|_| "pipe".into())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}
