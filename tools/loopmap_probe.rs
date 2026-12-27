//! Thin bridge from the bounded #125 NPZ reader to the shared IO adapter.
#![forbid(unsafe_code)]
use pensieve_reconstruction::{
    Reconstruction, ScalePolicy,
    admission::{self, Action, Component},
    loopmap::Profile,
};
use std::{
    io::{Read, Write},
    path::Path,
    process::ExitCode,
};

fn run() -> Result<Vec<u8>, String> {
    let args: Vec<_> = std::env::args_os().collect();
    let mut input = std::io::stdin().lock();
    let mut local = [0; 32];
    let (profile, policy) = match args.get(1).and_then(|s| s.to_str()) {
        Some("personal") => {
            input.read_exact(&mut local).map_err(|_| "permission")?;
            admission::research_review(Action::Format, &local).map_err(|_| "format")?;
            (Profile::Personal(&local), ScalePolicy::AllowUnknown)
        }
        Some("synthetic") => (Profile::SyntheticExact, ScalePolicy::AllowUnknown),
        #[cfg(loopmap_controls)]
        Some("research-control") => (Profile::SyntheticFiveView, ScalePolicy::AllowUnknown),
        Some("metric") => (Profile::SyntheticExact, ScalePolicy::RequireMetric),
        _ => {
            admission::authorize(Component::LoopMap, Action::Format)
                .map_err(|e| format!("{:?}", e.reason))?;
            return Err("real results unsupported".into());
        }
    };
    let root = Path::new(args.get(2).ok_or("missing root")?);
    let mut data = Vec::new();
    input
        .take(1024 * 1024 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    let imported = pensieve_io::loopmap::import(&data, root, policy, profile)?;
    let bytes = imported.model().to_json().map_err(|e| e.to_string())?;
    let read = Reconstruction::from_json(&bytes, root, policy).map_err(|e| e.to_string())?;
    if &read != imported.model() {
        return Err("roundtrip".into());
    }
    if args[1] == "personal" || args[1] == "research-control" {
        return serde_json::to_vec(&(imported.quality(), read.manifest()))
            .map_err(|e| e.to_string());
    }
    Ok(bytes)
}

fn main() -> ExitCode {
    match run() {
        Ok(bytes) => {
            std::io::stdout().write_all(&bytes).unwrap();
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}
