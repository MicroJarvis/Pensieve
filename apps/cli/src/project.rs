//! The JSON envelope and process status follow the other headless commands.
use super::Error;
use pensieve_application::save_generation::{Recovery, RecoveryBackend};
use serde_json::{Value, json};
use std::path::Path;

pub(super) fn run<B: RecoveryBackend>(command: &str, args: &[String]) -> Result<Value, Error> {
    let usage = || {
        (
            "usage",
            "project check PATH | project recover PATH --generation N".into(),
        )
    };
    let (path, selection) = match (command, args) {
        ("check", [path]) => (path, None),
        ("recover", [path, flag, value]) if flag == "--generation" => {
            let n = value.parse::<i64>().map_err(|_| usage())?;
            if n < 0 {
                return Err(usage());
            }
            (path, Some(n))
        }
        _ => return Err(usage()),
    };
    let inspection = Recovery::<B>::check(Path::new(path)).map_err(|e| ("project", e))?;
    let report = inspection.report();
    let failure = selection.and_then(|generation| inspection.recover(generation).err());
    let code = if failure.is_some() {
        4
    } else if selection.is_some() || report.current_healthy() {
        0
    } else if report.read_only() {
        3
    } else {
        2
    };
    Ok(json!({
        "schema": 1, "command": format!("project {command}"),
        "status": if code == 0 {"ok"} else {"error"}, "exit_code": code,
        "candidates": report.candidates, "diagnostics": report.diagnostics,
        "read_only": report.read_only(), "error": failure,
        "recovered": selection.filter(|_| code == 0)
    }))
}
