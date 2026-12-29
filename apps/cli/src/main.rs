//! One JSON line on stdout. Backend tracing is confined to stderr.
mod project;
use pensieve_application::headless::{Headless, Shot, ShotError};
use pensieve_application::pipeline::{BatchConfig, read_config, run_queue};
use pensieve_cli::checkpoint;
use serde_json::{Value, json};
use std::{env, path::Path, process::ExitCode};

const USAGE: &str = "project apply PATH ACTION.json [--interactive] | project check PATH | project recover PATH --generation N | edit TRAINING_DIR --script FILE.json | run --config job.json | batch --config batch.json | inspect INPUT.(ply|sog) | render INPUT.(ply|sog) --camera YAW PITCH ZOOM --size WIDTH HEIGHT --output FILE.png";
type Error = (&'static str, String);

fn run(args: &[String]) -> Result<Value, Error> {
    let usage = || ("usage", USAGE.to_owned());
    let [command, input, rest @ ..] = args else {
        return Err(usage());
    };
    if command == "checkpoint" {
        return checkpoint::run(input, rest);
    }
    if command == "edit" {
        let [flag, path] = rest else {
            return Err(usage());
        };
        if flag != "--script" {
            return Err(usage());
        }
        return pensieve_editor::workspace::run_cli(Path::new(input), Path::new(path))
            .map_err(|e| ("edit", e.to_string()));
    }
    if command == "project" {
        if input == "apply" {
            let [path, file, flags @ ..] = rest else {
                return Err(usage());
            };
            let interactive = match flags {
                [] => false,
                [flag] if flag == "--interactive" => true,
                _ => return Err(usage()),
            };
            let action = pensieve_cli::Action::read(Path::new(file))?;
            if interactive && !matches!(action, pensieve_cli::Action::Train(_)) {
                return Err(usage());
            }
            let result = pensieve_cli::execute(
                Path::new(path),
                &action,
                if interactive { batch } else { |_| true },
            )?;
            if interactive && result["status"] == "ok" && result["published"] == true {
                eprintln!(
                    "{}",
                    json!({"saved":result["generation"],"pid":std::process::id()})
                );
                proceed();
            }
            return Ok(result);
        }
        return project::run::<pensieve_project::Project>(input, rest);
    }
    if matches!(command.as_str(), "run" | "batch") {
        let [path] = rest else { return Err(usage()) };
        if input != "--config" {
            return Err(usage());
        }
        let bytes = read_config(Path::new(path)).map_err(|e| ("config", format!("{path}: {e}")))?;
        let batch = if command == "run" {
            BatchConfig::single(&bytes)
        } else {
            BatchConfig::parse(&bytes)
        }
        .map_err(|e| ("config", format!("{path}: {e}")))?;
        let queue = run_queue(batch).map_err(|e| ("config", e.to_string()))?;
        let mut value = serde_json::to_value(&queue).map_err(|e| ("summary", e.to_string()))?;
        value["schema"] = json!(1);
        value["command"] = json!(command);
        value["status"] = json!(match queue.exit_code {
            0 => "ok",
            2 => "cancelled",
            _ => "error",
        });
        return Ok(value);
    }
    let render = match (command.as_str(), rest) {
        ("inspect", []) => None,
        ("render", [c, yaw, pitch, zoom, s, width, height, o, output])
            if c == "--camera" && s == "--size" && o == "--output" =>
        {
            let angle = |v: &str| {
                v.parse::<f64>()
                    .map_err(|_| ("camera", format!("invalid camera value {v}")))
            };
            let side = |v: &str| {
                v.parse::<u32>()
                    .map_err(|_| ("size", format!("invalid dimension {v}")))
            };
            let camera = [angle(yaw)?, angle(pitch)?, angle(zoom)?];
            let size = [side(width)?, side(height)?];
            let shot = Shot::new(size, camera).map_err(|err| match err {
                ShotError::Camera => {
                    let requirement = if camera.iter().all(|v| v.is_finite()) {
                        "yaw [-360,360], pitch [-90,90] degrees and zoom [-12,12] stops"
                    } else {
                        "finite yaw, pitch and zoom"
                    };
                    (
                        "camera",
                        format!("camera requires {requirement}, got {yaw} {pitch} {zoom}"),
                    )
                }
                ShotError::Size => (
                    "size",
                    "size must be 1..8192 per side and at most 16777216 pixels".into(),
                ),
            })?;
            Some((shot, camera, size, output))
        }
        _ => return Err(usage()),
    };
    let session =
        Headless::open(Path::new(input)).map_err(|e| ("load", format!("{input}: {e}")))?;
    let (info, [min, max]) = session.inspect();
    let mut report = json!({
        "schema":1, "status":"ok", "command":command, "input":input,
        "points":info.points,"bounds":{"min":min, "max":max},
        "metadata":{"name":info.name,"sh_count":info.sh_count,"bytes":info.bytes,
            "asset":info.version.asset.0,"topology":info.version.topology,"data":info.version.data}
    });
    if let Some((shot, camera, [width, height], output)) = render {
        session
            .render(&shot, Path::new(output))
            .map_err(|e| ("render", format!("{output}: {e}")))?;
        report["camera"] = json!(camera);
        report["image"] = json!({"format":"png","width":width,"height":height,"path":output});
    }
    Ok(report)
}

fn main() -> ExitCode {
    let args = env::args_os()
        .skip(1)
        .map(|s| s.into_string())
        .collect::<Result<Vec<_>, _>>();
    let result = std::panic::catch_unwind(|| match args {
        Ok(args) => run(&args),
        Err(_) => Err(("usage", "arguments must be UTF-8".to_owned())),
    })
    .unwrap_or_else(|_| Err(("internal", "command panicked".to_owned())));
    match result {
        Ok(value) => {
            println!("{value}");
            ExitCode::from(value["exit_code"].as_u64().unwrap_or(0) as u8)
        }
        Err((code, message)) => {
            println!(
                "{}",
                json!({"schema":1,"status":"error","code":code,"message":message})
            );
            ExitCode::FAILURE
        }
    }
}

// Allow an interactive client to cancel a long write at the first physical
// batch, and to inspect the durable receipt before ending the session.
fn proceed() -> bool {
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).is_ok() && answer.trim() == "continue"
}
fn batch(p: pensieve_project::save_generation::Progress) -> bool {
    if p.completed_units != 1 {
        return true;
    }
    eprintln!(
        "{}",
        json!({"writing":p.generation,"units":p.completed_units,"pid":std::process::id()})
    );
    proceed()
}
