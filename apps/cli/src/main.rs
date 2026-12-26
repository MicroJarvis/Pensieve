//! One JSON line on stdout. Backend tracing is confined to stderr.
use pensieve_application::headless::{Headless, Shot, ShotError};
use serde_json::{Value, json};
use std::{env, path::Path, process::ExitCode};

const USAGE: &str = "inspect INPUT.ply | render INPUT.ply --camera YAW PITCH ZOOM --size WIDTH HEIGHT --output FILE.png";
type Error = (&'static str, String);

fn run(args: &[String]) -> Result<Value, Error> {
    let usage = || ("usage", USAGE.to_owned());
    let [command, input, rest @ ..] = args else {
        return Err(usage());
    };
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
    .unwrap_or_else(|_| Err(("internal", "viewer panicked".to_owned())));
    match result {
        Ok(value) => {
            println!("{value}");
            ExitCode::SUCCESS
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
