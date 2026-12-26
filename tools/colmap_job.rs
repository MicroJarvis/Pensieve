//! Private #123 replay driver. Uses the production entry point and no fixtures.
#![forbid(unsafe_code)]
use pensieve_application::external::{self, Event, Job, Problem, Stage};
use pensieve_core::Cancellation;
use pensieve_reconstruction::{
    admission::{self, Action, Component},
    colmap,
    external::Frontend,
};
use std::{env, fs, io::Write, path::Path, process::ExitCode, time::Duration};

fn main() -> ExitCode {
    let args: Vec<_> = env::args().collect();
    let [_, mode, root] = args.as_slice() else {
        return ExitCode::from(64);
    };
    let root = Path::new(root);
    match mode.as_str() {
        "inputs" => {
            return match colmap::check_inputs(root) {
                Ok(()) => {
                    println!("fixed views verified");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e:?}");
                    ExitCode::from(2)
                }
            };
        }
        "format" => {
            return match admission::authorize(Component::Colmap, Action::Format) {
                Err(e) => {
                    eprintln!("{e:?}");
                    ExitCode::from(3)
                }
                Ok(_) => ExitCode::SUCCESS,
            };
        }
        "auto" | "manual" | "live" => {}
        _ => return ExitCode::from(64),
    }
    let manual = match mode.as_str() {
        "manual" => Some(root.join("missing tool")),
        "live" => Some("/opt/homebrew/bin/colmap".into()),
        _ => None,
    };
    let job = Job::new(
        Frontend::Colmap,
        manual,
        root.into(),
        Duration::from_secs(300),
    );
    let mut events = Vec::new();
    let result = external::run(Some(&job), &Cancellation::default(), |e| events.push(e));
    if mode != "live" {
        assert!(events.is_empty(), "unexpected discovery");
    }
    match result {
        Err(e) => {
            if e.stage == Stage::Admission && matches!(e.problem, Problem::Denied(_)) {
                eprintln!("{e:?}");
                return ExitCode::from(3);
            }
            eprintln!("{events:?}\n{e:?}");
            ExitCode::from(4)
        }
        Ok(Some(candidate)) => {
            assert_eq!(mode, "live");
            let out = root.join("artifacts");
            fs::create_dir(&out).unwrap();
            let (model, m) = candidate.reconstruction.as_ref().unwrap();
            for file in ["cameras.bin", "images.bin", "points3D.bin"] {
                fs::copy(candidate.output().join(file), out.join(file)).unwrap();
            }
            fs::copy(
                candidate.output().join("../../database.db"),
                out.join("database.db"),
            )
            .unwrap();
            let mut log = fs::File::create(out.join("events.log")).unwrap();
            for event in &events {
                writeln!(log, "{event:?}").unwrap();
            }
            let progress = events
                .iter()
                .filter_map(|e| match e {
                    Event::Progress(p) => Some(*p),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(progress, [30, 60, 90, 100]);
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, Event::Version(_)))
                    .count(),
                1
            );
            assert_eq!(candidate.version, colmap::BANNER);
            fs::write(
                out.join("metrics.txt"),
                format!(
                    "{} {} {} {} {} {}\n",
                    m.registered, m.points, m.observations, m.mean_px, m.rms_px, m.max_px
                ),
            )
            .unwrap();
            std::io::stdout()
                .write_all(&model.to_json().unwrap())
                .unwrap();
            ExitCode::SUCCESS
        }
        _ => unreachable!(),
    }
}
