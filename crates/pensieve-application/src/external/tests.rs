use super::*;
use pensieve_reconstruction::{
    ScalePolicy,
    admission::{Action, Component, Reason, import_reviewed},
};
use rustix::{
    io::Errno,
    process::{Pid, test_kill_process, test_kill_process_group},
};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::time::Instant;

const SCRIPT: &[u8] = include_bytes!("fixture.pl");
const INPUT: &[u8] = include_bytes!("../../../pensieve-reconstruction/src/fixture.json");

// Only the executable we create in a fresh private directory can be resolved.
// No public fixture selector, Cargo feature, PATH entry or caller-supplied script.
pub(super) struct Fixture {
    dir: tempfile::TempDir,
    executable: PathBuf,
    manual: bool,
}

impl Fixture {
    fn new(mode: &str, manual: bool) -> Self {
        let dir = tempfile::Builder::new()
            .prefix("test tools ")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap();
        let executable = dir
            .path()
            .canonicalize()
            .unwrap()
            .join(format!("fixture {mode}"));
        fs::write(&executable, SCRIPT).unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
        Self {
            dir,
            executable,
            manual,
        }
    }

    pub(super) fn program(&self) -> (&str, Option<&Path>) {
        (
            self.executable.file_name().unwrap().to_str().unwrap(),
            self.manual.then_some(&self.executable),
        )
    }

    pub(super) fn search_path(&self) -> std::ffi::OsString {
        self.dir.path().as_os_str().to_owned()
    }

    pub(super) fn verify(&self, path: &Path) -> Result<(), Problem> {
        if path == self.executable
            && fs::symlink_metadata(path)
                .is_ok_and(|m| m.is_file() && m.len() == SCRIPT.len() as u64)
            && fs::read(path).is_ok_and(|bytes| bytes == SCRIPT)
        {
            Ok(())
        } else {
            Err(Problem::NotExecutable(path.to_owned()))
        }
    }

    pub(super) fn is_sparse(&self) -> bool {
        self.program().0.starts_with("fixture sparse-")
    }

    fn job(self) -> Job {
        let input = self.dir.path().join("input with spaces $(literal)");
        fs::write(&input, INPUT).unwrap();
        Job {
            input,
            source: Source::Fixture(self),
            timeout: Duration::from_secs(5),
        }
    }
}

#[test]
fn optional_and_denied_tools_never_discover_or_launch() {
    let token = Cancellation::default();
    let never = |_| panic!("unexpected process event");
    assert!(run(None, &token, never).unwrap().is_none());
    let trap = Fixture::new("ok", true);
    for (frontend, component) in [
        (Frontend::Colmap, Component::Colmap),
        (Frontend::Glomap, Component::Glomap),
        (Frontend::LoopMap, Component::LoopMap),
        (Frontend::Ffmpeg, Component::Ffmpeg),
    ] {
        for manual in [
            None,
            Some(trap.executable.clone()),
            Some(PathBuf::from("/missing tool")),
        ] {
            let job = Job::new(frontend, manual.clone(), PathBuf::new(), Duration::ZERO);
            let error = run(Some(&job), &token, never).unwrap_err();
            assert_eq!(
                error,
                Failure {
                    stage: Stage::Admission,
                    problem: Problem::Denied(Denial {
                        component,
                        action: Action::Invoke(manual),
                        reason: Reason::NoInvocationGrant,
                    })
                }
            );
        }
    }
}

fn assert_reaped(events: &[Event]) {
    for event in events {
        let Event::Log { text, .. } = event else {
            continue;
        };
        if let Some(pids) = text
            .strip_prefix("tree=")
            .or_else(|| text.strip_prefix("leader="))
            .or_else(|| text.strip_prefix("checking "))
        {
            for (index, value) in pids.split_whitespace().enumerate() {
                let pid = Pid::from_raw(value.parse().unwrap()).unwrap();
                assert_eq!(test_kill_process(pid), Err(Errno::SRCH), "{pid:?}");
                if index == 0 {
                    assert_eq!(test_kill_process_group(pid), Err(Errno::SRCH), "{pid:?}");
                }
            }
            println!("reaped {text}, group absent");
        }
    }
}

#[test]
fn spaced_paths_version_streams_progress_and_isolated_candidates() {
    let mut candidates = vec![];
    for manual in [true, false] {
        let job = Fixture::new("ok", manual).job();
        let mut events = vec![];
        let candidate = run(Some(&job), &Cancellation::default(), |e| events.push(e))
            .unwrap()
            .unwrap();
        assert_eq!(candidate.version, "fixture 1.0");
        assert_eq!(fs::read(candidate.output()).unwrap(), INPUT);
        assert!(candidate.executable.is_absolute());
        assert_eq!(
            events.first(),
            Some(&Event::Resolved(candidate.executable.clone()))
        );
        assert!(events.contains(&Event::Version("fixture 1.0".into())));
        assert!(events.contains(&Event::Log {
            stage: Stage::Run,
            stream: Stream::Stderr,
            text: "running".into()
        }));
        assert!(events.contains(&Event::Log {
            stage: Stage::Run,
            stream: Stream::Stdout,
            text: "last".into()
        }));
        let mut progress = vec![];
        let mut bytes = 0;
        for event in &events {
            match event {
                Event::Progress(n) => progress.push(*n),
                Event::Log {
                    stream: Stream::Stderr,
                    text,
                    ..
                } if text.starts_with('x') => {
                    assert!(text.len() <= 8192);
                    bytes += text.len();
                }
                _ => {}
            }
        }
        assert_eq!(bytes, 150000);
        assert_eq!(progress, [35, 80, 100]);
        assert_eq!(events.last(), Some(&Event::Progress(100)));
        assert_reaped(&events);
        candidates.push(candidate);
    }
    let first = candidates[0].output().to_owned();
    assert_ne!(first, candidates[1].output());
    drop(candidates);
    assert!(!first.parent().unwrap().parent().unwrap().exists());
}

#[test]
fn discovery_and_preflight_errors() {
    for manual in [true, false] {
        let fixture = Fixture::new("ok", manual);
        fs::remove_file(&fixture.executable).unwrap();
        let job = fixture.job();
        let error = run(Some(&job), &Cancellation::default(), |_| panic!()).unwrap_err();
        assert_eq!(error.stage, Stage::Discovery);
        assert!(matches!(error.problem, Problem::MissingExecutable(_)));
    }
    let fixture = Fixture::new("ok", true);
    fs::write(&fixture.executable, b"unreviewed replacement").unwrap();
    let error = run(Some(&fixture.job()), &Cancellation::default(), |_| {}).unwrap_err();
    assert!(matches!(error.problem, Problem::NotExecutable(_)));
    let mut job = Fixture::new("ok", true).job();
    job.timeout = Duration::ZERO;
    let token = Cancellation::default();
    assert_eq!(
        run(Some(&job), &token, |_| panic!()).unwrap_err().problem,
        Problem::TimedOut
    );
    token.cancel();
    assert_eq!(
        run(Some(&job), &token, |_| panic!()).unwrap_err().problem,
        Problem::Cancelled
    );
    fs::remove_file(&job.input).unwrap();
    job.timeout = Duration::from_secs(1);
    let error = run(Some(&job), &Cancellation::default(), |_| {}).unwrap_err();
    assert_eq!(
        error,
        Failure {
            stage: Stage::Prepare,
            problem: Problem::Io(io::ErrorKind::NotFound)
        }
    );
}

#[test]
fn version_and_output_must_succeed() {
    for (mode, stage, problem) in [
        (
            "bad-probe",
            Stage::Version,
            Problem::Exit {
                code: Some(17),
                signal: None,
            },
        ),
        ("empty-probe", Stage::Version, Problem::InvalidVersion),
        ("no-output", Stage::Output, Problem::InvalidOutput),
        ("link", Stage::Output, Problem::InvalidOutput),
    ] {
        let job = Fixture::new(mode, false).job();
        let events = &mut vec![];
        let result = run(Some(&job), &Cancellation::default(), |e| events.push(e));
        assert_eq!(result.unwrap_err(), Failure { stage, problem });
        assert!(!events.contains(&Event::Progress(100)));
        if stage == Stage::Version {
            assert!(!events.iter().any(|e| matches!(
                e,
                Event::Log {
                    stage: Stage::Run,
                    ..
                }
            )));
        }
        assert_reaped(events);
    }
}

#[test]
fn stop_racing_probe_and_run_exit_keeps_its_cause() {
    for stage in [Stage::Version, Stage::Run] {
        for problem in (0..12)
            .map(|_| Problem::Cancelled)
            .chain([Problem::TimedOut])
        {
            let mut job = Fixture::new("ok", true).job();
            if problem == Problem::TimedOut {
                job.timeout = Duration::from_millis(500);
            }
            let token = Cancellation::default();
            let mut events = vec![];
            let mut triggered = false;
            let err = run(Some(&job), &token, |event| {
                let last_probe_line = matches!(&event, Event::Log {
                    stage: Stage::Version, stream: Stream::Stdout, text,
                } if text == "fixture 1.0");
                if (stage == Stage::Version && last_probe_line)
                    || (stage == Stage::Run && event == Event::Progress(80))
                {
                    triggered = true;
                    if problem == Problem::Cancelled {
                        token.cancel();
                    } else {
                        // Let the process exit and the deadline expire in
                        // the same callback, before the next try_wait.
                        std::thread::sleep(job.timeout);
                    }
                }
                events.push(event);
            })
            .unwrap_err();
            assert_reaped(&events);
            assert!(triggered);
            assert_eq!(err, Failure { stage, problem });
            assert!(!events.contains(&Event::Progress(100)));
            assert_eq!(
                events.iter().any(|e| matches!(e, Event::Version(_))),
                stage == Stage::Run
            );
        }
    }
}

#[test]
fn unfinished_trees_never_publish_even_valid_partial_results() {
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    for (name, w, h) in [
        ("a.png", 80, 60),
        ("b.png", 128, 96),
        ("c.png", 80, 60),
        ("mask.png", 80, 60),
    ] {
        image::GrayImage::new(w, h).save(root.join(name)).unwrap();
    }
    let entry = root.join("project.json");
    fs::write(&entry, b"previous generation").unwrap();
    let old = import_reviewed(INPUT, root, ScalePolicy::RequireMetric).unwrap();
    let mut stored = old.clone();
    let mut commits = 0;
    for (mode, expected) in [
        (
            "exit",
            Some(Problem::Exit {
                code: Some(23),
                signal: None,
            }),
        ),
        ("orphan", Some(Problem::Descendants)),
        ("closed", Some(Problem::Descendants)),
        ("timeout", Some(Problem::TimedOut)),
        ("cancel", Some(Problem::Cancelled)),
        ("slow-probe", Some(Problem::TimedOut)),
        ("slow-probe", Some(Problem::Cancelled)),
        ("ok", None),
    ] {
        let mut job = Fixture::new(mode, true).job();
        if expected == Some(Problem::TimedOut) {
            job.timeout = Duration::from_millis(750);
        }
        let token = Cancellation::default();
        let control = token.clone();
        let mut events = vec![];
        let mut partial = None;
        let start = Instant::now();
        let result = run(Some(&job), &token, |event| {
            if let Event::Log { text, .. } = &event {
                if text.starts_with("tree=") && expected == Some(Problem::Cancelled) {
                    control.cancel();
                }
                if let Some(path) = text.strip_prefix("output=") {
                    assert_eq!(fs::read(path).unwrap(), INPUT);
                    partial = Some(PathBuf::from(path));
                }
            }
            events.push(event);
        })
        .map(|candidate| {
            let bytes = fs::read(candidate.unwrap().output()).unwrap();
            stored = import_reviewed(&bytes, root, ScalePolicy::RequireMetric).unwrap();
            fs::write(&entry, b"next generation").unwrap();
            commits += 1;
        });
        assert!(start.elapsed() < Duration::from_secs(4));
        assert_reaped(&events);
        let Some(expected) = expected else {
            result.unwrap();
            assert_eq!(commits, 1);
            assert_eq!(fs::read(&entry).unwrap(), b"next generation");
            continue;
        };
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Log { text, .. } if text.starts_with("tree=")))
        );
        let stage = if mode == "slow-probe" {
            Stage::Version
        } else {
            Stage::Run
        };
        println!("{mode} {stage:?} {expected:?} {:?}", start.elapsed());
        assert_eq!(
            result.unwrap_err(),
            Failure {
                stage,
                problem: expected
            }
        );
        assert!(!events.contains(&Event::Progress(100)));
        if stage == Stage::Run {
            let path = partial.unwrap();
            assert!(!path.parent().unwrap().parent().unwrap().exists());
        }
        assert_eq!(commits, 0);
        assert_eq!(stored, old);
        assert_eq!(fs::read(&entry).unwrap(), b"previous generation");
    }
}

#[test]
fn sparse_pipeline() {
    use colmap::Error::*;
    use pensieve_io::colmap::{Error as ImportError, Failure as TableError};
    let data = tempfile::tempdir().unwrap();
    let images = data.path().join("images");
    fs::create_dir(&images).unwrap();
    let frame = image::GrayImage::new(800, 600);
    for name in (0..8)
        .map(|i| format!("view {i:02}.png"))
        .chain(["extra.png".into()])
    {
        frame.save(images.join(name)).unwrap();
    }
    let exit = |code| Problem::Exit {
        code: Some(code),
        signal: None,
    };
    let missing = Problem::Import(Box::new(ImportError::Table {
        name: "points3D.bin",
        offset: 0,
        cause: TableError::Read(io::ErrorKind::NotFound),
    }));
    let failures = [
        ("version", Stage::Version, Problem::InvalidVersion),
        ("extract", Stage::Extract, exit(13)),
        ("no-db", Stage::Extract, Problem::InvalidOutput),
        ("match", Stage::Match, exit(14)),
        ("map", Stage::Map, exit(15)),
        ("no-model", Stage::Output, Problem::InvalidOutput),
        ("multiple", Stage::Output, Problem::InvalidOutput),
        ("missing", Stage::Import, missing),
        ("empty", Stage::Import, Problem::Colmap(Empty)),
        ("behind", Stage::Import, Problem::Colmap(Projection)),
        ("mapping", Stage::Import, Problem::Colmap(Mapping)),
        ("orphan", Stage::Import, Problem::Colmap(Track)),
        ("reported", Stage::Import, Problem::Colmap(ReportedError)),
        ("quality", Stage::Import, Problem::Colmap(Quality)),
    ];
    let job = |mode: &str| Job {
        source: Source::Fixture(Fixture::new(&format!("sparse-{mode}"), true)),
        input: data.path().into(),
        timeout: Duration::from_secs(5),
    };
    let token = Cancellation::default();
    for (mode, stage, problem) in failures {
        let error = run(Some(&job(mode)), &token, |e| {
            assert_ne!(e, Event::Progress(100))
        })
        .unwrap_err();
        assert_eq!(error, Failure { stage, problem }, "{mode}");
    }
    let mut progress = Vec::new();
    let candidate = run(Some(&job("ok")), &token, |e| {
        if let Event::Progress(p) = e {
            progress.push(p)
        }
    })
    .unwrap()
    .unwrap();
    assert_eq!(progress, [30, 60, 90, 100]);
    let (_, metrics) = candidate.reconstruction.as_ref().unwrap();
    assert_eq!(
        *metrics,
        colmap::Metrics {
            registered: 8,
            points: 1,
            observations: 8,
            mean_px: 0.25,
            rms_px: 0.25,
            max_px: 0.25
        }
    );
    let output = candidate.output().to_owned();
    assert!(output.is_dir());
    drop(candidate);
    assert!(!output.exists());
    let error = run(Some(&job("ok")), &token, |e| {
        if e == Event::Progress(60) {
            token.cancel();
        }
    })
    .unwrap_err();
    assert_eq!(
        error,
        Failure {
            stage: Stage::Map,
            problem: Problem::Cancelled
        }
    );
}
