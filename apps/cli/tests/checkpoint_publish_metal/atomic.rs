use super::*;
use pensieve_project::checkpoint::Checkpoint;

fn prepare(path: &Path, g: &StepBoundary<'_>, inputs: Inputs<'_>) -> (Project, Checkpoint) {
    let p = Project::open(path).unwrap();
    let checkpoint = p
        .prepare_checkpoint(
            g.contract(),
            clip(),
            &g.capture().unwrap(),
            inputs.capture(g).unwrap(),
        )
        .unwrap();
    (p, checkpoint)
}
fn stage(path: &Path) -> Option<PathBuf> {
    fs::read_dir(path.with_extension("pensieve.generations"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".writing-")
        })
        .map(|p| p.join("snapshot.pensieve"))
}

pub fn child(path: &Path, mut g: StepBoundary<'_>, inputs: Inputs<'_>, trigger: &str) {
    let bytes = Project::open_read_only(path)
        .unwrap()
        .load_checkpoint(g.contract(), clip(), 3)
        .unwrap()
        .unwrap();
    inputs.restore(&mut g, &bytes, 5).unwrap();
    step(&mut g);
    step(&mut g);
    let (p, c) = prepare(path, &g, inputs);
    let base = path.to_owned();
    let writing = trigger == "writing";
    p.publish_checkpoint_with(
        c,
        move |_| {
            if writing
                && stage(&base).is_some_and(|s| {
                    s.join("training/runs/10/checkpoints/step_5/parameters.bin")
                        .exists()
                })
            {
                std::process::exit(79)
            }
            true
        },
        |phase, _| {
            if format!("{phase:?}") == trigger {
                std::process::exit(79)
            }
            Ok(())
        },
    )
    .unwrap();
    panic!("interruption missed");
}
fn interrupt(path: &Path, trigger: &str) {
    let output = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "checkpoint_metal",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PENSIEVE_179_CHILD", trigger)
        .env("PENSIEVE_179_PROJECT", path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(79), "{output:?}");
    println!("INTERRUPT179 trigger={trigger} exit=79 ledger=unavailable");
}

fn contents(path: &Path) -> Vec<Vec<u8>> {
    [
        "manifest.json",
        "manifest.sha256",
        "context.bin",
        "parameters.bin",
        "optimizer.bin",
    ]
    .map(|f| fs::read(path.join(f)).unwrap())
    .to_vec()
}

pub fn before(path: &Path, g: &StepBoundary<'_>, inputs: Inputs<'_>) {
    use PublishStep::*;
    let pointer = fs::read(path.join("project.json")).unwrap();
    let first = contents(&directory(path, 3));
    let unchanged = || {
        assert_eq!(fs::read(path.join("project.json")).unwrap(), pointer);
        assert_eq!(contents(&directory(path, 3)), first);
        let p = Project::open_read_only(path).unwrap();
        assert_eq!(p.checkpoint_steps("10").unwrap(), [3]);
        let old = p.load_checkpoint(g.contract(), clip(), 3).unwrap().unwrap();
        assert_eq!(old, first[2..].concat());
        assert!(
            p.load_checkpoint(g.contract(), clip(), 5)
                .unwrap()
                .is_none()
        );
    };
    let (p, c) = prepare(path, g, inputs);
    assert!(matches!(Project::open(path), Err(ProjectError::Busy)));
    let base = path.to_owned();
    let cancelled = p.publish_checkpoint_with(
        c,
        move |_| {
            !stage(&base).is_some_and(|s| {
                s.join("training/runs/10/checkpoints/step_5/context.bin")
                    .exists()
            })
        },
        |_, _| Ok(()),
    );
    assert!(matches!(
        cancelled,
        Err(ProjectError::Invalid("save cancelled"))
    ));
    assert!(stage(path).is_none());
    unchanged();
    println!("FAULT179 cancel=partial unchanged=true");

    for target in [
        Prepared,
        Volume,
        ProbeReplace,
        ProbeSync,
        Validate,
        FileSync,
        DirectorySync,
        PointerWrite,
        PointerSync,
        Replace,
    ] {
        let (p, c) = prepare(path, g, inputs);
        let mut hit = false;
        let result = p.publish_checkpoint_with(
            c,
            |_| true,
            |phase, file| {
                if phase == target
                    && (!matches!(phase, FileSync | DirectorySync)
                        || file.components().any(|part| part.as_os_str() == "step_5"))
                {
                    hit = true;
                    return Err(io::Error::other("injected"));
                }
                Ok(())
            },
        );
        assert!(
            hit && matches!(result, Err(ProjectError::Io(_))),
            "{target:?} {result:?}"
        );
        unchanged();
        println!("FAULT179 before={target:?} unchanged=true");
    }
    for trigger in ["writing", "Replace"] {
        interrupt(path, trigger);
        unchanged();
        list(path, &[3]);
        let result = cli(path, "resume", "10", &["100", "3", "5"], None);
        let bytes = inputs.capture(g).unwrap();
        assert_eq!(
            result["result"]["pctx_sha256"],
            json!(&bytes[bytes.len() - 32..])
        );
        if trigger == "writing" {
            let dir = stage(path).unwrap();
            cli(
                &dir,
                "resume",
                "10",
                &["100", "5", "6"],
                Some("checkpoint_invalid"),
            );
        }
        let collection = Project::collect_garbage(path).unwrap();
        println!("GC179 {trigger} {collection:?}");
        assert!(collection.stages >= 1);
        assert!(stage(path).is_none());
        if trigger == "Replace" {
            assert_eq!(collection.pointers, 1);
        }
        unchanged();
    }
    let orphan = fs::read_dir(path.with_extension("pensieve.generations"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.join("training/runs/10/checkpoints/step_5/manifest.json")
                .exists()
        })
        .unwrap();
    assert!(matches!(
        Project::open_read_only(&orphan)
            .unwrap()
            .checkpoint_steps("10"),
        Err(ProjectError::Invalid("unpublished checkpoint"))
    ));
    cli(
        &orphan,
        "resume",
        "10",
        &["100", "5", "6"],
        Some("checkpoint_invalid"),
    );
}

pub fn after(path: &Path, g: &StepBoundary<'_>, inputs: Inputs<'_>) {
    let first = contents(&directory(path, 3));
    let second = contents(&directory(path, 5));
    let (p, c) = prepare(path, g, inputs);
    let result = p.publish_checkpoint_with(
        c,
        |_| true,
        |phase, _| {
            if phase == PublishStep::RootSync {
                return Err(io::Error::other("post commit"));
            }
            Ok(())
        },
    );
    assert!(matches!(result, Err(ProjectError::PublishedSyncFailed(_))));
    println!("FAULT179 after=RootSync uncertain=true");
    list(path, &[3, 5, 8]);
    assert!(Project::collect_garbage(path).is_err());
    let bytes = Project::open_read_only(path)
        .unwrap()
        .load_checkpoint(g.contract(), clip(), 8)
        .unwrap()
        .unwrap();
    assert_eq!(bytes, inputs.capture(g).unwrap());
    // A normal editor save re-confirms a new generation. The frozen
    // catalog must carry every prior step, even across Run replacement.
    let (p, ws) = Project::open_workspace(path).unwrap();
    let ws = ws.unwrap();
    let run = p.run("10").unwrap();
    let mut session = p.into_save_session(ws.document, ws.workflow).unwrap();
    session.queue_run(run);
    session.start(1, |_| true).unwrap();
    let receipt = session.finish().unwrap();
    session.publish(&receipt).unwrap();
    drop(session);
    let gc = Project::collect_garbage(path).unwrap();
    println!("GC179 saved {gc:?}");
    assert!(gc.generations >= 1 && gc.retained_blocks >= 4);
    assert_eq!(gc.protected_versions, 1);
    assert_eq!(contents(&directory(path, 3)), first);
    assert_eq!(contents(&directory(path, 5)), second);
    list(path, &[3, 5, 8]);
}

pub fn post_crash(path: &Path, gpu: &Gpu, brush: &BrushViewer) {
    fixture::create(path, fixture::model());
    cli(path, "publish", "10", &["100", "0", "3"], None);
    let old = contents(&directory(path, 3));
    interrupt(path, "RootSync");
    list(path, &[3, 5]);
    assert_eq!(old, contents(&directory(path, 3)));
    with_gate(path, gpu, brush, |g, inputs| {
        let bytes = Project::open_read_only(path)
            .unwrap()
            .load_checkpoint(g.contract(), clip(), 5)
            .unwrap()
            .unwrap();
        let mut g = g;
        inputs.restore(&mut g, &bytes, 4).unwrap();
        assert_eq!(inputs.capture(&g).unwrap(), bytes);
    });
}
