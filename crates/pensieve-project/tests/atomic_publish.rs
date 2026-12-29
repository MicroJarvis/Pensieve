//! Real publication, including concurrent independent processes and the first flat transition.
#![cfg(any(target_os = "macos", target_os = "linux"))]
#[allow(dead_code)]
#[path = "support/scene.rs"]
mod support;
use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_project::{save_generation::*, *};
use pensieve_scene::{AssetId, AssetPoints, StablePointId};
use std::{
    collections::BTreeMap,
    fs, io,
    os::unix::fs::{MetadataExt, PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};
use support::{HISTORY, MAIN, model, sha};

fn files(path: &Path) -> BTreeMap<PathBuf, String> {
    let mut result = BTreeMap::new();
    let mut todo = vec![path.to_owned()];
    while let Some(dir) = todo.pop() {
        for item in fs::read_dir(dir).unwrap() {
            let item = item.unwrap();
            let p = item.path();
            if item.file_type().unwrap().is_dir() {
                todo.push(p);
            } else {
                assert!(item.file_type().unwrap().is_file());
                result.insert(
                    p.strip_prefix(path).unwrap().to_owned(),
                    sha(fs::read(p).unwrap()),
                );
            }
        }
    }
    result
}

fn state(id: i64) -> (Document, Arc<AssetPoints>) {
    let points = Arc::new(AssetPoints::fresh(AssetId(id as u64), model(3 + id as usize)).unwrap());
    let scene = Scene {
        id: id as u64,
        nodes: vec![Node::new(
            8,
            None,
            format!("node-{id}"),
            Kind::Instance(Instance::new(points.version())),
        )],
        selected: Some(8),
        ..Default::default()
    };
    let mut doc = Document::new(scene, [points.clone()]).unwrap();
    doc.select(8, [StablePointId(id as u64)].into()).unwrap();
    (doc, points)
}

fn initial(path: &Path) -> SaveSession {
    Project::create(path, "test", "v0")
        .unwrap()
        .into_save_session(state(1).0, Workflow::default())
        .unwrap()
}

fn freeze(session: &mut SaveSession, id: i64, change: bool) -> Generation {
    session.rename(&format!("v{id}")).unwrap();
    if change {
        let (doc, points) = state(id);
        session
            .queue_asset(points, AssetLineage::default(), 2)
            .unwrap();
        *session.edit().0 = doc;
    }
    assert_eq!(session.start(1, |_| true).unwrap(), id);
    session.finish().unwrap()
}

fn compare(project: &Project, ws: Option<Workspace>, version: i64) {
    let id = project.metadata().revision;
    assert_eq!(project.metadata().name, format!("v{id}"));
    if id == 0 {
        assert!(ws.is_none() && project.gaussian_versions().unwrap().is_empty());
        return;
    }
    let ws = ws.unwrap();
    let (doc, _) = state(version);
    assert_eq!(ws.document.root(), doc.root());
    assert_eq!(ws.document.live().scene(), doc.live().scene());
    assert_eq!(ws.document.history(), doc.history());
    assert_eq!(ws.document.references(), doc.references());
    assert_eq!(ws.workflow, Workflow::default());
    assert!(ws.runs.is_empty());
    let versions = project.gaussian_versions().unwrap();
    assert_eq!(versions.len(), version as usize);
    for (n, v) in versions.into_iter().enumerate() {
        let (_, expected) = state(n as i64 + 1);
        assert_eq!(expected.version(), v);
        let actual = project.gaussian_asset(v).unwrap();
        assert!(expected.history().last().unwrap().matches(&actual.points));
    }
}

const READERS: usize = 4;
fn reader(root: &Path, number: usize) {
    let mut counts = [0; 4];
    let mut last = 0;
    let start = Instant::now();
    loop {
        assert!(start.elapsed() < Duration::from_secs(90));
        let (project, ws) = Project::open_workspace_read_only(root).unwrap();
        let id = project.metadata().revision;
        assert!(id >= last);
        last = id;
        compare(&project, ws, id);
        counts[id as usize] += 1;
        if counts[id as usize] == 15 {
            fs::write(
                root.parent().unwrap().join(format!("ready-{number}-{id}")),
                [],
            )
            .unwrap();
            if id == 3 {
                break;
            }
        }
    }
    assert!(counts.iter().all(|n| *n >= 15));
    println!(
        "READ reader={number} pid={} counts={counts:?} total={} partial=0 errors=0 torn=0",
        std::process::id(),
        counts.iter().sum::<usize>()
    );
}

fn child(path: &Path) -> Command {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "cold_reader", "--nocapture", "--test-threads=1"])
        .env("PENSIEVE_172_PATH", path);
    cmd
}

#[test]
fn cold_reader() {
    let Some(path) = std::env::var_os("PENSIEVE_172_PATH") else {
        return;
    };
    let path = Path::new(&path);
    if let Ok(id) = std::env::var("PENSIEVE_172_EXPECT") {
        let (p, ws) = Project::open_workspace_read_only(path).unwrap();
        assert_eq!(p.metadata().revision.to_string(), id);
        compare(&p, ws, 1);
    } else {
        reader(path, READERS);
    }
}

fn ready(dir: &Path, generation: i64) {
    let start = Instant::now();
    for i in 0..=READERS {
        while !dir.join(format!("ready-{i}-{generation}")).exists() {
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "reader {i}, generation {generation}"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }
}

#[test]
fn simultaneous_readers_first_switch_and_reopen() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("work.pensieve");
    let mut s = initial(&root);
    let original = files(&root);
    let mut cold = child(&root).spawn().unwrap();
    let threads: Vec<_> = (0..READERS)
        .map(|i| {
            let path = root.clone();
            thread::spawn(move || reader(&path, i))
        })
        .collect();
    let mut prior: Option<Generation> = None;
    for id in 1..=3 {
        let pinned = Project::open_read_only(&root).unwrap();
        let before = prior.as_ref().map(|g| files(&g.path));
        let g = freeze(&mut s, id, true);
        assert!(g.progress.new_blocks > 0);
        assert_eq!(g.progress.linked_blocks > 0, id > 1);
        let mut trace = vec![];
        s.publish_with(&g, |step, path| {
            if step == PublishStep::Replace {
                ready(tmp.path(), id - 1);
            }
            trace.push((step, path.to_owned()));
            Ok(())
        })
        .unwrap();
        check_order(&trace, &g);
        assert!(s.publish(&g).is_err());
        assert!(matches!(Project::open(&root), Err(ProjectError::Busy)));
        compare(&pinned, pinned.load_scene().unwrap(), id - 1);
        let pointer: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("project.json")).unwrap()).unwrap();
        if let Some(old) = prior {
            assert_eq!(pointer["previous"]["Snapshot"]["generation"], id - 1);
            assert_eq!(files(&old.path), before.unwrap());
            verify(&old.path, old.database_sha256).unwrap();
            let block = "assets/gaussian-1-0-0/0.bin";
            assert_eq!(
                old.path.join(block).metadata().unwrap().ino(),
                g.path.join(block).metadata().unwrap().ino()
            );
        } else {
            let legacy = g
                .path
                .parent()
                .unwrap()
                .join(pointer["previous"]["Legacy"].as_str().unwrap());
            assert_eq!(files(&legacy), original);
            assert!(Project::open(legacy).unwrap().rename("bad").is_err());
        }
        println!(
            "SWITCH id={id} new={} linked={} previous=unchanged",
            g.progress.new_blocks, g.progress.linked_blocks
        );
        prior = Some(g);
    }
    for t in threads {
        t.join().unwrap();
    }
    assert!(cold.wait().unwrap().success());
    drop(s);
    let (mut writer, ws) = Project::open_workspace(&root).unwrap();
    assert_eq!(writer.metadata().revision, 3);
    assert!(writer.rename("bypass").is_err());
    let ws = ws.unwrap();
    let mut s = writer.into_save_session(ws.document, ws.workflow).unwrap();
    let next = freeze(&mut s, 4, true);
    s.publish(&next).unwrap();
    drop(s);
    let p = Project::open(root).unwrap();
    compare(&p, p.load_scene().unwrap(), 4);
}

fn check_order(trace: &[(PublishStep, PathBuf)], g: &Generation) {
    use PublishStep::*;
    let mut phases: Vec<_> = trace.iter().map(|(step, _)| *step).collect();
    phases.dedup();
    assert_eq!(
        phases,
        [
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
            RootSync
        ]
    );
    let pos = |step, path: &Path| {
        trace
            .iter()
            .position(|(s, p)| *s == step && p == path)
            .unwrap()
    };
    for file in files(&g.path).keys() {
        let path = g.path.join(file);
        let mut order = pos(FileSync, &path);
        for dir in path.ancestors().skip(1) {
            let next = pos(DirectorySync, dir);
            assert!(order < next);
            order = next;
            if dir == g.path.parent().unwrap().parent().unwrap() {
                break;
            }
        }
    }
    println!("ORDER id={} trace={trace:?}", g.progress.generation);
}

fn cold_check(path: &Path, id: i64) {
    let output = child(path)
        .env("PENSIEVE_172_EXPECT", id.to_string())
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("1 passed")
    );
}

#[test]
fn retry_every_precommit_failure_and_stop_after_uncertain_sync() {
    use PublishStep::*;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("work.pensieve");
    let entry = root.join("project.json");
    let mut session = initial(&root);
    let mut old = freeze(&mut session, 1, true);
    session.publish(&old).unwrap();
    let cases = [
        ("prepared", Prepared),
        ("cross-volume", Volume),
        ("unsupported-rename", ProbeReplace),
        ("unsupported-directory-sync", ProbeSync),
        ("validation", Validate),
        ("file", FileSync),
        ("leaf", DirectorySync),
        ("assets", DirectorySync),
        ("generation", DirectorySync),
        ("generations", DirectorySync),
        ("parent", DirectorySync),
        ("write", PointerWrite),
        ("sync", PointerSync),
        ("cancel", Replace),
        ("rename", Replace),
    ];
    let mut tests = vec![];
    for (label, step) in cases {
        tests.push((label, Some(step), false));
        if !matches!(step, Volume | ProbeReplace | ProbeSync | Replace) {
            tests.push((label, Some(step), true));
        }
    }
    for name in [
        "readonly",
        "link",
        "directory-link",
        "wal",
        "shm",
        "database",
        "missing-block",
        "damaged-block",
        "scene",
        "history",
        "manifest",
        "index",
        "reference",
        "revision",
        "receipt-number",
        "receipt-path",
        "receipt-digest",
        "duplicate",
        "post-validation",
        "shared-db",
        "directory-swap",
        "readonly-root",
        "pointer-swap",
    ] {
        tests.push((name, None, false));
    }
    for (name, stage, cancel) in tests {
        let id = old.progress.generation + 1;
        let original = files(&old.path);
        let pointer = fs::read(&entry).unwrap();
        let next = freeze(&mut session, id, false);
        let mut receipt = next.clone();
        let mut restore = None;
        let root_perm = root.metadata().unwrap().permissions();
        let perm = fs::metadata(&entry).unwrap().permissions();
        if stage.is_none() {
            match name {
                "readonly" => {
                    fs::set_permissions(&entry, fs::Permissions::from_mode(0o444)).unwrap()
                }
                "receipt-number" => receipt.progress.generation = -1,
                "receipt-path" => receipt.path = old.path.clone(),
                "receipt-digest" => receipt.database_sha256[0] ^= 1,
                "duplicate" => receipt = old.clone(),
                "readonly-root" => {
                    fs::set_permissions(&root, fs::Permissions::from_mode(0o555)).unwrap()
                }
                "post-validation" | "directory-swap" | "pointer-swap" => (),
                _ => {
                    let file = match name {
                        "directory-link" => "assets",
                        "wal" => "project.db-wal",
                        "shm" => "project.db-shm",
                        "database" | "index" | "shared-db" => "project.db",
                        "scene" | "reference" | "link" => MAIN,
                        "revision" => "project.json",
                        "history" => HISTORY,
                        "manifest" => "assets/gaussian-1-0-0/manifest.json",
                        _ => "assets/gaussian-1-0-0/0.bin",
                    };
                    let path = next.path.join(file);
                    let saved = tmp.path().join("detached");
                    // Never open a shared block for writing, even in the damage fixture.
                    if path.exists() {
                        fs::rename(&path, &saved).unwrap();
                    }
                    match name {
                        "link" | "directory-link" => symlink(&saved, &path).unwrap(),
                        "missing-block" => (),
                        "shared-db" => fs::hard_link(&saved, &path).unwrap(),
                        "index" => {
                            fs::copy(&saved, &path).unwrap();
                            rusqlite::Connection::open(&path)
                                .unwrap()
                                .execute_batch("DELETE FROM generation_files")
                                .unwrap();
                        }
                        "reference" => {
                            let bytes = fs::read_to_string(&saved).unwrap();
                            let changed = bytes.replace("\"asset\":1", "\"asset\":999");
                            assert_ne!(bytes, changed);
                            // Rebind the inner checksums to reach actual reference validation.
                            use sha2::{Digest, Sha256};
                            let hash = Sha256::digest(changed.as_bytes());
                            fs::write(&path, changed).unwrap();
                            let db = next.path.join("project.db");
                            fs::copy(&db, tmp.path().join("original.db")).unwrap();
                            let conn = rusqlite::Connection::open(db).unwrap();
                            conn.execute("UPDATE scene_snapshot SET scene=?1", [&hash[..]])
                                .unwrap();
                            conn.execute(
                                "UPDATE generation_files SET sha256=?1 WHERE path=?2",
                                rusqlite::params![&hash[..], MAIN],
                            )
                            .unwrap();
                        }
                        "revision" => {
                            let mut json: serde_json::Value =
                                serde_json::from_slice(&fs::read(&saved).unwrap()).unwrap();
                            json["revision"] = (id - 1).into();
                            fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
                        }
                        _ => fs::write(&path, b"corrupt").unwrap(),
                    }
                    restore = Some((path, saved));
                }
            }
        }
        let mut hit = false;
        let mut temporary = PathBuf::new();
        let moved = tmp.path().join("moved");
        let result = session.publish_with(&receipt, |step, path| {
            if name == "post-validation" && step == Replace {
                fs::write(next.path.join("project.db-shm"), [])?;
            }
            if name == "directory-swap" && step == Replace {
                fs::rename(&next.path, &moved)?;
                fs::create_dir(&next.path)?;
            }
            if name == "pointer-swap" {
                if step == PointerSync {
                    temporary = path.to_owned();
                }
                if step == Replace {
                    fs::rename(&temporary, &moved)?;
                    fs::copy(&moved, &temporary)?;
                }
            }
            if stage != Some(step) {
                return Ok(());
            }
            let selected = match name {
                "leaf" => path.ends_with("gaussian-1-0-0"),
                "assets" => path.ends_with("assets"),
                "generation" => path == next.path,
                "generations" => path == next.path.parent().unwrap(),
                "parent" => path == next.path.parent().unwrap().parent().unwrap(),
                _ => true,
            };
            if !selected {
                return Ok(());
            }
            hit = true;
            Err(io::Error::from(match name {
                "cross-volume" => io::ErrorKind::CrossesDevices,
                "unsupported-directory-sync" | "unsupported-rename" => io::ErrorKind::Unsupported,
                "cancel" => io::ErrorKind::Interrupted,
                "rename" => io::ErrorKind::PermissionDenied,
                _ if cancel => io::ErrorKind::Interrupted,
                _ => io::ErrorKind::StorageFull,
            }))
        });
        if name == "readonly-root" {
            fs::set_permissions(&root, root_perm).unwrap();
        }
        if name == "directory-swap" {
            fs::remove_dir(&next.path).unwrap();
            fs::rename(&moved, &next.path).unwrap();
        }
        if name == "pointer-swap" {
            fs::remove_file(&moved).unwrap();
        }
        let error = result.unwrap_err();
        assert_eq!(hit, stage.is_some(), "{name}: {error}");
        assert!(!matches!(error, ProjectError::PublishedSyncFailed(_)));
        assert_eq!(fs::read(&entry).unwrap(), pointer);
        assert_eq!(files(&old.path), original);
        cold_check(&root, id - 1);
        if let Some((path, saved)) = restore {
            if path.symlink_metadata().is_ok() {
                fs::remove_file(&path).unwrap();
            }
            if saved.exists() {
                fs::rename(saved, path).unwrap();
            }
        }
        if name == "reference" {
            assert!(matches!(
                error,
                ProjectError::Invalid("scene asset version")
            ));
            fs::rename(tmp.path().join("original.db"), next.path.join("project.db")).unwrap();
        }
        if name == "readonly" {
            fs::set_permissions(&entry, perm).unwrap();
        }
        if name == "post-validation" {
            fs::remove_file(next.path.join("project.db-shm")).unwrap();
        }
        session.publish(&next).unwrap();
        assert_eq!(files(&old.path), original);
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().revision,
            id
        );
        println!(
            "REFUSED case={name} cancel={cancel} step={stage:?} error={error:?} pointer=unchanged old=unchanged cold={} retry={id}",
            id - 1
        );
        old = next;
    }
    let next = freeze(&mut session, old.progress.generation + 1, false);
    let before = files(&old.path);
    let error = session
        .publish_with(&next, |step, _| {
            if step == RootSync {
                Err(io::Error::other("injected fsync"))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert!(matches!(error, ProjectError::PublishedSyncFailed(_)));
    assert!(session.publish(&next).is_err() && session.start(1, |_| true).is_err());
    assert_eq!(files(&old.path), before);
    cold_check(&root, next.progress.generation);
    drop(session);
    assert_eq!(
        Project::open(&root).unwrap().metadata().revision,
        next.progress.generation
    );
    println!(
        "POST error={error:?} visible={} previous=unchanged retry=blocked",
        next.progress.generation
    );
}

#[test]
fn corrupt_entry_and_paths_never_fall_back() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("project.pensieve");
    let mut s = initial(&root);
    let g = freeze(&mut s, 1, true);
    let before = files(&root);
    assert!(
        s.publish_with(&g, |step, _| if step == PublishStep::Replace {
            Err(io::ErrorKind::Interrupted.into())
        } else {
            Ok(())
        })
        .is_err()
    );
    assert_eq!(before, files(&root));
    cold_check(&root, 0);
    s.publish(&g).unwrap();
    drop(s);
    let dir = g.path.parent().unwrap();
    let entry = root.join("project.json");
    let good = fs::read(&entry).unwrap();
    let rejected = || {
        assert!(Project::open(&root).is_err());
        assert!(Project::open_workspace_read_only(&root).is_err());
    };
    fs::remove_file(&entry).unwrap();
    rejected();
    fs::write(&entry, b"{").unwrap();
    rejected();
    let mut damaged: serde_json::Value = serde_json::from_slice(&good).unwrap();
    damaged["current"]["generation"] = 0.into();
    fs::write(&entry, serde_json::to_vec(&damaged).unwrap()).unwrap();
    rejected();
    fs::write(&entry, &good).unwrap();
    let outside = tmp.path().join("original");
    for p in [entry.as_path(), dir, &g.path, &g.path.join(MAIN)] {
        fs::rename(p, &outside).unwrap();
        symlink(&outside, p).unwrap();
        rejected();
        fs::remove_file(p).unwrap();
        fs::rename(&outside, p).unwrap();
    }
    let alias = tmp.path().join("alias");
    symlink(tmp.path(), &alias).unwrap();
    assert!(Project::open_read_only(alias.join("project.pensieve")).is_err());
    let read = Project::open_read_only(&root).unwrap();
    assert!(
        read.into_save_session(state(1).0, Workflow::default())
            .is_err()
    );
    cold_check(&root, 1);
}

#[test]
fn populated_flat_project_and_its_pinned_reader_survive_first_publish() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("full.pensieve");
    let (mut writer, doc, workflow, mut runs) = support::fixture(&root);
    let before = files(&root);
    let reader = Project::open_read_only(&root).unwrap();
    assert!(matches!(writer.rename("blocked"), Err(ProjectError::Busy)));
    let mut session = writer.into_save_session(doc.clone(), workflow).unwrap();
    session.rename("published").unwrap();
    runs[0].metrics[0].loss = 0.25;
    session.queue_run(runs[0].clone());
    session.edit().0.redo().unwrap();
    let id = session.start(2, |_| true).unwrap();
    let receipt = session.finish().unwrap();
    session.publish(&receipt).unwrap();
    let pointer: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("project.json")).unwrap()).unwrap();
    let legacy = receipt
        .path
        .parent()
        .unwrap()
        .join(pointer["previous"]["Legacy"].as_str().unwrap());
    assert_eq!(files(&legacy), before);
    for view in [reader, Project::open_read_only(&legacy).unwrap()] {
        let ws = view.load_scene().unwrap().unwrap();
        assert_eq!(ws.document.history(), doc.history());
        assert_ne!(ws.runs, runs);
    }
    drop(session);
    let (project, ws) = Project::open_workspace(&root).unwrap();
    let ws = ws.unwrap();
    assert_eq!(project.metadata().revision, id);
    assert_eq!(ws.runs, runs);
    assert_ne!(ws.document.history(), doc.history());
    assert_eq!(project.dataset_ids().unwrap(), ["photos"]);
    assert_eq!(project.gaussian_versions().unwrap().len(), 3);
    println!(
        "LEGACY revision={id} previous_files={} runs={} history=changed previous=unchanged",
        before.len(),
        ws.runs.len()
    );
}
