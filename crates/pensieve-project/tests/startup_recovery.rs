#![cfg(any(target_os = "macos", target_os = "linux"))]
#[allow(dead_code)]
#[path = "support/scene.rs"]
mod support;

use pensieve_editor::document::{Document, Scene};
use pensieve_project::{save_generation::*, *};
use pensieve_scene::{AssetId, AssetPoints};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::{MetadataExt, PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};
use support::*;

const BLOCK: &str = "assets/gaussian-7-0-1/0.bin";
const NEW: &str = "assets/gaussian-102-0-0/0.bin";
fn inventory(base: &Path) -> BTreeMap<PathBuf, (String, u64, u64, u32)> {
    let mut result = BTreeMap::new();
    let mut todo = vec![base.to_owned()];
    while let Some(p) = todo.pop() {
        let m = p.symlink_metadata().unwrap();
        let hash = if m.is_dir() {
            todo.extend(fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
            "dir".into()
        } else if m.is_symlink() {
            format!("link {:?}", fs::read_link(&p).unwrap())
        } else {
            sha(fs::read(&p).unwrap())
        };
        result.insert(p, (hash, m.ino(), m.nlink(), m.mode()));
    }
    result
}

// Only the previous workflow pins this checkpoint. No scene node,
// merge, or history command uses this asset identity.
fn checkpoint_only(w: &mut Workflow) -> AssetPoints {
    let points = AssetPoints::trained(AssetId(85), model(8), 2).unwrap();
    let r = w.retrain.as_mut().unwrap();
    r.baseline.version = points.version();
    r.lineage.baseline_sha256 = sha(serde_json::to_vec(&r.baseline).unwrap());
    points
}

fn create(n: i64) -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("work.pensieve");
    let (p, d, w, _) = unsaved_fixture(&root);
    let mut s = p.into_save_session(d, w.clone()).unwrap();
    for i in 1..=n {
        s.rename(&format!("version {i}")).unwrap();
        if i == 2 {
            // Deliberately not in the scene. Its bytes are still sealed.
            s.queue_asset(
                Arc::new(AssetPoints::fresh(AssetId(102), model(2)).unwrap()),
                AssetLineage::default(),
                2,
            )
            .unwrap();
        }
        if i == 3 {
            let points = checkpoint_only(s.edit().1);
            s.queue_asset(Arc::new(points), AssetLineage::default(), 4)
                .unwrap();
        }
        if i == 4 {
            *s.edit().1 = w.clone();
        }
        assert_eq!(s.start(1, |_| true).unwrap(), i);
        let g = s.finish().unwrap();
        s.publish(&g).unwrap();
    }
    (tmp, root)
}
fn container(root: &Path) -> PathBuf {
    root.with_extension("pensieve.generations")
}
fn generation(root: &Path, n: i64) -> PathBuf {
    container(root).join(format!("{n}.pensieve"))
}

fn session(root: &Path) -> SaveSession {
    let (p, ws) = Project::open_workspace(root).unwrap();
    let ws = ws.unwrap();
    p.into_save_session(ws.document, ws.workflow).unwrap()
}

fn child(root: &Path, mode: &str, code: i32) {
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cold_process", "--nocapture", "--test-threads=1"])
        .env("PENSIEVE_173_ROOT", root)
        .env("PENSIEVE_173_MODE", mode)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(code));
}

fn check_contents(p: &Project, ws: Workspace) {
    let tmp = tempfile::tempdir().unwrap();
    let (mut reference, mut expected, mut workflow, runs) =
        unsaved_fixture(&tmp.path().join("ref.pensieve"));
    assert_eq!(ws.runs, runs);
    for r in &runs {
        assert_eq!(&p.run(&r.config.run_id).unwrap(), r);
    }
    assert_eq!(p.dataset_ids().unwrap(), ["photos"]);
    let mut protected = std::collections::BTreeSet::from([SOURCE, ANCESTOR, MERGED]);
    if p.metadata().revision == 3 {
        let points = checkpoint_only(&mut workflow);
        assert!(!ws.document.references().contains_key(&points.version()));
        assert_eq!(ws.lineage_pins[&points.version()], 1);
        protected.insert(points.version());
        reference
            .save_gaussian_asset(&points, Default::default(), 4)
            .unwrap();
    }
    assert_eq!(ws.workflow, workflow);
    assert_eq!(ws.protected, protected);
    let checkpoint = ws.workflow.retrain.unwrap().baseline;
    assert_eq!(checkpoint.checkpoint_sha256, sha(b"checkpoint"));
    for v in protected {
        let actual = p.gaussian_asset(v).unwrap();
        let original = reference.gaussian_asset(v).unwrap();
        assert_eq!(actual.index, original.index);
        assert!(
            original
                .points
                .history()
                .last()
                .unwrap()
                .matches(&actual.points)
        );
    }
    let mut d = ws.document;
    assert_eq!(d.references()[&SOURCE].instances, 4);
    assert_eq!(d.references()[&MERGED].history, 2);
    for action in 0..8 {
        for doc in [&mut d, &mut expected] {
            match action {
                0 => (),
                1 | 4 => assert!(doc.undo().unwrap()),
                2 | 5 | 6 => assert!(doc.redo().unwrap()),
                3 => doc.checkout(0, 18).unwrap(),
                _ => doc.checkout(1, 20).unwrap(),
            }
        }
        assert_eq!(d.live().scene(), expected.live().scene());
        assert_eq!(d.history(), expected.history());
        assert_eq!(d.references(), expected.references());
        if action == 5 {
            assert_eq!(d.live().merge_map(MERGED).unwrap().count(), 16);
        }
    }
}

#[test]
fn cold_process() {
    let Some(root) = std::env::var_os("PENSIEVE_173_ROOT") else {
        return;
    };
    let root = Path::new(&root);
    let mode = std::env::var("PENSIEVE_173_MODE").unwrap();
    match mode.as_str() {
        "writing" | "pointer" => {
            let mut s = session(root);
            let writing = mode == "writing";
            s.start(1, move |_| {
                if writing {
                    std::process::exit(73)
                } else {
                    true
                }
            })
            .unwrap();
            let g = s.finish().unwrap();
            s.publish_with(&g, |step, _| {
                if step == PublishStep::PointerSync {
                    std::process::exit(73)
                } else {
                    Ok(())
                }
            })
            .unwrap();
            panic!("missed interruption");
        }
        "gc" => {
            for (path, id) in [(root.to_owned(), 4), (generation(root, 3), 3)] {
                let (p, ws) = Project::open_workspace_read_only(path).unwrap();
                assert_eq!(p.metadata().revision, id);
                check_contents(&p, ws.unwrap());
            }
            println!(
                "cold verified current=4 previous=3 undo redo merge checkout runs=2 checkpoint=ok"
            );
        }
        _ => {
            let (p, ws) = Project::open_workspace(root).unwrap();
            assert_eq!(p.metadata().revision, 1);
            check_contents(&p, ws.unwrap());
            assert_eq!(p.gaussian_versions().unwrap().len(), 3);
            drop(p);
            let mut s = session(root);
            s.rename("resumed").unwrap();
            let next = s.start(2, |_| true).unwrap();
            assert_eq!(next, 4);
            let g = s.finish().unwrap();
            s.publish(&g).unwrap();
            drop(s);
            let p = Project::open_read_only(root).unwrap();
            assert_eq!(p.metadata().name, "resumed");
            check_contents(&p, p.load_scene().unwrap().unwrap());
            println!("cold pid={} rollback=1 saved={next}", std::process::id());
        }
    }
}

fn refuse(root: &Path) {
    let before = inventory(root.parent().unwrap());
    assert!(Project::collect_garbage(root).is_err());
    assert_eq!(inventory(root.parent().unwrap()), before);
}
fn fallback(root: &Path) -> Box<Fallback> {
    let before = inventory(root.parent().unwrap());
    assert!(Project::open(root).is_err());
    assert!(Project::open_read_only(root).is_err());
    let status = Project::startup(root).unwrap();
    let Startup::Fallback(f) = status else {
        panic!("{status:?}")
    };
    refuse(root);
    assert_eq!(inventory(root.parent().unwrap()), before);
    f
}

#[test]
fn recovery_matrix() {
    for file in ["project.json", "project.db", NEW, BLOCK, MAIN, HISTORY] {
        for fault in ["corrupt", "truncate", "remove"] {
            let (_tmp, root) = create(2);
            let mut s = session(&root);
            s.rename("never published").unwrap();
            assert_eq!(s.start(1, |_| true).unwrap(), 3);
            s.finish().unwrap();
            drop(s);
            fs::create_dir(generation(&root, 999)).unwrap();
            let path = if file == "project.json" {
                root.join(file)
            } else {
                generation(&root, 2).join(file)
            };
            let mut original = fs::read(&path).unwrap();
            fs::remove_file(&path).unwrap(); // detach shared blocks before damage
            if fault != "remove" {
                if fault == "truncate" {
                    original.truncate(9);
                } else {
                    original[0] ^= 1;
                }
                fs::write(&path, original).unwrap();
            }
            let f = fallback(&root);
            assert!(f.reason.contains(file), "{}", f.reason);
            assert_eq!(
                f.candidate,
                *Project::open_read_only(generation(&root, 1))
                    .unwrap()
                    .metadata()
            );
            assert_eq!(f.path, generation(&root, 1).canonicalize().unwrap());
            println!(
                "fault={fault} file={file} reason={} candidate={:?} changes=0",
                f.reason, f.candidate
            );
            f.apply().unwrap();
            assert!(f.apply().is_err());
            child(&root, "resume", 0);
        }
    }
}

fn readonly(root: &Path) {
    let before = inventory(root.parent().unwrap());
    let status = Project::startup(root).unwrap();
    assert!(matches!(status, Startup::ReadOnly(_)), "{status:?}");
    assert!(Project::open_workspace(root).is_err());
    assert!(Project::open_workspace_read_only(root).is_err());
    refuse(root);
    assert_eq!(inventory(root.parent().unwrap()), before);
    println!(
        "readonly={status:?} files_and_directories={} changes=0",
        before.len()
    );
}

#[test]
fn negative_damage_and_stale_choice() {
    for fault in [
        "both",
        "shared",
        "previous",
        "entry",
        "stale",
        "candidate",
        "wal",
    ] {
        let (_tmp, root) = create(2);
        child(&root, "writing", 73);
        let old = generation(&root, 1);
        let new = generation(&root, 2);
        match fault {
            "both" => {
                fs::remove_file(old.join(MAIN)).unwrap();
                fs::remove_file(new.join(HISTORY)).unwrap();
            }
            "shared" => {
                assert_eq!(
                    old.join(BLOCK).metadata().unwrap().ino(),
                    new.join(BLOCK).metadata().unwrap().ino()
                );
                fs::write(old.join(BLOCK), "shared damage").unwrap();
            }
            "entry" => {
                fs::remove_file(root.join("project.json")).unwrap();
                fs::remove_file(old.join("project.db")).unwrap();
            }
            "previous" => {
                fs::remove_file(old.join("project.db")).unwrap();
                assert!(Project::open(&root).unwrap().previous_error().is_some());
                assert!(matches!(
                    Project::startup(&root).unwrap(),
                    Startup::Ready {
                        previous_error: Some(_),
                        interrupted: Err(_),
                        ..
                    }
                ));
                refuse(&root);
                continue;
            }
            "wal" => {
                for dir in [&old, &new] {
                    let path = dir.join("project.db");
                    let mut bytes = fs::read(&path).unwrap();
                    bytes[18..20].copy_from_slice(&[2, 2]);
                    fs::write(path, bytes).unwrap();
                }
            }
            _ => {
                fs::write(new.join(MAIN), "{").unwrap();
                let choice = fallback(&root);
                if fault == "stale" {
                    fs::write(new.join(MAIN), "changed").unwrap();
                } else {
                    fs::remove_file(old.join(HISTORY)).unwrap();
                }
                let before = inventory(root.parent().unwrap());
                assert!(choice.apply().is_err());
                assert_eq!(before, inventory(root.parent().unwrap()));
                continue;
            }
        }
        readonly(&root);
    }
    let (_tmp, root) = create(2);
    fs::remove_file(generation(&root, 2).join("project.db")).unwrap();
    fallback(&root).apply().unwrap();
    fs::remove_file(generation(&root, 1).join(HISTORY)).unwrap();
    readonly(&root);
}

#[test]
fn first_publish_legacy() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("empty.pensieve");
    let mut s = Project::create(&root, "empty", "before")
        .unwrap()
        .into_save_session(
            Document::new(Scene::default(), []).unwrap(),
            Workflow::default(),
        )
        .unwrap();
    s.start(1, |_| true).unwrap();
    let g = s.finish().unwrap();
    s.publish(&g).unwrap();
    drop(s);
    fs::remove_file(root.join("project.json")).unwrap();
    let f = fallback(&root);
    assert_eq!(f.candidate.name, "before");
    f.apply().unwrap();
    let (p, ws) = Project::open_workspace(&root).unwrap();
    assert!(ws.is_none());
    let mut s = p
        .into_save_session(
            Document::new(Scene::default(), []).unwrap(),
            Workflow::default(),
        )
        .unwrap();
    assert_eq!(s.start(1, |_| true).unwrap(), 2);
    let g = s.finish().unwrap();
    s.publish(&g).unwrap();
    drop(s);
    assert_eq!(Project::open(root).unwrap().metadata().revision, 2);
}

fn loose(root: &Path) -> PathBuf {
    let path = root.join("assets/gaussian-7-0-1/3.bin");
    let mut bytes = fs::read(root.join(BLOCK)).unwrap();
    bytes[12..20].copy_from_slice(&9u64.to_le_bytes());
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn reachability_and_retry() {
    let (_tmp, root) = create(4);
    child(&root, "writing", 73);
    child(&root, "pointer", 73);
    let orphan = loose(&root);
    let before = inventory(root.parent().unwrap());
    let Startup::Ready {
        current,
        previous: Some(old),
        previous_error: None,
        interrupted: Ok(paths),
    } = Project::startup(&root).unwrap()
    else {
        panic!("not ready")
    };
    assert_eq!((current.revision, old.revision, paths.len()), (4, 3, 4));
    assert_eq!(inventory(root.parent().unwrap()), before);
    let inode = generation(&root, 3).join(BLOCK).metadata().unwrap().ino();
    assert_eq!(
        generation(&root, 4).join(BLOCK).metadata().unwrap().ino(),
        inode
    );
    let result = Project::collect_garbage(&root).unwrap();
    assert_eq!(
        result,
        Collection {
            generations: 3,
            stages: 3,
            pointers: 1,
            loose_blocks: 1,
            retained_blocks: 20,
            protected_versions: 4
        }
    );
    assert!(!orphan.exists() && paths.iter().all(|p| !p.exists()));
    for i in 1..=5 {
        assert_eq!(generation(&root, i).exists(), i >= 3);
        if i >= 3 {
            assert_eq!(
                generation(&root, i).join(BLOCK).metadata().unwrap().ino(),
                inode
            );
            Project::open_read_only(generation(&root, i))
                .unwrap()
                .gaussian_asset(MERGED)
                .unwrap();
        }
    }
    let after = inventory(root.parent().unwrap());
    let retry = Project::collect_garbage(&root).unwrap();
    assert_eq!(
        retry,
        Collection {
            retained_blocks: 20,
            protected_versions: 4,
            ..Default::default()
        }
    );
    child(&root, "gc", 0);
    assert_eq!(inventory(root.parent().unwrap()), after);
    println!(
        "1->2->3->4 {result:?} objects_before={} after={} frozen_unpublished=5 kept retry_changes=0",
        before.len(),
        after.len()
    );
}

#[test]
fn negative_collection() {
    let (tmp, root) = create(4);
    child(&root, "writing", 73);
    let dir = container(&root);
    let orphan = loose(&root);
    let bad = dir.join(".writing-fake");
    fs::create_dir(&bad).unwrap();
    refuse(&root);
    fs::remove_dir(&bad).unwrap();
    for name in [
        "00.pensieve",
        "9.pensieve",
        "legacy-fake.pensieve",
        "1.PENSIEVE.invalid",
    ] {
        let fake = dir.join(name);
        fs::create_dir(&fake).unwrap();
        refuse(&root);
        fs::remove_dir(fake).unwrap();
    }
    let fake = root.join(".pointer-fake");
    fs::copy(root.join("project.json"), &fake).unwrap();
    refuse(&root);
    fs::remove_file(fake).unwrap();
    let extra = tmp.path().join("extra");
    fs::create_dir(&extra).unwrap();
    let link = dir.join("foreign");
    symlink(&extra, &link).unwrap();
    refuse(&root);
    fs::remove_file(link).unwrap();
    let alias = tmp.path().join("alias.pensieve");
    symlink(&root, &alias).unwrap();
    refuse(&alias);
    fs::remove_file(alias).unwrap();
    refuse(&extra.join("../work.pensieve"));
    let hard = extra.join("unowned");
    fs::hard_link(&orphan, &hard).unwrap();
    refuse(&root);
    fs::remove_file(hard).unwrap();
    for path in [&root, &dir, &orphan, &root.join("project.json")] {
        let old = path.metadata().unwrap().permissions();
        fs::set_permissions(path, fs::Permissions::from_mode(0o555)).unwrap();
        refuse(&root);
        fs::set_permissions(path, old).unwrap();
    }
    let reader = Project::open_read_only(generation(&root, 1)).unwrap();
    refuse(&root);
    check_contents(&reader, reader.load_scene().unwrap().unwrap());
    drop(reader);
    let writer = session(&root);
    refuse(&root);
    drop(writer);
    let old = generation(&root, 2).join(MAIN);
    let bytes = fs::read(&old).unwrap();
    fs::write(&old, b"bad").unwrap();
    refuse(&root);
    fs::write(&old, bytes).unwrap();
    assert!(orphan.exists());
    assert_eq!(Project::collect_garbage(&root).unwrap().loose_blocks, 1);
    println!(
        "negative collection refused forged stages, targets, aliases, links, traversal, permissions, reader, writer and damaged retirement before deletion"
    );
}

#[test]
fn pinned_logical_reader_and_busy_writer() {
    let (_tmp, root) = create(1);
    let reader = Project::open_read_only(&root).unwrap();
    let mut s = session(&root);
    for _ in 2..=4 {
        s.start(1, |_| true).unwrap();
        let g = s.finish().unwrap();
        s.publish(&g).unwrap();
    }
    drop(s);
    refuse(&root);
    check_contents(&reader, reader.load_scene().unwrap().unwrap());
    drop(reader);
    assert_eq!(Project::collect_garbage(&root).unwrap().generations, 3);
}

#[test]
fn protocol_one_and_missing_evidence() {
    use sha2::{Digest, Sha256};
    let (_tmp, root) = create(2);
    let path = root.join("project.json");
    let v2 = fs::read_to_string(&path).unwrap();
    let (fields, _) = v2.split_once(",\"recovery\":").unwrap();
    let fields = fields.replace("\"publication\":2", "\"publication\":1");
    let (_, targets) = fields.split_once("\"current\":").unwrap();
    let payload = format!("[1,\"case\",{}]", targets.replace("\"previous\":", ""));
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let v1 = format!(
        "{fields},\"checksum\":{}}}",
        serde_json::to_string(&digest).unwrap()
    );
    fs::remove_file(root.join(".pensieve-confirmed")).unwrap();
    fs::write(&path, &v1).unwrap();
    assert_eq!(
        Project::open_read_only(&root).unwrap().metadata().revision,
        2
    );
    fs::remove_file(&path).unwrap();
    readonly(&root);
    fs::write(&path, v1).unwrap();
    fs::remove_file(generation(&root, 2).join("project.db")).unwrap();
    fallback(&root).apply().unwrap();
    assert_eq!(Project::open(&root).unwrap().metadata().revision, 1);
}

#[test]
fn negative_active_freeze_and_pointer() {
    let (_tmp, root) = create(2);
    let (signal, started) = std::sync::mpsc::channel();
    let (resume, wait) = std::sync::mpsc::channel();
    let mut s = session(&root);
    s.start(1, move |progress| {
        if progress.completed_units == 1 {
            signal.send(()).unwrap();
            wait.recv().unwrap();
        }
        true
    })
    .unwrap();
    started.recv().unwrap();
    refuse(&root);
    assert!(matches!(
        Project::startup(&root).unwrap(),
        Startup::Ready {
            interrupted: Err(ProjectError::Busy),
            ..
        }
    ));
    resume.send(()).unwrap();
    let g = s.finish().unwrap();
    s.publish_with(&g, |step, _| {
        if step == PublishStep::PointerSync {
            refuse(&root);
        }
        Ok(())
    })
    .unwrap();
    drop(s);
    assert_eq!(Project::open(&root).unwrap().metadata().revision, 3);
}

#[test]
fn negative_unpublished_proof_and_forged_cache() {
    let (_tmp, root) = create(2);
    let mut s = session(&root);
    s.start(1, |_| true).unwrap();
    let g = s.finish().unwrap();
    let mut uncommitted = vec![];
    assert!(
        s.publish_with(&g, |step, path| {
            if step == PublishStep::PointerSync {
                uncommitted = fs::read(path)?;
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            Ok(())
        })
        .is_err()
    );
    drop(s);
    let proof = root.join(".pensieve-confirmed");
    let bytes = fs::read(&proof).unwrap();
    fs::remove_file(root.join("project.json")).unwrap();
    fs::write(&proof, uncommitted).unwrap();
    readonly(&root);
    fs::write(&proof, bytes).unwrap();
    let choice = fallback(&root);
    assert_eq!(choice.candidate.revision, 1);
    fs::write(generation(&root, 1).join("project.db-shm"), []).unwrap();
    readonly(&root);
    assert!(choice.apply().is_err());
}
