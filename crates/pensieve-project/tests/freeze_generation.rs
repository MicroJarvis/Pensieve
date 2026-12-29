//! All timing assertions use rendezvous, including with a single test thread.
#![cfg(unix)]
#[allow(dead_code)]
#[path = "support/scene.rs"]
mod support;
use pensieve_editor::{ModifierAdjustment, ModifierId, document::*};
use pensieve_engine::PackedGaussians;
use pensieve_project::{save_generation::*, *};
use pensieve_scene::{AssetPoints, PointAttributes, PointVersion, StablePointId};
use rusqlite::{Connection, OpenFlags};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, mpsc},
};
use support::*;

fn files(path: &Path) -> BTreeMap<String, String> {
    let mut pending = vec![path.to_owned()];
    let mut files = BTreeMap::new();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let f = entry.path();
            if f.is_dir() {
                pending.push(f);
                continue;
            }
            assert!(entry.file_type().unwrap().is_file());
            let key = f.strip_prefix(path).unwrap().to_str().unwrap().to_owned();
            assert!(
                !["-wal", "-shm", "-journal"]
                    .iter()
                    .any(|s| key.ends_with(s))
            );
            files.insert(key, sha(fs::read(f).unwrap()));
        }
    }
    files
}

fn isolated(source: &Path, dest: &Path) {
    for name in files(source).keys() {
        let to = dest.join(name);
        fs::create_dir_all(to.parent().unwrap()).unwrap();
        fs::copy(source.join(name), &to).unwrap();
        assert_ne!(
            to.metadata().unwrap().ino(),
            source.join(name).metadata().unwrap().ino()
        );
    }
    assert_eq!(files(source), files(dest));
}

fn read_only(path: &Path) -> Connection {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap()
}

fn fingerprint(d: &Document, w: &Workflow, runs: &[Run]) -> String {
    let mut bytes = serde_json::to_vec(&(d.root(), d.live().scene(), d.history(), w)).unwrap();
    bytes.extend(format!("{runs:?}").bytes());
    for v in d.references().keys() {
        bytes.extend(format!("{:?}", d.points(*v).unwrap().history().last().unwrap()).bytes());
    }
    sha(bytes)
}

#[test]
fn cold_generation_probe() {
    let Some(dir) = std::env::var_os("PENSIEVE_171_COPY") else {
        return;
    };
    let root = PathBuf::from(dir);
    let before = files(&root);
    let receipt = serde_json::from_str(&std::env::var("PENSIEVE_171_DB").unwrap()).unwrap();
    let ws = verify(&root, receipt).unwrap();
    let expected = std::env::var("PENSIEVE_171_CONTENT").unwrap();
    assert_eq!(fingerprint(&ws.document, &ws.workflow, &ws.runs), expected);
    let conn = read_only(&root.join("project.db"));
    let check: String = conn
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .unwrap();
    assert_eq!(check, "ok");
    let mut actual = before.clone();
    actual.remove("project.db");
    let indexed = conn
        .prepare("SELECT path,lower(hex(sha256)) FROM generation_files")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<BTreeMap<String, String>>>()
        .unwrap();
    assert_eq!(indexed, actual);
    assert_eq!(before, files(&root));
    println!(
        "COLD pid={} readonly integrity={check} sidecars=0 protected={} runs={} files={} blocks={} scene={} history={} content={expected} mismatch=0",
        std::process::id(),
        ws.protected.len(),
        ws.runs.len(),
        actual.len(),
        actual
            .keys()
            .filter(|s| s.starts_with("assets/") && s.ends_with(".bin"))
            .count(),
        actual[MAIN],
        actual[HISTORY]
    );
}

fn compare(g: &Generation, d: &Document, w: &Workflow, runs: &[Run], dataset: &Dataset) {
    let (p, workspace) = Project::open_workspace(&g.path).unwrap();
    let ws = workspace.unwrap();
    assert_eq!(p.metadata().revision, g.progress.generation);
    assert_eq!(ws.document.root(), d.root());
    assert_eq!(ws.document.live().scene(), d.live().scene());
    assert_eq!(ws.document.history(), d.history());
    assert_eq!(ws.document.references(), d.references());
    for v in d.references().keys() {
        assert!(
            d.points(*v)
                .unwrap()
                .history()
                .last()
                .unwrap()
                .matches(ws.document.points(*v).unwrap())
        );
    }
    assert_eq!(&ws.workflow, w);
    assert_eq!(ws.runs, runs);
    assert_eq!(&p.dataset("photos").unwrap(), dataset);
    println!(
        "COMPARE id={} root=current=history=references=points=workflow=runs=dataset=match loss={} dataset_sha={}",
        p.metadata().revision,
        runs[0].metrics[0].loss,
        sha(serde_json::to_vec(dataset.index()).unwrap())
    );
}

fn closed(_root: &Path) {
    #[cfg(target_os = "macos")]
    {
        let result = Command::new("/usr/sbin/lsof")
            .args(["-nP", "-p", &std::process::id().to_string(), "-Fn"])
            .output()
            .unwrap();
        assert!(result.status.success());
        let files = String::from_utf8_lossy(&result.stdout);
        assert!(files.contains("freeze_generation"));
        assert!(!files.contains(_root.canonicalize().unwrap().to_str().unwrap()));
        println!("LSOF fixture_descriptors=0");
    }
}

fn cold(g: &Generation, expected: &str) {
    let tmp = tempfile::tempdir().unwrap();
    let copy = tmp.path().join("copy.pensieve");
    isolated(&g.path, &copy);
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "cold_generation_probe",
            "--nocapture",
            "--test-threads=1",
        ])
        .current_dir(tmp.path())
        .env("PENSIEVE_171_COPY", &copy)
        .env(
            "PENSIEVE_171_DB",
            serde_json::to_string(&g.database_sha256).unwrap(),
        )
        .env("PENSIEVE_171_CONTENT", expected)
        .status()
        .unwrap();
    assert!(status.success());
}

fn state(label: &str, s: &SaveSession, root: &Path, generation: i64) {
    let h = s.document().history();
    println!(
        "{label} id={generation} rev={} dirty={} assets={:?} runs={} branch={} tips={:?} cursor={} published={}",
        s.revision(),
        s.is_dirty(),
        dirty(s),
        s.dirty_runs().count(),
        h.branch,
        h.tips,
        h.cursor,
        sha(serde_json::to_vec(&files(root)).unwrap())
    );
}

fn dirty(s: &SaveSession) -> Vec<(u64, Vec<usize>)> {
    s.dirty_assets()
        .map(|a| (a.version.data, a.dirty_chunks.clone()))
        .collect()
}

fn copy_points(d: &Document, v: PointVersion) -> AssetPoints {
    AssetPoints::restore(d.points(v).unwrap().snapshot_at(v).unwrap()).unwrap()
}

// #170 keeps point versions immutable. Bind a new instance to each live
// Gaussian revision while preserving all original branch edges and their inputs.
fn update(s: &mut SaveSession, prior: PointVersion, second: bool) -> PointVersion {
    let mut p = copy_points(s.document(), prior);
    let params = p.parameters();
    let mut opacity = params.opacity_logits().to_vec();
    opacity[0] = if second { 0.12 } else { 0.65 };
    let packed = PackedGaussians::from_parts(
        params.len(),
        params.sh_count(),
        params.transforms().to_vec(),
        params.sh().to_vec(),
        opacity,
    )
    .unwrap();
    p.replace_parameters(prior, packed).unwrap();
    if second {
        p.set_attributes(
            p.point_at(p.version(), 4).unwrap(),
            PointAttributes {
                local: 171,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let version = p.version();
    let points = Arc::new(p);
    s.queue_asset(
        points.clone(),
        AssetLineage {
            parent_version: Some(prior),
            sources: vec![],
        },
        3,
    )
    .unwrap();
    let (d, _) = s.edit();
    let mut root = d.root().clone();
    root.nodes.retain(|n| n.id != 88);
    let mut instance = Instance::new(version);
    if second {
        root.nodes[0].local.translation[0] = 9.;
        instance.tint = [10, 20, 30];
        instance.opacity = 93;
    }
    root.nodes.push(Node::new(
        88,
        None,
        "Mutable source",
        Kind::Instance(instance),
    ));
    *d = Document::restore(
        root,
        d.history().clone(),
        [
            Arc::new(copy_points(d, SOURCE)),
            Arc::new(copy_points(d, MERGED)),
            points,
        ],
    )
    .unwrap();
    version
}

fn gate(s: &mut SaveSession, two: bool) -> (i64, mpsc::Receiver<Progress>, mpsc::SyncSender<()>) {
    let (sent, recv) = mpsc::sync_channel(0);
    let (resume, wait) = mpsc::sync_channel(0);
    let mut next = 0;
    let foreground = std::thread::current().id();
    let generation = s
        .start(1, move |p| {
            assert_ne!(std::thread::current().id(), foreground);
            if (two && next == 0 && p.linked_blocks > 0)
                || (next == usize::from(two) && p.new_blocks > 0)
            {
                next += 1;
                return sent.send(p).is_ok() && wait.recv().is_ok();
            }
            true
        })
        .unwrap();
    (generation, recv, resume)
}

fn check_blocks(base: &Path, g: &Generation, count: usize) {
    let old = files(base);
    let mut linked = 0;
    let mut new = 0;
    let mut bytes = 0;
    for (name, hash) in files(&g.path) {
        if !name.starts_with("assets/") || !name.ends_with(".bin") {
            continue;
        }
        let info = g.path.join(&name).metadata().unwrap();
        if let Some(before) = old.get(&name) {
            assert_eq!(before, &hash);
            assert_eq!(base.join(&name).metadata().unwrap().ino(), info.ino());
            linked += 1;
        } else {
            new += 1;
            bytes += info.len() as usize;
        }
    }
    let p = g.progress;
    assert_eq!(
        (linked, new, bytes),
        (p.linked_blocks, p.new_blocks, p.new_block_bytes)
    );
    assert_eq!(count, new);
    println!(
        "DISK {p:?} db={} inventory={}",
        sha(fs::read(g.path.join("project.db")).unwrap()),
        sha(serde_json::to_vec(&files(&g.path)).unwrap())
    );
}

#[test]
fn frozen_wal_edits_and_next_generation() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("work.pensieve");
    let (p, d, w, mut runs) = fixture(&path);
    let dataset = p.dataset("photos").unwrap();
    fs::remove_file(tmp.path().join("one.png")).unwrap();
    fs::write(path.join("training/non-record.log"), b"ignored extension").unwrap();
    let before = files(&path);
    let mut s = p.into_save_session(d, w).unwrap();
    let live = s.live_database();
    let writer_probe = read_only(&live);
    let query = || {
        writer_probe
            .query_row("SELECT name FROM project", [], |r| r.get::<_, String>(0))
            .unwrap()
    };
    let main = sha(fs::read(&live).unwrap());
    s.rename("frozen").unwrap();
    let v = update(&mut s, SOURCE, false);
    runs[0].metrics[0].loss = 0.33;
    s.queue_run(runs[0].clone());
    let frozen = (s.document().clone(), s.workflow().clone(), runs.clone());
    let reference = fingerprint(s.document(), s.workflow(), &runs);
    let rev = s.revision();
    let (n, recv, resume) = gate(&mut s, true);
    state("FREEZE", &s, &path, n);
    assert_eq!(dirty(&s), [(3, vec![0])]);
    let first = recv.recv().unwrap();
    assert_eq!(first.new_blocks, 0);
    println!("PROGRESS before_backup={first:?}");
    assert!(matches!(s.start(1, |_| true), Err(ProjectError::Busy)));
    assert!(matches!(Project::open(&path), Err(ProjectError::Busy)));
    println!("BUSY concurrent_start=refused concurrent_open=refused");
    let wal = live.with_extension("db-wal");
    let wal_before = wal.metadata().unwrap().len();
    assert!(wal_before > 32);
    assert_eq!(query(), "frozen");
    s.rename("later").unwrap();
    s.rename("next").unwrap();
    assert_eq!(query(), "next");
    let wal_after = wal.metadata().unwrap().len();
    assert!(wal_after > wal_before);
    assert_eq!(main, sha(fs::read(&live).unwrap()));
    println!("WAL pinned=frozen live=next bytes={wal_before}->{wal_after} unchanged_main={main}");
    resume.send(()).unwrap();
    let progress = recv.recv().unwrap();
    assert_eq!(progress.new_blocks, 1);
    println!("PROGRESS after_dirty={progress:?}");
    let v2 = update(&mut s, v, true);
    let (d, w) = s.edit();
    w.stage = Stage::Animate;
    d.select(8, [StablePointId(3)].into()).unwrap();
    d.modify(ModifierAdjustment::Remove {
        target: d.target(8).unwrap(),
        modifier: ModifierId(8),
        merge_key: None,
    })
    .unwrap();
    assert!(d.undo().unwrap() && d.redo().unwrap());
    assert_eq!(d.history().tips.len(), 3);
    runs[0].metrics[0].loss = 0.22;
    s.queue_run(runs[0].clone());
    assert_eq!(dirty(&s), [(3, vec![0]), (5, vec![0, 1])]);
    let next = fingerprint(s.document(), s.workflow(), &runs);
    assert_ne!(next, reference);
    assert!(!s.is_finished());
    state("EDIT_BEFORE_RELEASE", &s, &path, n);
    resume.send(()).unwrap();
    let g = s.finish().unwrap();
    state("COMPLETE", &s, &path, n);
    assert_eq!(g.revision, rev);
    assert!(s.is_dirty());
    assert_eq!(dirty(&s), [(5, vec![0, 1])]);
    assert_eq!(s.dirty_runs().next(), Some(&runs[0]));
    assert_eq!(Project::open(&g.path).unwrap().metadata().name, "frozen");
    assert!(!g.path.join("training/non-record.log").exists());
    compare(&g, &frozen.0, &frozen.1, &frozen.2, &dataset);
    check_blocks(&path, &g, 1);
    cold(&g, &reference);
    let old = files(&g.path);
    let n2 = s.start(3, |_| true).unwrap();
    assert_eq!(n2, n + 1);
    let g2 = s.finish().unwrap();
    state("NEXT", &s, &path, n2);
    assert!(!s.is_dirty() && dirty(&s).is_empty() && s.dirty_runs().next().is_none());
    compare(&g2, s.document(), s.workflow(), &runs, &dataset);
    check_blocks(&g.path, &g2, 2);
    cold(&g2, &next);
    let project = Project::open(&g2.path).unwrap();
    assert_eq!(project.metadata().name, "next");
    assert_eq!(
        project.gaussian_asset(v2).unwrap().points.attributes()[4].local,
        171
    );
    assert_eq!(files(&g.path), old);
    assert_eq!(before, files(&path));
    assert_eq!(query(), "next");
    drop(project);
    drop(writer_probe);
    drop(s);
    assert!(!live.exists());
    closed(tmp.path());
    assert!(
        Project::open(&path)
            .unwrap()
            .load_scene()
            .unwrap()
            .is_some()
    );
}

#[test]
fn cancellation_and_write_failure_leave_retryable_frontend() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("work.pensieve");
    let (p, d, w, runs) = fixture(&path);
    let old = files(&path);
    let mut s = p.into_save_session(d, w).unwrap();
    assert!(s.start(0, |_| true).is_err());
    let dir = path.with_extension("pensieve.generations");
    let mut prior = SOURCE;
    let mut last = 1;
    for cancel in [true, false] {
        prior = update(&mut s, prior, !cancel);
        let snapshot = fingerprint(s.document(), s.workflow(), &runs);
        let pending = dirty(&s);
        let (id, recv, resume) = gate(&mut s, false);
        assert!(id > last);
        let p = recv.recv().unwrap();
        assert_eq!(p.new_blocks, 1);
        if cancel {
            s.cancel();
        } else {
            // Force create_new to fail in the private stage, never touch a linked file.
            let stage = fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .find(|p| {
                    p.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with(".writing-")
                })
                .unwrap();
            fs::create_dir(stage.join("snapshot.pensieve").join(MAIN)).unwrap();
        }
        resume.send(()).unwrap();
        let error = s.finish().unwrap_err();
        println!("REFUSED {p:?} cancel={cancel} error={error} pending={pending:?}");
        if cancel {
            assert!(matches!(error, ProjectError::Invalid("save cancelled")));
        } else {
            assert!(
                matches!(error,ProjectError::Io(ref e) if e.kind()==std::io::ErrorKind::AlreadyExists)
            );
        }
        assert_eq!(files(&path), old);
        assert!(s.is_dirty());
        assert_eq!(dirty(&s), pending);
        assert_eq!(fingerprint(s.document(), s.workflow(), &runs), snapshot);
        assert!(!dir.join(format!("{id}.pensieve")).exists());
        assert!(!fs::read_dir(&dir).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".writing-")
        }));
        last = s.start(2, |_| true).unwrap();
        assert!(last > id);
        let g = s.finish().unwrap();
        let restored = verify(&g.path, g.database_sha256).unwrap();
        assert_eq!(
            fingerprint(&restored.document, &restored.workflow, &restored.runs),
            snapshot
        );
        assert!(!s.is_dirty());
        println!("RETRY id={last} clean=true content={snapshot} stage_leaks=0");
    }
    drop(s);
    assert_eq!(files(&path), old);
    let (p, ws) = Project::open_workspace(&path).unwrap();
    let ws = ws.unwrap();
    let mut again = p.into_save_session(ws.document, ws.workflow).unwrap();
    assert!(again.start(1, |_| true).unwrap() > last);
    again.finish().unwrap();
    drop(again);
    closed(tmp.path());
}

#[test]
fn reject_damaged_copies_and_index_disagreement() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("work.pensieve");
    let (p, d, w, _) = fixture(&path);
    let mut s = p.into_save_session(d, w).unwrap();
    update(&mut s, SOURCE, false);
    s.start(2, |_| true).unwrap();
    let g = s.finish().unwrap();
    let original = files(&g.path);
    let published = files(&path);
    for case in [
        "truncate", "database", "missing", "block", "scene", "history", "index", "orphan", "wal",
        "shm",
    ] {
        let copy = tempfile::tempdir().unwrap();
        let dir = copy.path().join("copy.pensieve");
        isolated(&g.path, &dir);
        let db = dir.join("project.db");
        let block = dir.join("assets/gaussian-7-0-1/0.bin");
        let mut receipt = g.database_sha256;
        match case {
            "truncate" => fs::OpenOptions::new()
                .write(true)
                .open(db)
                .unwrap()
                .set_len(84)
                .unwrap(),
            "database" => {
                Connection::open(db)
                    .unwrap()
                    .execute_batch("PRAGMA application_id=171")
                    .unwrap();
            }
            "missing" => fs::remove_file(block).unwrap(),
            "block" => {
                let mut b = fs::read(&block).unwrap();
                b[45] ^= 1;
                fs::write(block, b).unwrap();
            }
            "scene" => fs::write(dir.join(MAIN), b"{}").unwrap(),
            "history" => fs::write(dir.join(HISTORY), b"{}").unwrap(),
            "index" => {
                assert_eq!(
                    Connection::open(&db)
                        .unwrap()
                        .execute(
                            "UPDATE generation_files SET sha256=zeroblob(32) WHERE path=?1",
                            [MAIN]
                        )
                        .unwrap(),
                    1
                );
                // Reach the inner check even with a recomputed outer checksum.
                receipt = Sha256::digest(fs::read(db).unwrap()).into();
            }
            "orphan" => fs::write(dir.join("assets/extra.bin"), b"extra").unwrap(),
            suffix => fs::write(dir.join(format!("project.db-{suffix}")), b"sidecar").unwrap(),
        }
        let error = verify(&dir, receipt).unwrap_err();
        println!("DAMAGED case={case} rejected={error}");
        if case == "index" {
            assert!(matches!(
                error,
                ProjectError::Invalid("generation file inventory")
            ));
        }
        assert_eq!(original, files(&g.path));
        assert_eq!(published, files(&path));
    }
    verify(&g.path, g.database_sha256).unwrap();
    drop(s);
    Project::open(&path).unwrap();
}

#[test]
fn same_cursor_stays_dirty_and_sealed_generation_rejects_edits() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("work.pensieve");
    let (p, d, w, runs) = fixture(&path);
    let expected = d.history().clone();
    let mut s = p.into_save_session(d, w).unwrap();
    let (sent, recv) = mpsc::sync_channel(0);
    let (resume, gate) = mpsc::sync_channel(0);
    let mut units = Vec::new();
    let (send_units, progress) = mpsc::channel();
    let id = s
        .start(4, move |p| {
            if p.completed_units == 4 {
                sent.send(()).unwrap();
                if gate.recv().is_err() {
                    return false;
                }
            }
            send_units.send(p.completed_units).is_ok()
        })
        .unwrap();
    recv.recv().unwrap();
    assert!(s.edit().0.undo().unwrap());
    assert!(s.edit().0.redo().unwrap());
    assert_eq!(*s.document().history(), expected);
    resume.send(()).unwrap();
    let g = s.finish().unwrap();
    units.extend(progress);
    assert_eq!(units.last(), Some(&g.progress.completed_units));
    assert!(
        units
            .windows(2)
            .all(|p| p[0].is_multiple_of(4) && p[1] > p[0] && p[1] - p[0] <= 4)
    );
    assert!(s.is_dirty() && s.revision() > g.revision);
    let before = files(&g.path);
    let mut sealed = Project::open(&g.path).unwrap();
    assert!(sealed.rename("denied").is_err());
    assert!(sealed.save_scene(s.document(), s.workflow()).is_err());
    assert!(sealed.save_run(&runs[0]).is_err());
    assert!(sealed.rebuild_scene_cache().is_err());
    assert_eq!(before, files(&g.path));
    println!("CURSOR id={id} units={units:?} undo_redo_equal=true dirty=true sealed_refusals=4");
    let mut next = sealed
        .into_save_session(s.document().clone(), s.workflow().clone())
        .unwrap();
    assert!(next.start(2, |_| true).unwrap() > id);
    let new = next.finish().unwrap();
    verify(&new.path, new.database_sha256).unwrap();
    assert_eq!(before, files(&g.path));
}

#[test]
fn delayed_dataset_read_cannot_introduce_new_metadata() {
    let tmp = tempfile::tempdir().unwrap();
    let source = tmp.path().join("published.pensieve");
    let (p, d, w, _) = fixture(&source);
    let before = files(&source);
    let copy = tmp.path().join("isolated.pensieve");
    isolated(&source, &copy);
    let dataset = p.dataset("photos").unwrap();
    let mut session = Project::open(&copy)
        .unwrap()
        .into_save_session(d, w)
        .unwrap();
    let (sent, recv) = mpsc::sync_channel(0);
    let (resume, gate) = mpsc::sync_channel(0);
    session
        .start(1, move |p| {
            if p.completed_units == 1 {
                return sent.send(()).is_ok() && gate.recv().is_ok();
            }
            true
        })
        .unwrap();
    recv.recv().unwrap();
    // Simulate a non-cooperating writer on a disposable, inode-independent copy.
    // Alter a valid external root, leaving all COLMAP table hashes intact.
    let index = copy.join("datasets/photos/dataset.json");
    let original = fs::read(&index).unwrap();
    let mut changed = dataset.index().clone();
    changed.root = tmp.path().join("later");
    fs::write(&index, serde_json::to_vec_pretty(&changed).unwrap()).unwrap();
    resume.send(()).unwrap();
    assert!(matches!(session.finish(), Err(ProjectError::Changed)));
    assert!(session.is_dirty());
    fs::write(index, original).unwrap();
    session.start(1, |_| true).unwrap();
    let g = session.finish().unwrap();
    assert_eq!(
        Project::open(&g.path).unwrap().dataset("photos").unwrap(),
        dataset
    );
    assert_eq!(before, files(&source));
    println!("DELAYED dataset=changed refused=true restored_retry=ok published_unchanged=true");
}
