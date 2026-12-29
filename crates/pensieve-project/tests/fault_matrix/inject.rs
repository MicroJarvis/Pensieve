use super::*;
use crate::{Stage, save_generation::Progress};
use pensieve_scene::{AssetId, AssetPoints};
use std::sync::Mutex;

struct Injection {
    point: String,
    fault: String,
}

static CASE: OnceLock<Injection> = OnceLock::new();

fn errno(fault: &str) -> i32 {
    match fault {
        "ENOSPC" => rustix::io::Errno::NOSPC.raw_os_error(),
        "EACCES" => rustix::io::Errno::ACCESS.raw_os_error(),
        _ => panic!("unexpected I/O fault {fault}"),
    }
}

fn observe(point: &str, path: &Path, io: bool) -> io::Result<()> {
    let Some(case) = CASE.get() else {
        return Ok(());
    };
    if case.fault == "trace" || case.point == point {
        emit(json!({"point":point, "fault":case.fault,"path":path,"io":io}));
        match case.fault.as_str() {
            "trace" => (),
            "exit" => process::exit(EXIT),
            f if io => return Err(io::Error::from_raw_os_error(errno(f))),
            _ => panic!("unsupported fault"),
        }
    }
    Ok(())
}

// Called from publication and recovery in test builds only.
pub(crate) fn cut(point: &str, path: &Path) -> io::Result<()> {
    if point == ".writing-Create" {
        // Frozen::write is running with a pinned WAL reader and immutable inputs.
        observe("Frozen", path, false)?;
    }
    observe(point, path, true)
}

fn publish(root: &Path, step: PublishStep, path: &Path) -> io::Result<()> {
    let case = CASE.get().unwrap();
    if case.fault == "tamper" && case.point == format!("{step:?}") {
        // At Replace the temporary pointer has already been synced, but is
        // re-read before rename. Validate consumes the staged snapshot itself.
        let file = match step {
            PublishStep::Validate => path.join(fixture::HISTORY),
            PublishStep::Replace => fs::read_dir(root)
                .unwrap()
                .map(|e| e.unwrap().path())
                .find(|p| {
                    p.file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .starts_with(".pointer-")
                })
                .unwrap(),
            _ => unreachable!(),
        };
        let change = flip(file);
        emit(json!({"point":case.point,"fault":case.fault,"change":change}));
        return Ok(());
    }
    let point = match step {
        PublishStep::FileSync | PublishStep::DirectorySync => {
            let relative = path.strip_prefix(root.parent().unwrap()).unwrap();
            format!("{step:?}/{}", relative.display())
        }
        _ => format!("{step:?}"),
    };
    let writable = !matches!(
        step,
        PublishStep::Prepared | PublishStep::Validate | PublishStep::Volume
    );
    observe(&point, path, writable)
}

fn live_commit(session: &mut SaveSession) {
    // This trigger only touches TEMP tables. UPDATE must succeed, while
    // COMMIT fails with SQLITE_CONSTRAINT_FOREIGNKEY and rolls back revision.
    let db = &session.writer;
    db.execute_batch(
        "PRAGMA foreign_keys=ON;
        CREATE TEMP TABLE parent(id INTEGER PRIMARY KEY);
        CREATE TEMP TABLE child(id INTEGER REFERENCES parent DEFERRABLE INITIALLY DEFERRED);
        CREATE TEMP TRIGGER reject AFTER UPDATE OF revision ON main.project
        BEGIN INSERT INTO child VALUES(new.revision); END;
        BEGIN; UPDATE project SET revision=3",
    )
    .unwrap();
    let violation: String = db
        .query_row("PRAGMA temp.foreign_key_check", [], |r| r.get(0))
        .unwrap();
    assert_eq!(violation, "child");
    let e = db.execute_batch("COMMIT").unwrap_err();
    assert_eq!(e.sqlite_error().unwrap().extended_code, 787);
    db.execute_batch("ROLLBACK").unwrap();
    let err = session.start(1, |_| true).unwrap_err();
    assert!(err.to_string().contains("FOREIGN KEY constraint failed"));
    assert_eq!(db_revision(&session.writer), 2);
    emit(
        json!({"point":"LiveCommit","fault":"deferred_fk","sqlite":787,
        "production":err.to_string(),"after_rollback":db_revision(&session.writer)}),
    );
}

fn db_revision(db: &Connection) -> i64 {
    db.query_row("SELECT revision FROM project", [], |r| r.get(0))
        .unwrap()
}

// Production disables auto-checkpoint and backs up a pinned WAL snapshot.
// Exercise an actual competing FULL checkpoint on that same live WAL, never
// pretend there is a checkpoint call on the publication path.
fn checkpoint(session: &SaveSession) {
    let path = session.live_database();
    let probe = Connection::open(&path).unwrap();
    probe.busy_timeout(std::time::Duration::ZERO).unwrap();
    let (busy, log, done): (i64, i64, i64) = probe
        .query_row("PRAGMA wal_checkpoint(FULL)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    assert!(busy == 1 && log > done && done >= 0);
    emit(json!({"point":"WalCheckpoint","fault":"busy","path":path,
        "busy":busy,"wal_frames":log,"checkpointed":done}));
}

fn staging(container: &Path) -> Option<PathBuf> {
    fs::read_dir(container)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with(".writing-")
        })
        .map(|p| p.join("snapshot.pensieve"))
}

fn batches(dir: PathBuf) -> impl Fn(Progress) -> bool + Sync + Send {
    let lease = Mutex::new(None);
    move |p| {
        assert_eq!(p.generation, 3);
        let path = staging(&dir).unwrap();
        // Fixture has 14 catalog records and 7 distinct, immutable blocks.
        let point = match p.completed_units {
            1 => "Catalog",
            14 => "CatalogComplete",
            15 => "Link",
            21 => "LinksComplete",
            22 => "Backup",
            23 => "Chunk1",
            24 => "Chunk2",
            25 => "Asset",
            26 => "Run",
            27 => "Scene",
            2..=13 => &format!("Catalog/{}", p.completed_units),
            16..=20 => &format!("Link/{}", p.linked_blocks),
            _ => panic!("unexpected progress {p:?}"),
        };
        match point {
            "Link" => assert_eq!(p.linked_blocks, 1),
            "LinksComplete" => assert_eq!(p.linked_blocks, 7),
            "Backup" => {
                assert!(path.join("project.json").exists() && path.join("project.db").exists())
            }
            "Chunk1" => assert_eq!(p.new_blocks, 1),
            "Chunk2" => assert_eq!(p.new_blocks, 2),
            "Asset" => assert!(path.join("assets/gaussian-90-0-0/manifest.json").exists()),
            "Run" if CASE.get().unwrap().point == "SceneCommit" => {
                // SHARED permits BEGIN, writes and indexing, but blocks the
                // rollback-journal writer's exclusive COMMIT on this tiny DB.
                let db = Connection::open_with_flags(
                    path.join("project.db"),
                    OpenFlags::SQLITE_OPEN_READ_WRITE,
                )
                .unwrap();
                db.execute_batch("BEGIN").unwrap();
                assert_eq!(db_revision(&db), 3);
                *lease.lock().unwrap() = Some(db);
                emit(json!({"point":"SceneCommit","fault":"busy","held":path.join("project.db")}));
            }
            "Scene" => assert!(path.join(fixture::HISTORY).exists()),
            _ => (),
        }
        observe(point, &path, false).unwrap();
        true
    }
}

fn flip(path: PathBuf) -> Value {
    let mut data = read(&path);
    let before = fixture::sha(&data);
    data[0] ^= 0xff;
    fs::write(&path, &data).unwrap();
    let after = fixture::sha(read(&path));
    assert_ne!(before, after);
    json!({"path":path,"before":before,"after":after})
}

fn damage(root: &Path, case: &Injection) {
    let dir = generation(root, 3);
    let path = match case.point.as_str() {
        "manifest" => dir.join("project.json"),
        "index" => dir.join("assets/gaussian-90-0-0/manifest.json"),
        "chunk" => dir.join("assets/gaussian-90-0-0/0.bin"),
        "payload" => dir.join("datasets/photos/images.bin"),
        "history" => dir.join(fixture::HISTORY),
        "scene" => dir.join(fixture::MAIN),
        "pointer" | "pointer+proof" => root.join("project.json"),
        "sqlite" => dir.join("project.db"),
        "metrics" => dir.join("training/runs/20/metrics.db"),
        p => panic!("unknown damage {p}"),
    };
    let mut changes = vec![];
    for path in std::iter::once(path).chain((case.fault == "double").then(|| root.join(PROOF))) {
        changes.push(flip(path));
    }
    emit(json!({"point":case.point,"fault":case.fault,"changes":changes,"returned":true}));
}

pub(super) fn write(root: &Path) {
    let case = CASE.get_or_init(|| Injection {
        point: env::var("P175_POINT").unwrap(),
        fault: env::var("P175_FAULT").unwrap(),
    });
    let p = Project::open(root).unwrap();
    let mut run = p.run("20").unwrap();
    run.metrics[0].psnr += 1.;
    let result = p.into_editor();
    if let Err(error) = &result {
        assert!(case.point.starts_with(".live-"));
        let code = errno(&case.fault);
        assert_eq!(error, &io::Error::from_raw_os_error(code).to_string());
        emit(
            json!({"error":error,"errno":code,"kind":format!("{:?}",io::Error::from_raw_os_error(code).kind())}),
        );
        return;
    }
    let mut editor = result.unwrap().with_batches(1, batches(generations(root)));
    let session = editor.session_mut();
    session.rename("auto-3").unwrap();
    let (doc, w) = session.edit();
    assert!(doc.redo().unwrap());
    w.stage = Stage::Deliver;
    let points = AssetPoints::fresh(AssetId(90), fixture::model(4)).unwrap();
    session
        .queue_asset(Arc::new(points), Default::default(), 2)
        .unwrap();
    session.queue_run(run);
    observe("BeforeFreeze", &session.live_database(), false).unwrap();
    if case.point == "LiveCommit" {
        return live_commit(session);
    }
    let _pin = (case.point == "WalCheckpoint").then(|| {
        let db = Connection::open(session.live_database()).unwrap();
        db.execute_batch("BEGIN").unwrap();
        assert_eq!(db_revision(&db), 2);
        db
    });
    editor.request(Source::Auto).unwrap();
    assert_eq!(editor.generation_in_flight(), Some(3));
    if case.point == "WalCheckpoint" {
        checkpoint(editor.session());
        editor.cancel();
        assert!(editor.wait().is_err());
        return;
    }
    if case.point == "SceneCommit" {
        // Observe both durable payloads and the rollback journal while our
        // SHARED lock blocks COMMIT. Fail if SQLite stopped at an earlier step.
        let start = std::time::Instant::now();
        loop {
            assert!(!editor.session().is_finished() && start.elapsed().as_secs() < 10);
            if let Some(snapshot) = staging(&generations(root))
                && snapshot.join("project.db-journal").is_file()
                && let Ok(history) = fs::read(snapshot.join(fixture::HISTORY))
                && serde_json::from_slice::<Value>(&history).is_ok()
            {
                emit(json!({"journal":snapshot.join("project.db-journal"),
                    "scene":fixture::sha(read(snapshot.join(fixture::MAIN))),
                    "history":fixture::sha(history)}));
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    let result = editor.wait_with(|step, path| publish(root, step, path));
    if case.point == "SceneCommit" {
        let err = result.unwrap_err();
        assert!(err.to_string().contains("database is locked"), "{err}");
        emit(json!({"error":err.to_string()}));
    } else if case.fault == "tamper" {
        let err = result.unwrap_err();
        match case.point.as_str() {
            "Validate" => assert!(matches!(err, ProjectError::Invalid(_))),
            "Replace" => assert!(matches!(err, ProjectError::Changed)),
            _ => unreachable!(),
        }
        emit(json!({"error":err.to_string()}));
    } else if matches!(case.fault.as_str(), "ENOSPC" | "EACCES") {
        let err = result.unwrap_err();
        let (e, replaced) = match &err {
            ProjectError::Io(e) => (e, false),
            ProjectError::PublishedSyncFailed(e) => (e, true),
            e => panic!("unexpected {e}"),
        };
        assert_eq!(
            replaced,
            case.point == "RootSync" || case.point.starts_with("Confirm")
        );
        assert_eq!(e.raw_os_error(), Some(errno(&case.fault)));
        assert_eq!(
            e.kind(),
            if case.fault == "ENOSPC" {
                io::ErrorKind::StorageFull
            } else {
                io::ErrorKind::PermissionDenied
            }
        );
        assert!(editor.is_dirty() && editor.published_count() == 0);
        emit(
            json!({"error":err.to_string(),"errno":e.raw_os_error(),"kind":format!("{:?}",e.kind()),"replaced":replaced}),
        );
    } else {
        result.unwrap();
        assert!(!editor.is_dirty() && editor.published_count() == 1);
        observe("Returned", root, false).unwrap();
        match case.fault.as_str() {
            "trace" => (),
            "damage" | "double" => damage(root, case),
            _ => panic!("missed injection"),
        }
    }
}
