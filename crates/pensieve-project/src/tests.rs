use super::*;
use rusqlite::Connection;
use std::collections::BTreeMap;
use std::process::Command;

thread_local! {
    pub(super) static FAIL_AFTER_DB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static FAIL_PARENT_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static PROBE_EXCHANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn snapshot(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut files = BTreeMap::new();
    for item in fs::read_dir(root).unwrap() {
        let path = item.unwrap().path();
        let relative = path.strip_prefix(root).unwrap();
        if path.is_dir() {
            files.insert(relative.to_owned(), None);
            for (child, contents) in snapshot(&path) {
                files.insert(relative.join(child), contents);
            }
        } else {
            files.insert(relative.to_owned(), Some(fs::read(&path).unwrap()));
        }
    }
    files
}

#[test]
fn chunked_gaussian_rollback_after_first_dirty_write() {
    use pensieve_engine::PackedGaussians;
    use pensieve_scene::{AssetId, AssetPoints, Mask};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("rollback.pensieve");
    let mut project = Project::create(&path, "rollback", "Rollback").unwrap();
    let model =
        PackedGaussians::from_parts(10, 1, vec![1.; 100], vec![0.; 30], vec![0.; 10]).unwrap();
    let mut points = AssetPoints::fresh(AssetId(7), model).unwrap();
    let old = project
        .save_gaussian_asset(&points, Default::default(), 3)
        .unwrap();
    let before = snapshot(tmp.path());
    for row in [4, 9] {
        points
            .set_mask(
                points.point_at(points.version(), row).unwrap(),
                Mask::Visibility,
                false,
            )
            .unwrap();
    }
    let lineage = AssetLineage {
        parent_version: Some(old.version),
        ..Default::default()
    };
    gaussian::FAIL_AFTER_CHUNK.set(true);
    assert!(matches!(
        project.save_gaussian_asset(&points, lineage.clone(), 3),
        Err(ProjectError::Invalid("injected after Gaussian chunk"))
    ));
    assert_eq!(snapshot(tmp.path()), before);
    assert_eq!(project.gaussian_versions().unwrap(), [old.version]);
    assert_eq!(project.gaussian_asset(old.version).unwrap().index, old);
    drop(project);
    let mut project = Project::open(&path).unwrap();
    assert_eq!(snapshot(tmp.path()), before);
    let new = project.save_gaussian_asset(&points, lineage, 3).unwrap();
    assert_eq!(new.dirty_chunks, [1, 3]);
    drop(project);
    let project = Project::open(&path).unwrap();
    assert_eq!(project.gaussian_asset(old.version).unwrap().index, old);
    assert_eq!(
        project.gaussian_asset(new.version).unwrap().points.masks(),
        points.masks()
    );
    println!(
        "\nROLLBACK first_dirty=1 planned=2 tree_entries={} differences=0 stale_versions=0 reopen=ok retry={:?} old=ok",
        before.len(),
        new.dirty_chunks
    );
}

fn legacy(path: &Path) {
    fs::create_dir(path).unwrap();
    for dir in DIRECTORIES {
        fs::create_dir(path.join(dir)).unwrap();
    }
    fs::create_dir(path.join("assets/nested")).unwrap();
    fs::write(path.join("assets/nested/data.bin"), [0, 17, 255]).unwrap();
    fs::write(path.join(".custom"), b"unmanaged").unwrap();
    fs::write(
        path.join("project.json"),
        br#"{"format_version":1,"project_id":"p","name":"Legacy"}"#,
    )
    .unwrap();
    Connection::open(path.join("project.db"))
        .unwrap()
        .execute_batch(
            "PRAGMA user_version=1;
         CREATE TABLE project(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
             project_id TEXT NOT NULL, name TEXT NOT NULL);
         INSERT INTO project VALUES(1,'p','Legacy');
         CREATE TABLE extra(value TEXT);
         INSERT INTO extra VALUES('preserved');",
        )
        .unwrap();
}

fn backups(folder: &Path) -> Vec<PathBuf> {
    fs::read_dir(folder)
        .unwrap()
        .map(|p| p.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with(".v1-backup.pensieve"))
        .collect()
}

#[test]
fn empty_create_close_reopen_and_edit() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("空 工程.pensieve");
    let project = Project::create(&path, "p1", "空工程").unwrap();
    let initial = project.metadata().clone();
    drop(project);
    for dir in DIRECTORIES {
        assert_eq!(fs::read_dir(path.join(dir)).unwrap().count(), 0);
    }
    assert_eq!(fs::read_dir(&path).unwrap().count(), DIRECTORIES.len() + 2);
    let mut project = Project::open(&path).unwrap();
    assert_eq!(project.metadata(), &initial);
    assert_eq!(initial.format_version, FORMAT_VERSION);
    project.rename("A 'quote'").unwrap();
    drop(project);
    let expected = Metadata {
        name: "A 'quote'".into(),
        revision: 1,
        ..initial
    };
    let reopened = Project::open(&path).unwrap();
    assert_eq!(reopened.metadata(), &expected);
    let json: Metadata =
        serde_json::from_slice(&fs::read(path.join("project.json")).unwrap()).unwrap();
    assert_eq!(json, expected);
    let conn = Connection::open(path.join("project.db")).unwrap();
    println!("SQLite {}", rusqlite::version());
    let values: (String, String, i64) = conn
        .query_row("SELECT project_id, name, revision FROM project", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    assert_eq!(values, (expected.project_id, expected.name, 1));
    assert_eq!(
        conn.query_row("PRAGMA user_version", [], |r| r.get::<_, u64>(0))
            .unwrap(),
        FORMAT_VERSION
    );
    assert!(Project::create(tmp.path().join("wrong"), "p", "a").is_err());
    assert!(Project::create(tmp.path().join("invalid.pensieve"), " ", "a").is_err());
}

#[test]
fn migration_keeps_complete_recoverable_original_and_retries_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("old.pensieve");
    legacy(&path);
    let old = snapshot(&path);
    let mut project = Project::open(&path).unwrap();
    assert!(project.rename("denied").is_err());
    assert_eq!(snapshot(&path), old);
    FAIL_AFTER_DB.set(true);
    assert!(matches!(
        project.migrate(),
        Err(ProjectError::Invalid("injected after SQLite commit"))
    ));
    assert_eq!(project.metadata().format_version, 1);
    assert_eq!(snapshot(&path), old);
    let prior = backups(tmp.path());
    assert_eq!(prior.len(), 1);
    assert_eq!(snapshot(&prior[0]), old);
    drop(project);
    let mut project = Project::open(&path).unwrap();
    let backup = project.migrate().unwrap().unwrap();
    assert_ne!(backup, prior[0]);
    assert_eq!(snapshot(&backup), old);
    assert_eq!(snapshot(&prior[0]), old);
    assert_eq!(project.migrate().unwrap(), None);
    assert_eq!(backups(tmp.path()).len(), 2);
    assert_eq!(project.metadata().format_version, FORMAT_VERSION);
    assert_eq!(
        fs::read(path.join("assets/nested/data.bin")).unwrap(),
        [0, 17, 255]
    );
    let extra: String = Connection::open(path.join("project.db"))
        .unwrap()
        .query_row("SELECT value FROM extra", [], |r| r.get(0))
        .unwrap();
    assert_eq!(extra, "preserved");
    drop(project);
    let current = snapshot(&path);
    assert!(Project::restore(&backup, &path).is_err());
    assert_eq!(snapshot(&path), current);
    fs::remove_dir_all(&path).unwrap();
    let restored = Project::restore(&backup, &path).unwrap();
    assert_eq!(restored.metadata().format_version, 1);
    assert_eq!(snapshot(&path), old);
    assert_eq!(snapshot(&backup), old);
    drop(restored);
    Project::open(path).unwrap().migrate().unwrap();
}

fn set_versions(path: &Path, json: u64, database: u64) {
    fs::write(
        path.join("project.json"),
        format!(r#"{{"format_version":{json},"future_field":true}}"#),
    )
    .unwrap();
    Connection::open(path.join("project.db"))
        .unwrap()
        .pragma_update(None, "user_version", database)
        .unwrap();
}

#[test]
fn future_and_skew_rejected_at_every_entry_without_repair() {
    for (json, database) in [(3, 3), (3, 2), (2, 3), (1, 2), (2, 1), (0, 0)] {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("unknown.pensieve");
        let mut held = Project::create(&path, "id", "name").unwrap();
        set_versions(&path, json, database);
        let before = snapshot(&path);
        let check = |error| {
            if json.max(database) == 3 {
                assert!(matches!(error, ProjectError::UnsupportedVersion(3)));
            } else if json == 0 {
                assert!(matches!(error, ProjectError::UnsupportedVersion(0)));
            } else {
                assert!(matches!(error, ProjectError::VersionMismatch { .. }));
            }
            assert_eq!(before, snapshot(&path));
        };
        check(held.rename("overwrite").unwrap_err());
        check(held.migrate().unwrap_err());
        drop(held);
        check(Project::open(&path).unwrap_err());
        check(Project::create(&path, "new", "new").unwrap_err());
        let other = tmp.path().join("other.pensieve");
        legacy(&other);
        check(Project::restore(other, &path).unwrap_err());
        assert!(backups(tmp.path()).is_empty());
    }
}

#[test]
fn corrupt_metadata_missing_index_and_stale_handles_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("p.pensieve");
    let mut held = Project::create(&path, "id", "name").unwrap();
    Connection::open(path.join("project.db"))
        .unwrap()
        .execute("UPDATE project SET name='other'", [])
        .unwrap();
    let corrupt = snapshot(&path);
    assert!(held.rename("repair").is_err());
    assert_eq!(snapshot(&path), corrupt);
    drop(held);
    assert!(Project::open(&path).is_err());
    fs::remove_file(path.join("project.db")).unwrap();
    let missing = snapshot(&path);
    assert!(Project::open(&path).is_err());
    assert_eq!(snapshot(&path), missing);
}

#[cfg(unix)]
#[test]
fn failed_backup_never_publishes_or_follows_links() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("p.pensieve");
    legacy(&path);
    let outside = tmp.path().join("outside");
    fs::write(&outside, b"external").unwrap();
    std::os::unix::fs::symlink(&outside, path.join("assets/link")).unwrap();
    let old = snapshot(&path);
    let mut held = Project::open(&path).unwrap();
    assert!(held.migrate().is_err());
    assert_eq!(snapshot(&path), old);
    assert!(backups(tmp.path()).is_empty());
    assert_eq!(fs::read(&outside).unwrap(), b"external");
    fs::remove_file(path.join("assets/link")).unwrap();
    held.migrate().unwrap();
}

#[test]
fn failed_parent_sync_leaves_one_consistent_public_version_and_valid_backup() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("p.pensieve");
    legacy(&path);
    let old = snapshot(&path);
    let mut held = Project::open(&path).unwrap();
    FAIL_PARENT_SYNC.set(true);
    assert!(matches!(
        held.migrate(),
        Err(ProjectError::PublishedSyncFailed(_))
    ));
    assert_eq!(held.metadata().format_version, FORMAT_VERSION);
    assert!(matches!(Project::open(&path), Err(ProjectError::Busy)));
    drop(held);
    let mut reopened = Project::open(&path).unwrap();
    assert_eq!(reopened.migrate().unwrap(), None);
    let copies = backups(tmp.path());
    assert_eq!(copies.len(), 1);
    assert_eq!(snapshot(&copies[0]), old);
}

#[test]
fn failed_edit_and_nested_create_leave_current_version_untouched() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("p.pensieve");
    let mut held = Project::create(&path, "p", "first").unwrap();
    let before = snapshot(&path);
    assert!(Project::create(path.join("assets/nested.pensieve"), "p", "nested").is_err());
    FAIL_AFTER_DB.set(true);
    assert!(held.rename("second").is_err());
    assert_eq!(held.metadata().revision, 0);
    assert_eq!(snapshot(&path), before);
    held.rename("second").unwrap();
    assert_eq!(held.metadata().revision, 1);
    drop(held);
    let conn = Connection::open(path.join("project.db")).unwrap();
    conn.pragma_update(None, "journal_mode", "WAL").unwrap();
    drop(conn);
    let wal = snapshot(&path);
    assert!(matches!(
        Project::open(&path),
        Err(ProjectError::Invalid(_))
    ));
    assert_eq!(snapshot(&path), wal);
}

#[test]
fn project_aliases_and_unrelated_names_cannot_hide_an_ancestor() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("scene.pensieve");
    let alternate = tmp.path().join("scene.penſieve");
    let backup = tmp.path().join("backup.pensieve");
    legacy(&backup);
    drop(Project::create(&root, "id", "initial").unwrap());
    fs::rename(&root, &alternate).unwrap();
    let assert_denied = |outer: &Path| {
        let before = snapshot(tmp.path());
        let inner = outer.join("scenes/item.pensieve");
        assert!(matches!(
            Project::create(&inner, "p", "child"),
            Err(ProjectError::Overlap)
        ));
        assert!(matches!(
            Project::restore(&backup, &inner),
            Err(ProjectError::Overlap)
        ));
        assert_eq!(snapshot(tmp.path()), before);
    };
    if root.exists() {
        // APFS can resolve both names to one directory. Neither the requested
        // path nor the spelling returned by canonicalize is an identity.
        let mut held = Project::open(&root).unwrap();
        assert_denied(&root);
        assert_denied(&alternate);
        PROBE_EXCHANGE.set(true);
        held.rename("edited").unwrap();
        assert!(!PROBE_EXCHANGE.get());
    }
    let arbitrary = tmp.path().join("arbitrary");
    fs::rename(&alternate, &arbitrary).unwrap();
    assert_denied(&arbitrary);
    let inner = arbitrary.join("scenes/item.pensieve");
    legacy(&inner);
    let before = snapshot(tmp.path());
    assert!(matches!(Project::open(inner), Err(ProjectError::Overlap)));
    assert_eq!(snapshot(tmp.path()), before);
}

// Called after the final revalidation, while both directory inodes are locked.
pub(super) fn probe_exchange(root: &Path, stage: &Path) {
    let backup = root.parent().unwrap().join("backup.pensieve");
    let before = snapshot(root.parent().unwrap());
    std::thread::scope(|scope| {
        for tree in [root, stage] {
            let backup = &backup;
            scope.spawn(move || {
                let child = tree.join("scenes/inner.pensieve");
                assert!(matches!(
                    Project::create(&child, "p", "nested"),
                    Err(ProjectError::Overlap)
                ));
                assert!(matches!(
                    Project::restore(backup, &child),
                    Err(ProjectError::Overlap)
                ));
            });
        }
    });
    assert_eq!(snapshot(root.parent().unwrap()), before);
}

#[test]
fn nested_confirmed_edits_and_restores_block_outer_replacement() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("scene.pensieve");
    let backup = tmp.path().join("backup.pensieve");
    legacy(&backup);
    let mut outer = Project::create(&root, "outer", "initial").unwrap();
    PROBE_EXCHANGE.set(true);
    outer.rename("safe edit").unwrap();
    assert!(!PROBE_EXCHANGE.get());
    let inner = tmp.path().join("inner.pensieve");
    let mut writer = Project::create(&inner, "inner", "first").unwrap();
    writer.rename("confirmed").unwrap();
    drop(writer);
    let restored = tmp.path().join("restored.pensieve");
    drop(Project::restore(&backup, &restored).unwrap());
    // Simulate an existing overlap introduced by a legacy writer or file manager.
    let nested = root.join("scenes/inner.pensieve");
    fs::rename(inner, &nested).unwrap();
    let before = snapshot(tmp.path());
    assert!(matches!(
        outer.rename("would lose edit"),
        Err(ProjectError::Overlap)
    ));
    assert_eq!(snapshot(tmp.path()), before);
    drop(outer);
    assert!(matches!(Project::open(&nested), Err(ProjectError::Overlap)));
    assert!(matches!(Project::open(&root), Err(ProjectError::Overlap)));
    assert!(matches!(
        Project::restore(&root, tmp.path().join("copy.pensieve")),
        Err(ProjectError::Overlap)
    ));
    assert_eq!(snapshot(tmp.path()), before);
    let saved = tmp.path().join("saved.pensieve");
    fs::rename(&nested, &saved).unwrap();
    assert_eq!(Project::open(saved).unwrap().metadata().name, "confirmed");
    let mut outer = Project::open(&root).unwrap();
    let nested = root.join("assets/unnamed");
    fs::rename(restored, &nested).unwrap();
    let before = snapshot(tmp.path());
    assert!(matches!(
        outer.rename("would lose restore"),
        Err(ProjectError::Overlap)
    ));
    assert_eq!(snapshot(tmp.path()), before);
    assert_eq!(snapshot(&nested), snapshot(&backup));
}

#[test]
fn absent_leaf_holds_actual_ancestors_until_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let parent = tmp.path().join("ordinary");
    fs::create_dir(&parent).unwrap();
    let destination = storage::destination(&parent.join("new.pensieve")).unwrap();
    assert!(matches!(storage::lock(&parent), Err(ProjectError::Busy)));
    fs::rename(&parent, tmp.path().join("moved")).unwrap();
    fs::create_dir(&parent).unwrap();
    assert!(matches!(
        destination.verify_ancestors(),
        Err(ProjectError::Changed)
    ));
}

#[test]
fn deceptive_schemas_and_triggers_cannot_run_during_edits() {
    for sql in [
        "ALTER TABLE project RENAME TO original; CREATE VIEW project AS SELECT * FROM original",
        "ALTER TABLE project RENAME TO original; CREATE TABLE project AS SELECT * FROM original",
        "ALTER TABLE project RENAME TO original;
         CREATE TABLE project(singleton INTEGER PRIMARY KEY, project_id TEXT NOT NULL,
            name TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0);
         INSERT INTO project SELECT * FROM original",
        "CREATE TRIGGER reset AFTER UPDATE ON project BEGIN DELETE FROM extra; END",
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("test.pensieve");
        let mut held = Project::create(&root, "id", "original").unwrap();
        let conn = Connection::open(root.join("project.db")).unwrap();
        conn.execute_batch("CREATE TABLE extra(value); INSERT INTO extra VALUES(7)")
            .unwrap();
        conn.execute_batch(sql).unwrap();
        drop(conn);
        let before = snapshot(tmp.path());
        assert!(matches!(
            held.rename("unsafe edit"),
            Err(ProjectError::Invalid(_))
        ));
        drop(held);
        assert!(matches!(
            Project::open(&root),
            Err(ProjectError::Invalid(_))
        ));
        assert_eq!(snapshot(tmp.path()), before);
    }
}

#[test]
fn process_probe() {
    let Some(path) = std::env::var_os("PENSIEVE_TEST_LOCK_PATH") else {
        return;
    };
    let path = PathBuf::from(path);
    if std::env::var_os("PENSIEVE_TEST_EXPECT_BUSY").is_some() {
        assert!(matches!(Project::open(&path), Err(ProjectError::Busy)));
        assert!(matches!(
            Project::create(&path, "new", "new"),
            Err(ProjectError::Busy)
        ));
    } else {
        Project::open(&path).unwrap();
    }
    println!("lock probe completed pid={}", std::process::id());
}

fn probe(path: &Path, busy: bool) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "tests::process_probe", "--nocapture"])
        .env("PENSIEVE_TEST_LOCK_PATH", path)
        .env_remove("PENSIEVE_TEST_EXPECT_BUSY");
    if busy {
        cmd.env("PENSIEVE_TEST_EXPECT_BUSY", "1");
    }
    let result = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    println!(
        "parent={} expected_busy={busy} {stdout}",
        std::process::id()
    );
    assert!(
        result.status.success() && stdout.contains("lock probe completed pid="),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn competing_threads_and_processes_across_swap_and_release() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("project.pensieve");
    let mut writer = Project::create(&path, "id", "name").unwrap();
    for round in 0..2 {
        if round == 1 {
            writer.rename("next").unwrap();
        }
        let before = snapshot(&path);
        std::thread::scope(|scope| {
            scope.spawn(|| assert!(matches!(Project::open(&path), Err(ProjectError::Busy))));
        });
        probe(&path, true);
        assert_eq!(snapshot(&path), before);
    }
    let expected = writer.metadata().clone();
    drop(writer);
    probe(&path, false);
    assert_eq!(Project::open(path).unwrap().metadata(), &expected);
}

#[test]
fn scene_exchange_rollback() {
    use pensieve_editor::document::{Document, Scene};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("rollback.pensieve");
    let mut p = Project::create(&path, "rollback", "Rollback").unwrap();
    let doc = Document::new(Scene::default(), []).unwrap();
    let a = Workflow::default();
    let b = Workflow {
        stage: Stage::Edit,
        ..Default::default()
    };
    p.save_scene(&doc, &a).unwrap();
    for probe in [&scene::FAIL_AFTER_SCENE, &FAIL_AFTER_DB] {
        let before = snapshot(tmp.path());
        probe.set(true);
        let e = p.save_scene(&doc, &b).unwrap_err();
        println!("ROLLBACK {e}");
        assert!(e.to_string().contains("injected"));
        assert_eq!(snapshot(tmp.path()), before);
        drop(p);
        p = Project::open(&path).unwrap();
        assert_eq!(p.load_scene().unwrap().unwrap().workflow, a);
    }
    p.save_scene(&doc, &b).unwrap();
    drop(p);
    assert_eq!(
        Project::open(path)
            .unwrap()
            .load_scene()
            .unwrap()
            .unwrap()
            .workflow,
        b
    );
}
