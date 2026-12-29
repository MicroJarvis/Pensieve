#![cfg(any(target_os = "macos", target_os = "linux"))]
use pensieve_application::save_generation::{Coordinator, Recovery, RecoveryBackend, Source};
use pensieve_project::{
    Project, ProjectError, Stage,
    save_generation::{PublishStep, SaveSession},
};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
};

fn fixture() -> (tempfile::TempDir, PathBuf, Coordinator<SaveSession>) {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("work.pensieve");
    let mut editor = Project::create(&path, "demo", "flat")
        .unwrap()
        .into_editor()
        .unwrap();
    editor.session_mut().rename("stable").unwrap();
    editor.request(Source::Manual).unwrap();
    editor.wait().unwrap();
    (tmp, path, editor)
}

fn stable(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut todo = vec![
        root.with_extension("pensieve.generations")
            .join("1.pensieve"),
    ];
    let mut map = BTreeMap::new();
    while let Some(path) = todo.pop() {
        if path.is_dir() {
            todo.extend(fs::read_dir(path).unwrap().map(|e| e.unwrap().path()));
        } else {
            map.insert(path.clone(), fs::read(path).unwrap());
        }
    }
    assert!(map.len() >= 4);
    map
}

#[test]
fn frozen_prefix_and_bounded_trailing_request() {
    let (_dir, root, editor) = fixture();
    let in_batch = Arc::new(Barrier::new(2));
    let resume = Arc::new(Barrier::new(2));
    let peak = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let starts = Arc::new(AtomicUsize::new(0));
    let mut editor = editor.with_batches(1, {
        let (enter, leave, peak, live, starts) = (
            in_batch.clone(),
            resume.clone(),
            peak.clone(),
            live.clone(),
            starts.clone(),
        );
        move |p| {
            if p.completed_units == 1 {
                starts.fetch_add(1, SeqCst);
                peak.fetch_max(live.fetch_add(1, SeqCst) + 1, SeqCst);
                if p.generation == 2 {
                    enter.wait();
                    leave.wait();
                }
            }
            true
        }
    });
    editor.session_mut().rename("frozen").unwrap();
    editor.request(Source::Auto).unwrap();
    in_batch.wait();
    let busy = matches!(Project::open(&root), Err(ProjectError::Busy));
    for i in 0..500 {
        editor.session_mut().rename(&format!("edit {i}")).unwrap();
        for kind in [Source::Auto, Source::Manual, Source::Close] {
            editor.request(kind).unwrap();
        }
    }
    editor.session_mut().edit().1.stage = Stage::Deliver;
    resume.wait();
    assert!(busy);
    let mut replaces = 0;
    editor
        .wait_with(|step, _| {
            if step == PublishStep::Replace {
                replaces += 1;
            }
            if step == PublishStep::RootSync {
                assert_eq!(live.fetch_sub(1, SeqCst), 1);
                if replaces == 1 {
                    let (p, ws) = Project::open_workspace_read_only(&root).unwrap();
                    assert_eq!(p.metadata().name, "frozen");
                    assert_eq!(ws.unwrap().workflow.stage, Stage::Inspect);
                }
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(
        (
            starts.load(SeqCst),
            peak.load(SeqCst),
            replaces,
            editor.published_count()
        ),
        (2, 1, 2, 3)
    );
    assert!(!editor.is_dirty());
    editor.close().unwrap();
    drop(editor);
    let (p, ws) = Project::open_workspace(&root).unwrap();
    assert_eq!(p.metadata().name, "edit 499");
    assert_eq!(ws.unwrap().workflow.stage, Stage::Deliver);
    assert_eq!(p.metadata().revision, 3);
    assert_eq!(
        Recovery::<Project>::check(&root)
            .unwrap()
            .report()
            .candidates[0]
            .source,
        Some(Source::Manual)
    );
    println!(
        "requests=1501 edits=501 starts=2 peak=1 replaces=2 exclusive=true frozen=frozen final=edit499,Deliver,#3,manual"
    );
}

#[test]
fn later_edits_close_and_clean_promotion() {
    let (_dir, root, mut editor) = fixture();
    editor.session_mut().rename("auto").unwrap();
    editor.request(Source::Auto).unwrap();
    editor.session_mut().rename("later").unwrap();
    editor.wait().unwrap();
    assert!(editor.is_dirty());
    assert!(editor.session().is_dirty());
    assert_eq!(
        Project::open_read_only(&root).unwrap().metadata().name,
        "auto"
    );
    editor.close().unwrap();
    assert!(!editor.is_dirty());
    drop(editor);
    let view = Recovery::<Project>::check(&root).unwrap();
    assert_eq!(view.report().candidates[0].source, Some(Source::Close));
    assert_eq!(view.report().candidates[0].name.as_deref(), Some("later"));
    let mut editor = view.recover(3).unwrap().into_editor().unwrap();
    editor.request(Source::Auto).unwrap();
    assert_eq!(editor.generation_in_flight(), None);
    editor.request(Source::Manual).unwrap();
    editor.close().unwrap();
    editor.request(Source::Manual).unwrap();
    assert_eq!(editor.generation_in_flight(), None);
    assert_eq!(editor.published_count(), 1);
    assert_eq!(
        Recovery::<Project>::check(&root)
            .unwrap()
            .report()
            .candidates[0]
            .source,
        Some(Source::Manual)
    );
    println!("later_edit_dirty=true close=#3 clean_manual_promotion=#4");
}

#[test]
fn precommit_failures_and_cancel_keep_manual_bytes() {
    for source in [Source::Auto, Source::Manual] {
        for fail in [
            None,
            Some(PublishStep::PointerSync),
            Some(PublishStep::Replace),
        ] {
            let (_dir, root, mut editor) = fixture();
            let original = stable(&root);
            let manifest = fs::read(root.join("project.json")).unwrap();
            editor.session_mut().rename("retry").unwrap();
            editor.request(source).unwrap();
            if fail.is_none() {
                editor.cancel();
            }
            let result = editor.wait_with(|step, _| {
                if Some(step) == fail {
                    return Err(io::Error::other("injected publication failure"));
                }
                Ok(())
            });
            assert!(result.is_err());
            assert!(editor.is_dirty());
            assert!(editor.session().is_dirty());
            assert_eq!(stable(&root), original);
            assert_eq!(fs::read(root.join("project.json")).unwrap(), manifest);
            editor.request(source).unwrap();
            editor.wait().unwrap();
            assert!(!editor.is_dirty());
            assert_eq!(stable(&root), original);
            assert_eq!(
                Project::open_read_only(&root).unwrap().metadata().name,
                "retry"
            );
            println!(
                "source={source:?} failure={fail:?} dirty=true manual_bytes_equal=true retry=true"
            );
        }
    }
}

#[test]
fn uncertain_commit_is_visible_and_not_acknowledged() {
    for source in [Source::Auto, Source::Manual] {
        let (_dir, root, mut editor) = fixture();
        let original = stable(&root);
        editor.session_mut().rename("visible").unwrap();
        editor.request(source).unwrap();
        let error = editor
            .wait_with(|step, _| {
                if step == PublishStep::RootSync {
                    return Err(io::Error::other("sync failed"));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(error, ProjectError::PublishedSyncFailed(_)));
        assert!(editor.is_dirty());
        assert!(editor.session().is_dirty());
        assert_eq!(editor.published_count(), 1);
        assert_eq!(stable(&root), original);
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().name,
            "visible"
        );
        assert!(editor.request(Source::Auto).is_err());
        // An explicit retry cold-opens both versions and completes durability,
        // without publishing the same revision a second time.
        editor.close().unwrap();
        assert!(!editor.is_dirty());
        assert_eq!(editor.published_count(), 2);
        assert!(root.join(".pensieve-confirmed").exists());
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().revision,
            2
        );
        drop(editor);
        let mut reopened = Project::open(&root).unwrap().into_editor().unwrap();
        reopened.session_mut().rename("next").unwrap();
        reopened.close().unwrap();
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().name,
            "next"
        );
        println!(
            "source={source:?} failure=RootSync visible=true dirty=true manual_bytes_equal=true reopen=true"
        );
    }
}

#[test]
fn stable_survives_auto_rotation_collection_and_stale_consent() {
    let (_dir, root, mut editor) = fixture();
    let original = stable(&root);
    for i in 2..=6 {
        editor.session_mut().rename(&format!("auto {i}")).unwrap();
        editor.request(Source::Auto).unwrap();
        editor.wait().unwrap();
    }
    drop(editor);
    let view = Recovery::<Project>::check(&root).unwrap();
    assert_eq!(
        view.report()
            .candidates
            .iter()
            .map(|c| c.generation)
            .collect::<Vec<_>>(),
        vec![6, 1]
    );
    let collected = Project::collect_garbage(&root).unwrap();
    assert!(collected.generations >= 4);
    assert_eq!(stable(&root), original);
    let mut editor = Project::open(&root).unwrap().into_editor().unwrap();
    editor.session_mut().rename("newer").unwrap();
    editor.close().unwrap();
    drop(editor);
    let manifest = fs::read(root.join("project.json")).unwrap();
    assert!(view.recover(1).is_err());
    assert!(view.recover(6).is_err());
    assert_eq!(fs::read(root.join("project.json")).unwrap(), manifest);
    let p = Recovery::<Project>::check(&root)
        .unwrap()
        .recover(1)
        .unwrap();
    assert_eq!(p.metadata().name, "stable");
    let mut editor = p.into_editor().unwrap();
    editor.session_mut().rename("resumed").unwrap();
    editor.close().unwrap();
    assert_eq!(
        Project::open_read_only(&root).unwrap().metadata().revision,
        8
    );
    println!(
        "autosaves=5 collected={} manual_bytes_equal=true stale_rejected=true restored=1 resumed=8",
        collected.generations
    );
}

#[test]
fn batch_failure_and_late_cancel_are_retryable() {
    for source in [Source::Auto, Source::Manual] {
        let (_tmp, root, editor) = fixture();
        let stable_bytes = stable(&root);
        let mut editor = editor.with_batches(1, |p| p.generation != 2);
        editor.session_mut().rename("paused").unwrap();
        editor.request(source).unwrap();
        editor.session_mut().rename("latest").unwrap();
        editor.request(Source::Manual).unwrap();
        assert!(editor.wait().is_err());
        assert!(editor.is_dirty());
        assert!(editor.session().is_dirty());
        assert_eq!(stable(&root), stable_bytes);
        editor.close().unwrap();
        let report = Recovery::<Project>::check(&root).unwrap();
        assert_eq!(report.report().candidates[0].source, Some(Source::Manual));
        assert_eq!(
            report.report().candidates[0].name.as_deref(),
            Some("latest")
        );
        editor.session_mut().rename("late").unwrap();
        editor.request(source).unwrap();
        while !editor.session().is_finished() {
            std::thread::yield_now();
        }
        editor.cancel();
        assert!(editor.close().is_err());
        assert!(editor.is_dirty());
        assert!(editor.session().is_dirty());
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().name,
            "latest"
        );
        editor.close().unwrap();
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().name,
            "late"
        );
        println!(
            "source={source:?} batch_cancel=true trailing_manual_preserved=true late_cancel=true close_retry=true"
        );
    }
}

#[test]
fn actual_writer_io_failure_preserves_previous_publication() {
    for source in [Source::Auto, Source::Manual] {
        let (_tmp, root, editor) = fixture();
        let bytes = stable(&root);
        let manifest = fs::read(root.join("project.json")).unwrap();
        let destination = root
            .with_extension("pensieve.generations")
            .join("2.pensieve");
        let mut editor = editor.with_batches(1, {
            let path = destination.clone();
            move |p| {
                if p.generation == 2 && p.completed_units == 1 {
                    fs::create_dir(&path).unwrap();
                }
                true
            }
        });
        editor.session_mut().rename("collision").unwrap();
        editor.request(source).unwrap();
        let error = editor.wait().unwrap_err();
        assert!(matches!(error, ProjectError::Io(_)), "{error:?}");
        assert!(editor.is_dirty());
        assert!(editor.session().is_dirty());
        assert_eq!(bytes, stable(&root));
        assert_eq!(manifest, fs::read(root.join("project.json")).unwrap());
        assert_eq!(
            Recovery::<Project>::check(&root)
                .unwrap()
                .report()
                .candidates[0]
                .generation,
            1
        );
        fs::remove_dir(destination).unwrap();
        editor.request(source).unwrap();
        editor.wait().unwrap();
        assert!(!editor.is_dirty());
        assert_eq!(
            Project::open_read_only(&root).unwrap().metadata().name,
            "collision"
        );
        println!(
            "source={source:?} disk_collision={error} dirty=true manual_bytes_equal=true retry=true"
        );
    }
}
