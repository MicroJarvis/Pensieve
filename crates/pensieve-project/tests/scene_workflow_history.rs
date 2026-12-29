//! Cold readers have no inherited editor, project lock, catalog or GPU.
#[path = "support/scene.rs"]
mod support;
use pensieve_editor::document::*;
use pensieve_editor::{Modifier, ModifierAdjustment, ModifierId, ModifierNode};
use pensieve_project::*;
use pensieve_scene::{AssetId, AssetPoints, SceneNodeId, StablePointId};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command, sync::Arc};
use support::*;

fn observe(d: &mut Document) -> String {
    let mut eval = vec![];
    let scene = d.live().scene().clone();
    for n in &scene.nodes {
        let world = d.live().world(n.id).unwrap();
        if n.id == 8 {
            assert_eq!(world.0[12..15], [2., 3., 4.]);
        }
        if n.id == 5 {
            assert!(!world.1 && world.2);
        }
        let Some(i) = n.instance() else { continue };
        let s = d.evaluate(n.id).unwrap();
        assert!(s.matches_source(d.points(i.version).unwrap()));
        if i.version == SOURCE {
            assert_eq!(
                d.live().editor(n.id).unwrap().modifiers.source_identity(),
                d.live().editor(8).unwrap().modifiers.source_identity()
            );
        } else {
            let map = d.live().merge_map(i.version).unwrap();
            assert_eq!(map.count(), 16);
            for (row, &stable) in s.ids().iter().enumerate() {
                let p = map.source(stable).unwrap();
                assert_eq!(map.merged(p), Some(stable));
                assert_eq!(p.instance, SceneNodeId(3 + (row / 8) as u64));
                assert_eq!(
                    map.depth_key(SceneNodeId(n.id), row, stable),
                    (p.instance, p.stable)
                );
            }
        }
        eval.push(format!(
            "{world:?} {:?} {:?} {:?} {:?} {}",
            s.ids(),
            s.visibility(),
            s.stack_version(),
            s.crops(),
            sha(s.parameter_bytes())
        ));
    }
    assert_eq!(d.collect(), 0);
    let h = d.history();
    format!(
        "{}:{} scene={} graph={} eval={} refs={} history={}",
        h.branch,
        h.cursor,
        sha(serde_json::to_vec(&scene).unwrap()),
        sha(format!("{:?}", d.live().graph())),
        sha(eval.join(",")),
        sha(format!("{:?}", d.references())),
        sha(serde_json::to_vec(h).unwrap())
    )
}

fn trace(mut d: Document, w: &Workflow, runs: &[Run]) -> String {
    let mut states = vec![
        format!(
            "workflow={} runs={}",
            sha(serde_json::to_vec(w).unwrap()),
            sha(format!("{runs:?}"))
        ),
        observe(&mut d),
    ];
    assert_eq!(d.live().instance(8).unwrap().modifiers.len(), 9);
    assert_eq!(d.references()[&SOURCE].instances, 4);
    assert!(d.undo().unwrap());
    states.push(observe(&mut d));
    assert!(d.redo().unwrap());
    states.push(observe(&mut d));
    assert!(d.redo().unwrap());
    states.push(observe(&mut d));
    assert!(!d.redo().unwrap());
    d.checkout(0, 19).unwrap();
    states.push(observe(&mut d));
    while d.undo().unwrap() {
        states.push(observe(&mut d));
    }
    while d.redo().unwrap() {
        states.push(observe(&mut d));
    }
    d.checkout(1, 20).unwrap();
    let target = d.target(8).unwrap();
    d.modify(ModifierAdjustment::Update {
        target,
        modifier: ModifierId(0),
        value: Modifier::translate([-0.25, 0., 0.]).unwrap(),
        merge_key: None,
    })
    .unwrap();
    assert_eq!(d.history().tips, [19, 21, 22]);
    states.push(observe(&mut d));
    assert!(d.undo().unwrap() && d.redo().unwrap());
    states.push(observe(&mut d));
    states.join("\n")
}

#[test]
fn cold_scene_history() {
    if let Some(path) = std::env::var_os("PENSIEVE_COLD_READER") {
        let base = Path::new(&path);
        let (p, workspace) = Project::open_workspace(base.join("case.pensieve")).unwrap();
        let loaded = workspace.unwrap();
        assert_eq!(loaded.lineage_pins, [(SOURCE, 2), (ANCESTOR, 1)].into());
        assert_eq!(loaded.protected, [SOURCE, MERGED, ANCESTOR].into());
        let actual = trace(loaded.document, &loaded.workflow, &loaded.runs);
        assert_eq!(actual, fs::read_to_string(base.join("reference")).unwrap());
        p.rebuild_scene_cache().unwrap();
        let draw = fs::read(base.join("case.pensieve/cache/draw.json")).unwrap();
        assert_eq!(draw, fs::read(base.join("draw")).unwrap());
        println!(
            "COLD pid={} phase={} states={} differences=0 trace={} draw={}",
            std::process::id(),
            std::env::var("PHASE").unwrap(),
            actual.lines().count() - 1,
            sha(actual),
            sha(draw)
        );
        return;
    }
    if let Some(dir) = std::env::var_os("PENSIEVE_SCENE_WRITE") {
        gpu_handoff(Path::new(&dir));
    }
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path();
    let path = base.join("case.pensieve");
    {
        let (p, d, w, runs) = fixture(&path);
        let reference = trace(d, &w, &runs);
        println!("REFERENCE pid={}\n{reference}", std::process::id());
        fs::write(base.join("reference"), reference).unwrap();
        p.rebuild_scene_cache().unwrap();
        fs::copy(path.join("cache/draw.json"), base.join("draw")).unwrap();
    }
    let exported = path.join("exports/model.ply");
    let draw = path.join("cache/draw.json");
    for phase in [
        "original",
        "empty-cache",
        "delete-cache",
        "corrupt-cache",
        "export-write",
        "export-add",
        "export-tamper",
        "export-corrupt",
        "export-remove",
        "export-clear",
        "delete-exports",
    ] {
        match phase {
            "empty-cache" => fs::remove_file(&draw).unwrap(),
            "delete-cache" => fs::remove_dir_all(path.join("cache")).unwrap(),
            "corrupt-cache" => fs::write(&draw, [0xff]).unwrap(),
            "export-write" => fs::write(&exported, b"ply\n").unwrap(),
            "export-add" => {
                fs::copy(path.join(MAIN), path.join("exports/main.json")).unwrap();
            }
            "export-tamper" => fs::write(&exported, b"changed").unwrap(),
            "export-corrupt" => fs::write(&exported, [0xff, 0, 0xfe]).unwrap(),
            "export-remove" => fs::remove_file(&exported).unwrap(),
            "export-clear" => fs::remove_file(path.join("exports/main.json")).unwrap(),
            "delete-exports" => fs::remove_dir(path.join("exports")).unwrap(),
            _ => (),
        }
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cold_scene_history",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PENSIEVE_COLD_READER", base)
            .env("PHASE", phase)
            .status()
            .unwrap();
        assert!(status.success(), "{phase}");
    }
    let mut p = Project::open(&path).unwrap();
    let Workspace {
        mut document,
        workflow,
        ..
    } = p.load_scene().unwrap().unwrap();
    document.checkout(0, 18).unwrap();
    let before = observe(&mut document);
    p.save_scene(&document, &workflow).unwrap();
    drop((p, document));
    let mut d = Project::open(&path)
        .unwrap()
        .load_scene()
        .unwrap()
        .unwrap()
        .document;
    assert_eq!(before, observe(&mut d));
    assert_eq!(d.references()[&MERGED].instances, 1);
    assert!(d.undo().unwrap() && d.redo().unwrap());
    assert_eq!(before, observe(&mut d));
}

#[test]
fn history_scale() {
    let tmp = tempfile::tempdir().unwrap();
    let mut lengths = vec![];
    for n in [8, 32768] {
        let path = tmp.path().join(format!("{n}.pensieve"));
        let mut p = Project::create(&path, "scale", "Scale").unwrap();
        let points = Arc::new(AssetPoints::fresh(AssetId(1), model(n)).unwrap());
        let index = p
            .save_gaussian_asset(&points, Default::default(), 4096)
            .unwrap();
        let mut d = Document::new(
            Scene {
                nodes: vec![Node::new(
                    1,
                    None,
                    "cloud",
                    Kind::Instance(Instance::new(index.version)),
                )],
                ..Default::default()
            },
            [points],
        )
        .unwrap();
        d.select(1, [StablePointId(2)].into()).unwrap();
        let node = ModifierNode::new(
            ModifierId(9),
            Modifier::OpacityAdjustment(pensieve_editor::OpacityAdjustment::new(0.5, 0.).unwrap()),
        );
        d.modify(ModifierAdjustment::Add {
            target: d.target(1).unwrap(),
            node,
            merge_key: None,
        })
        .unwrap();
        p.save_scene(&d, &Workflow::default()).unwrap();
        let bytes = fs::read(path.join(HISTORY)).unwrap();
        println!(
            "SCALE n={n} chunks={} history={} sha={}",
            index.chunks.iter().map(|c| c.bytes).sum::<u64>(),
            bytes.len(),
            sha(&bytes)
        );
        lengths.push(bytes);
    }
    assert_eq!(lengths[0], lengths[1]);
}

fn seal(root: &Path, file: &str, bytes: &[u8]) {
    fs::write(root.join(file), bytes).unwrap();
    let column = if file == MAIN { "scene" } else { "history" };
    rusqlite::Connection::open(root.join("project.db"))
        .unwrap()
        .execute(
            &format!("UPDATE scene_snapshot SET {column}=?"),
            [Sha256::digest(bytes).to_vec()],
        )
        .unwrap();
}

fn rejected(root: &Path, case: &str, reason: &str) {
    let before = fs::read(root.join("project.db")).unwrap();
    for _ in 0..2 {
        let e = Project::open(root).unwrap_err().to_string();
        assert!(e.contains(reason), "{case}: {e} expected {reason}");
    }
    assert_eq!(before, fs::read(root.join("project.db")).unwrap());
    println!("REJECT {case} reason={reason} retries=2 db_changes=0");
}

#[test]
fn invalid_publications_are_atomic() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("case.pensieve");
    let (p, mut d, w, _) = fixture(&root);
    let original = observe(&mut d);
    let mut short = p.run("10").unwrap();
    short.config.max_steps = 1;
    short.metrics.clear();
    short.evaluations.clear();
    let mut p = p;
    assert!(matches!(
        p.save_run(&short),
        Err(ProjectError::Invalid(
            "run would invalidate retrain baseline"
        ))
    ));
    assert_eq!(p.run("10").unwrap().config.max_steps, 8);
    drop(p);
    for (file, kind) in [(MAIN, "scene"), (HISTORY, "history")] {
        let path = root.join(file);
        let bytes = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        rejected(&root, "absent", &format!("missing {kind}"));
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        rejected(&root, "truncated", &format!("{kind} JSON"));
        fs::write(&path, [0xff, 0xfe]).unwrap();
        rejected(&root, "malformed", &format!("{kind} JSON"));
        fs::write(&path, [bytes.as_slice(), b" "].concat()).unwrap();
        rejected(&root, "digest", &format!("{kind} checksum"));
        #[cfg(unix)]
        {
            fs::remove_file(&path).unwrap();
            let outside = tmp.path().join("outside");
            fs::write(&outside, &bytes).unwrap();
            std::os::unix::fs::symlink(&outside, &path).unwrap();
            rejected(&root, "file-link", &format!("unsafe {kind} file"));
            assert_eq!(fs::read(outside).unwrap(), bytes);
            fs::remove_file(&path).unwrap();
        }
        fs::write(&path, &bytes).unwrap();
    }
    let db = root.join("project.db");
    let db_bytes = fs::read(&db).unwrap();
    for (change, reason) in [
        ("DROP TABLE scene_snapshot", "unindexed scene or history"),
        ("DELETE FROM scene_snapshot", "empty scene index"),
        (
            "INSERT INTO scene_snapshot SELECT * FROM scene_snapshot",
            "duplicate scene index",
        ),
        (
            "CREATE TRIGGER tamper AFTER DELETE ON scene_snapshot BEGIN DELETE FROM project; END",
            "scene index schema",
        ),
    ] {
        rusqlite::Connection::open(&db)
            .unwrap()
            .execute_batch(change)
            .unwrap();
        rejected(&root, change, reason);
        fs::write(&db, &db_bytes).unwrap();
    }
    let manifest = root.join("assets/gaussian-30-0-0/manifest.json");
    let digest = manifest.with_extension("sha256");
    let original_manifest = fs::read(&manifest).unwrap();
    let mut forged: AssetIndex = serde_json::from_slice(&original_manifest).unwrap();
    forged.lineage.sources[0].inherited[0].1 = StablePointId(2);
    let bytes = serde_json::to_vec_pretty(&forged).unwrap();
    fs::write(&manifest, &bytes).unwrap();
    fs::write(&digest, sha(&bytes)).unwrap();
    rejected(
        &root,
        "wrong source ID with valid asset checksum",
        "merge lineage",
    );
    fs::write(&manifest, &original_manifest).unwrap();
    fs::write(&digest, sha(&original_manifest)).unwrap();

    // Reseal intentionally to exercise semantic admission beyond the digest.
    for (file, from, to, reason) in [
        (
            MAIN,
            r#""format_version":1"#,
            r#""format_version":9"#,
            "scene version",
        ),
        (
            HISTORY,
            r#""format_version":1"#,
            r#""format_version":9"#,
            "history version",
        ),
        (
            MAIN,
            r#""project_id":"case""#,
            r#""project_id":"other""#,
            "wrong scene project",
        ),
        (
            MAIN,
            r#""active_run":"20""#,
            r#""active_run":"404""#,
            "workflow run",
        ),
        (
            MAIN,
            r#""active_run":"20""#,
            r#""active_run":"../20""#,
            "invalid record id",
        ),
        (
            MAIN,
            r#""dataset":"photos""#,
            r#""dataset":"/tmp/photos""#,
            "invalid record id",
        ),
        (
            MAIN,
            r#""dataset":"photos""#,
            r#""dataset":"absent""#,
            "workflow dataset",
        ),
        (
            MAIN,
            r#""source_run":10"#,
            r#""source_run":11"#,
            "retrain baseline",
        ),
        (
            MAIN,
            r#""source_rows":[0,1"#,
            r#""source_rows":[0,99"#,
            "retrain row",
        ),
        (
            MAIN,
            r#""parent":70"#,
            r#""parent":77"#,
            "node identity or parent",
        ),
        (
            MAIN,
            r#""parent":90"#,
            r#""parent":70"#,
            "node identity or parent",
        ),
        (MAIN, r#""camera":10"#, r#""camera":11"#, "active camera"),
        (MAIN, "[10,11,10]", "[10,8,10]", "animation camera path"),
        (
            MAIN,
            r#""clip":[0.1,100.0]"#,
            r#""clip":[1.0,0.0]"#,
            "camera clip",
        ),
        (
            MAIN,
            r#""Roof":[1,5]"#,
            r#""Roof":[1,45]"#,
            "selection reference",
        ),
        (
            MAIN,
            r#""opacity":191"#,
            r#""opacity":190"#,
            "scene differs",
        ),
        (
            HISTORY,
            r#""asset":30"#,
            r#""asset":31"#,
            "scene asset version",
        ),
        (
            HISTORY,
            r#""instance":8"#,
            r#""instance":99"#,
            "missing node",
        ),
        (
            HISTORY,
            r#""instance":20"#,
            r#""instance":5"#,
            "edit target",
        ),
        (
            HISTORY,
            r#""branch":1"#,
            r#""branch":3"#,
            "selected history branch",
        ),
        (
            HISTORY,
            r#""cursor":20"#,
            r#""cursor":18"#,
            "history cursor",
        ),
        (
            HISTORY,
            r#""cursor":20"#,
            r#""cursor":99"#,
            "history cursor",
        ),
        (HISTORY, r#""parent":0"#, r#""parent":1"#, "history parent"),
        (HISTORY, "[19,21]", "[21,21]", "history branch tips"),
        (
            HISTORY,
            r#""added_ids":[1,5]"#,
            r#""added_ids":[1,50]"#,
            "delta identity",
        ),
        (
            HISTORY,
            r#""before_stack_enabled":true"#,
            r#""before_stack_enabled":false"#,
            "delta observations",
        ),
        (
            HISTORY,
            r#""before_positions":[[4,3]]"#,
            r#""before_positions":[[4,2]]"#,
            "delta observations",
        ),
        (
            HISTORY,
            r#""inputs":[[3,"#,
            r#""inputs":[[4,"#,
            "merge participants",
        ),
    ] {
        let original = fs::read_to_string(root.join(file)).unwrap();
        let changed = original.replacen(from, to, 1);
        assert_ne!(changed, original, "{from}");
        seal(&root, file, changed.as_bytes());
        rejected(&root, to, reason);
        seal(&root, file, original.as_bytes());
    }
    #[cfg(unix)]
    for dir in [
        "history",
        "scenes",
        "cache",
        "exports",
        "training/runs",
        "assets/gaussian-30-0-0",
    ] {
        let path = root.join(dir);
        let outside = tmp.path().join("outside-dir");
        fs::rename(&path, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &path).unwrap();
        let reason = match dir {
            "training/runs" => "workflow run",
            "assets/gaussian-30-0-0" => "scene asset version",
            _ => "expected real project subdirectory",
        };
        rejected(&root, dir, reason);
        fs::remove_file(&path).unwrap();
        fs::rename(outside, &path).unwrap();
    }
    for (dir, reason) in [
        ("training/runs/10", "workflow run"),
        ("assets/gaussian-7-0-1", "scene asset version"),
        ("assets/gaussian-30-0-0", "scene asset version"),
    ] {
        let path = root.join(dir);
        let outside = tmp.path().join("away");
        fs::rename(&path, &outside).unwrap();
        rejected(&root, dir, reason);
        fs::rename(outside, &path).unwrap();
    }
    let mut p = Project::open(&root).unwrap();
    let mut bad = w.clone();
    bad.active_run = Some("../other".into());
    assert!(p.save_scene(&d, &bad).is_err());
    let mut loaded = p.load_scene().unwrap().unwrap();
    assert_eq!(loaded.workflow, w);
    assert_eq!(observe(&mut loaded.document), original);
    let before = d.history().clone();
    assert!(d.checkout(0, 20).is_err());
    assert!(d.select(5, [StablePointId(1)].into()).is_err());
    assert_eq!(d.history(), &before);
    assert_eq!(observe(&mut d), original);
    p.save_scene(&d, &w).unwrap();
    drop(p);
    assert_eq!(
        observe(
            &mut Project::open(&root)
                .unwrap()
                .load_scene()
                .unwrap()
                .unwrap()
                .document
        ),
        original
    );
}
