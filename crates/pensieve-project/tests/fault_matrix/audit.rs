//! Cold observations. Derive the disk graph independently from SQL, raw
//! directory contents and the editor returned by the normal open path.
use super::*;
use crate::{AssetIndex, Metadata};
use pensieve_scene::PointVersion;

pub(super) fn read(path: impl AsRef<Path>) -> Vec<u8> {
    fs::read(path).unwrap()
}

type Tree = BTreeMap<String, Vec<u8>>;

pub(super) fn bytes(path: &Path) -> Tree {
    let mut files = Tree::new();
    let mut todo = vec![path.to_owned()];
    while let Some(dir) = todo.pop() {
        for item in fs::read_dir(dir).unwrap() {
            let entry = item.unwrap();
            let p = entry.path();
            let name = p.strip_prefix(path).unwrap().to_str().unwrap().to_owned();
            if entry.file_type().unwrap().is_dir() {
                files.insert(format!("{name}/"), vec![]);
                todo.push(p);
            } else {
                assert!(entry.file_type().unwrap().is_file());
                files.insert(name, read(p));
            }
        }
    }
    files
}

pub(super) fn digest(tree: &Tree) -> String {
    let hashes: BTreeMap<_, _> = tree.iter().map(|(k, v)| (k, fixture::sha(v))).collect();
    fixture::sha(serde_json::to_vec(&hashes).unwrap())
}

fn database(path: &Path) -> (Connection, String) {
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let result: String = db
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .unwrap();
    assert_eq!(result, "ok");
    (db, result)
}

fn hex(hash: [u8; 32]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

fn asset(v: PointVersion) -> String {
    format!("assets/gaussian-{}-{}-{}", v.asset.0, v.topology, v.data)
}

pub(super) fn closure(path: &Path) -> Value {
    let (p, ws) = Project::open_workspace_read_only(path).unwrap();
    let ws = ws.unwrap();
    let tree = bytes(path);
    let metadata: Metadata = serde_json::from_slice(&tree["project.json"]).unwrap();
    assert_eq!(&metadata, p.metadata());
    assert!(path.ends_with(format!("{}.pensieve", metadata.revision)));
    let (db, integrity) = database(&path.join("project.db"));
    let row: (String, String, i64) = db
        .query_row("SELECT project_id,name,revision FROM project", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    assert_eq!(
        (&row.0, &row.1, row.2),
        (&metadata.project_id, &metadata.name, metadata.revision)
    );
    let indexed = db
        .prepare("SELECT path,sha256 FROM generation_files")
        .unwrap()
        .query_map([], |r| Ok((r.get::<_, String>(0)?, hex(r.get(1)?))))
        .unwrap()
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()
        .unwrap();
    let files: BTreeMap<_, _> = tree
        .iter()
        .filter(|(k, _)| !k.ends_with('/') && *k != "project.db")
        .map(|(k, v)| (k.clone(), fixture::sha(v)))
        .collect();
    assert_eq!(files, indexed);
    let (scene, history) = db
        .query_row("SELECT scene,history FROM scene_snapshot", [], |r| {
            Ok((hex(r.get(0)?), hex(r.get(1)?)))
        })
        .unwrap();
    assert_eq!(scene, files[fixture::MAIN]);
    assert_eq!(history, files[fixture::HISTORY]);

    let doc = &ws.document;
    let timeline = doc.history();
    let main: Value = serde_json::from_slice(&tree[fixture::MAIN]).unwrap();
    let commands: Value = serde_json::from_slice(&tree[fixture::HISTORY]).unwrap();
    assert_eq!(main["project_id"], metadata.project_id);
    assert_eq!(
        &serde_json::from_value::<pensieve_editor::document::Scene>(main["root"].clone()).unwrap(),
        doc.root()
    );
    assert_eq!(
        &serde_json::from_value::<pensieve_editor::document::Scene>(main["current"].clone())
            .unwrap(),
        doc.live().scene()
    );
    assert_eq!(main["workflow"], json!(ws.workflow));
    assert_eq!(
        &serde_json::from_value::<pensieve_editor::document::Timeline>(
            commands["timeline"].clone()
        )
        .unwrap(),
        timeline
    );
    let refs: Vec<_> = doc
        .references()
        .into_iter()
        .map(|(v, n)| json!([v, n.instances, n.history]))
        .collect();
    let mut versions: BTreeSet<_> = doc
        .root()
        .versions()
        .chain(doc.live().scene().versions())
        .collect();
    let edges: Vec<_> = timeline
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let targets = e.change.versions();
            versions.extend(&targets);
            json!([i + 1, e.parent, targets])
        })
        .collect();
    versions.insert(ws.workflow.retrain.as_ref().unwrap().baseline.version);
    let mut blocks = BTreeSet::new();
    let mut assets = BTreeMap::new();
    for v in p.gaussian_versions().unwrap() {
        let dir = asset(v);
        let raw = &tree[&format!("{dir}/manifest.json")];
        let index: AssetIndex = serde_json::from_slice(raw).unwrap();
        assert_eq!(
            tree[&format!("{dir}/manifest.sha256")],
            fixture::sha(raw).as_bytes()
        );
        assert_eq!(index, p.gaussian_asset(v).unwrap().index);
        let mut rows = 0;
        for c in &index.chunks {
            let name = format!("{}/{}", asset(c.owner), c.file);
            assert_eq!(c.start, rows);
            rows += c.count;
            assert_eq!(c.bytes, tree[&name].len() as u64);
            assert_eq!(c.sha256, files[&name]);
            blocks.insert(name);
        }
        assert_eq!(rows, index.point_count);
        assets.insert(dir, index);
    }
    let physical: BTreeSet<_> = files
        .keys()
        .filter(|k| k.starts_with("assets/") && k.ends_with(".bin"))
        .cloned()
        .collect();
    assert_eq!(blocks, physical);
    loop {
        let old = versions.len();
        for v in versions.clone() {
            let lineage = &assets[&asset(v)].lineage;
            versions.extend(lineage.parent_version);
            versions.extend(lineage.sources.iter().map(|s| s.version));
        }
        if old == versions.len() {
            break;
        }
    }
    assert_eq!(versions, ws.protected);
    let mut datasets = BTreeMap::new();
    for id in p.dataset_ids().unwrap() {
        let dataset = p.dataset(&id).unwrap();
        let index = dataset.index();
        for item in &index.references {
            for file in std::iter::once(&item.image).chain(item.mask.as_ref()) {
                assert_eq!(
                    fixture::sha(read(index.root.join(&file.relative))),
                    hex(file.sha256)
                );
            }
        }
        datasets.insert(id, json!(index));
    }
    let mut runs = BTreeMap::new();
    for id in p.run_ids().unwrap() {
        let run = p.run(&id).unwrap();
        let prefix = format!("training/runs/{id}");
        let (metrics, ok) = database(&path.join(&prefix).join("metrics.db"));
        let config = metrics
            .query_row("SELECT config_sha256 FROM snapshot", [], |r| {
                Ok(hex(r.get(0)?))
            })
            .unwrap();
        assert_eq!(config, files[&format!("{prefix}/config.json")]);
        assert!(datasets.contains_key(&run.config.dataset_id));
        assert_eq!(
            run,
            ws.runs
                .iter()
                .find(|r| r.config.run_id == id)
                .unwrap()
                .clone()
        );
        runs.insert(id,json!({"integrity":ok,"config":run.config,"metrics":run.metrics.len(),"evals":run.evaluations.len()}));
    }
    json!({"metadata":metadata,"database":fixture::sha(&tree["project.db"]),"integrity":integrity,
        "files":files,"tree":digest(&tree),"indexed_count":indexed.len(),"scene":scene,"history":history,
        "workflow":ws.workflow,"tips":timeline.tips,"cursor":timeline.cursor,"branch":timeline.branch,
        "references":refs,"commands":edges,"protected":versions,"assets":assets,"blocks":blocks,
        "datasets":datasets,"runs":runs})
}

fn pointer(raw: &[u8]) -> Pointer {
    let p: Pointer = serde_json::from_slice(raw).unwrap();
    let fields = (p.publication, &p.project_id, &p.current, &p.previous);
    let body = serde_json::to_vec(&(fields, p.recovery.as_ref().unwrap())).unwrap();
    assert_eq!(hex(p.checksum), fixture::sha(body));
    assert_eq!(raw, serde_json::to_vec(&p).unwrap());
    p
}

fn proof(data: &[u8]) -> &[u8] {
    let (header, checksum) = data.split_at(data.len() - 32);
    assert_eq!(checksum, &Sha256::digest(header)[..]);
    header.strip_prefix(b"PENSIEVE-CONFIRMED-1\n").unwrap()
}

fn collect(root: &Path) -> Value {
    let before = bytes(root.parent().unwrap());
    match Project::collect_garbage(root) {
        Ok(c) => {
            assert!(c.retained_blocks >= 14 && c.protected_versions >= 3);
            json!({"removed":c.generations,"stages":c.stages,"pointers":c.pointers,
                "retained_blocks":c.retained_blocks,"versions":c.protected_versions})
        }
        Err(e) => {
            assert!(
                before == bytes(root.parent().unwrap()),
                "partial collection"
            );
            json!({"refused":e.to_string()})
        }
    }
}

pub(super) fn cold(root: &Path) {
    let dir = root.parent().unwrap();
    let original = bytes(dir);
    let raw = read(root.join("project.json"));
    let witness = fs::read(root.join(PROOF)).ok();
    let disk = json!({"tree":digest(&original),"entry":fixture::sha(&raw),
        "proof":witness.as_ref().map(fixture::sha)});
    let startup = Project::startup(root).unwrap();
    let opened = Project::open_workspace_read_only(root);
    match startup {
        Startup::Ready {
            current,
            previous,
            previous_error,
            interrupted,
        } => {
            let (project, ws) = opened.unwrap();
            assert_eq!(&current, project.metadata());
            assert!(previous_error.is_none() && project.previous_error().is_none());
            let prior = previous.unwrap().revision;
            let p = pointer(&raw);
            let lineage = p.recovery.as_ref().unwrap();
            assert_eq!(lineage.previous_save.unwrap().source, Source::Manual);
            assert_eq!(lineage.current_save.unwrap().source, Source::Auto);
            assert_eq!(p.project_id, current.project_id);
            assert_eq!(p.current.generation, current.revision);
            assert_eq!(lineage.high_water, current.revision);
            let Some(super::super::Previous::Snapshot(t)) = &p.previous else {
                panic!("missing stable predecessor")
            };
            assert_eq!((prior, t.generation), (1, 1));
            if let Some(w) = &witness {
                assert_eq!(proof(w), raw);
            }
            let actual = closure(&generation(root, current.revision));
            let stable = closure(&generation(root, prior));
            assert_eq!(actual["database"], hex(p.current.database_sha256));
            assert_eq!(stable["database"], hex(t.database_sha256));
            assert_eq!(actual["workflow"], json!(ws.unwrap().workflow));
            assert!(original == bytes(dir), "silent open mutation");
            emit(
                json!({"visible":current.revision.to_string(),"closure":actual,"previous":stable,
                "pointer":p,"disk":disk,"interrupted":format!("{interrupted:?}")}),
            );
            drop(project);
            let gc = collect(root);
            assert_eq!(closure(&generation(root, current.revision)), actual);
            assert_eq!(Project::open(root).unwrap().metadata(), &current);
            if env::var("P175_POINT").unwrap() == "RootSync" {
                let mut following = vec![];
                // Even a missing witness must not promote an auto snapshot
                // into the protected manual slot on subsequent autosaves.
                let mut editor = Project::open(root).unwrap().into_editor().unwrap();
                for id in [4, 5] {
                    save(&mut editor, &format!("auto-{id}"), Source::Auto);
                    let entry = pointer(&read(root.join("project.json")));
                    assert_eq!(entry.current.generation, id);
                    assert_eq!(entry.previous, p.previous);
                    assert_eq!(closure(&generation(root, prior)), stable);
                    following.push(closure(&generation(root, id)));
                }
                drop(editor);
                let after = collect(root);
                assert_eq!(after["removed"], 4);
                assert_eq!(Project::open(root).unwrap().metadata().revision, 5);
                emit(json!({"following":following,"after_autosaves":after}));
            }
            emit(json!({"collection":gc}));
        }
        Startup::Fallback(choice) => {
            let err = opened.unwrap_err().to_string();
            let p = pointer(proof(witness.as_ref().unwrap()));
            assert_eq!(p.current.generation, 3);
            let candidate = closure(&choice.path);
            assert_eq!(choice.candidate.revision, 1);
            assert_eq!(choice.path, generation(root, 1));
            assert!(!choice.reason.is_empty());
            assert!(original == bytes(dir), "silent fallback");
            emit(
                json!({"visible":"fallback","diagnosis":choice.reason,"open_error":err,"disk":disk,
                "proof_pointer":p,"candidate":choice.candidate,"closure":candidate}),
            );
            choice.apply().unwrap();
            assert!(choice.apply().is_err());
            let project = Project::open(root).unwrap();
            assert_eq!(project.metadata(), &choice.candidate);
            let recovered = closure(&generation(root, project.metadata().revision));
            let mut editor = project.into_editor().unwrap();
            save(&mut editor, "after recovery", Source::Auto);
            drop(editor);
            let next = Project::open(root).unwrap();
            assert_eq!(next.metadata().revision, 4);
            assert_eq!(next.metadata().name, "after recovery");
            drop(next);
            let resaved = closure(&generation(root, 4));
            let gc = collect(root);
            assert_eq!(closure(&generation(root, 4)), resaved);
            assert_eq!(Project::open(root).unwrap().metadata().revision, 4);
            emit(json!({"recovered":recovered,"resaved":resaved,"collection":gc}));
        }
        Startup::ReadOnly(d) => {
            let err = opened.unwrap_err().to_string();
            assert!(!d.current.is_empty() && !d.previous.is_empty());
            assert!(Project::open(root).is_err());
            assert!(original == bytes(dir), "refusal changed disk");
            emit(
                json!({"visible":"read_only","diagnosis":[d.current,d.previous],"open_error":err,"disk":disk}),
            );
        }
    }
}
