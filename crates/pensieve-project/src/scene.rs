//! A scene and its redo tree are one publication. No path in either file
//! is interpreted as a filename. Only catalog IDs cross the storage boundary.
use crate::{
    FORMAT_VERSION, Project,
    ProjectError::Invalid,
    Result, Run,
    index::{self, sqlite},
    records, storage,
};
use pensieve_editor::document::{Baseline, Document, Lineage, Scene, Timeline};
use pensieve_scene::{AssetPoints, PointVersion};
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, Write},
    path::Path,
    sync::Arc,
};

const SCENE: &str = "scenes/main.json";
const HISTORY: &str = "history/commands.json";
const SCHEMA: &str = "CREATE TABLE scene_snapshot (scene BLOB NOT NULL, history BLOB NOT NULL)";
const VERSION: u32 = 1;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stage {
    #[default]
    Inspect,
    Reconstruct,
    Train,
    Edit,
    Animate,
    Deliver,
}

/// Verified #162 parent checkpoint and branch provenance, detached from
/// any GPU, optimizer, external checkpoint path or export directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retrain {
    pub run: u64,
    pub baseline: Baseline,
    pub lineage: Lineage,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workflow {
    pub stage: Stage,
    pub dataset: Option<String>,
    pub active_run: Option<String>,
    pub retrain: Option<Retrain>,
}

#[derive(Debug)]
pub struct Workspace {
    pub document: Document,
    pub workflow: Workflow,
    /// Active first, followed by all parents in order.
    pub runs: Vec<Run>,
    /// GC roots and their #169 dependency closure, including inactive branches.
    pub protected: BTreeSet<PointVersion>,
    /// Additional pins from the persisted lineage graph, counted separately
    /// from the editable document's live instance and history references.
    pub lineage_pins: BTreeMap<PointVersion, usize>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Main {
    format_version: u32,
    project_id: String,
    workflow: Workflow,
    root: Scene,
    current: Scene,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    format_version: u32,
    timeline: Timeline,
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|_| Invalid("scene encoding"))
}

fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl Retrain {
    fn check(&self, runs: &[Run], points: &AssetPoints) -> Result<()> {
        let seal = &self.baseline;
        let info = &self.lineage;
        let Some([child, parent]) = runs.get(..2) else {
            return Err(Invalid("missing retrain parent"));
        };
        if child.config.run_id != self.run.to_string()
            || parent.config.run_id != seal.source_run.to_string()
            || seal.step > parent.config.max_steps
            || seal.version.data != u64::from(seal.step)
            || seal.version.topology != 0
            || points.version() != seal.version
            || checksum(&encode(seal)?) != info.baseline_sha256
        {
            return Err(Invalid("retrain baseline"));
        }
        for hash in [
            &seal.source_record_sha256,
            &seal.checkpoint_sha256,
            &info.history_sha256,
            &info.stack_sha256,
            &info.bake_sha256,
        ] {
            if hash.len() != 64
                || !hash
                    .bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            {
                return Err(Invalid("retrain digest"));
            }
        }
        let p = points.parameters();
        let mut hash = Sha256::new();
        hash.update((p.len() as u64).to_le_bytes());
        hash.update((p.sh_count() as u64).to_le_bytes());
        for values in [p.transforms(), p.sh(), p.opacity_logits()] {
            for v in values {
                hash.update(v.to_le_bytes());
            }
        }
        let mut ids = Sha256::new();
        for id in points
            .history()
            .last()
            .ok_or(Invalid("retrain snapshot"))?
            .ids()
        {
            ids.update(id.0.to_le_bytes());
        }
        if format!("{:x}", hash.finalize()) != seal.parameter_sha256
            || <[u8; 32]>::from(ids.finalize()) != seal.ids_sha256
        {
            return Err(Invalid("retrain source"));
        }
        let rows = &info.source_rows;
        let stable = rows
            .iter()
            .map(|&row| {
                points
                    .point_at(seal.version, row)
                    .map(|p| p.id)
                    .map_err(|_| Invalid("retrain row"))
            })
            .collect::<Result<Vec<_>>>()?;
        if rows.is_empty()
            || !rows.windows(2).all(|pair| pair[0] < pair[1])
            || checksum(&encode(&(rows, stable))?) != info.mapping_sha256
        {
            return Err(Invalid("retrain mapping"));
        }
        Ok(())
    }
}

fn optional_file(path: &Path, unsafe_file: &'static str) -> Result<Option<Vec<u8>>> {
    match path.symlink_metadata() {
        Ok(m) if m.is_file() => Ok(Some(fs::read(path)?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
        _ => Err(Invalid(unsafe_file)),
    }
}

// Require our exact table and reject triggers or views before modifying a copy.
fn indexed(conn: &Connection) -> Result<bool> {
    let schema: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE name='scene_snapshot' COLLATE NOCASE",
            [],
            |r| r.get(0),
        )
        .optional()
        .map_err(sqlite)?;
    let Some(sql) = schema else { return Ok(false) };
    let triggers: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master
         WHERE type='trigger' AND tbl_name='scene_snapshot' COLLATE NOCASE",
            [],
            |r| r.get(0),
        )
        .map_err(sqlite)?;
    if sql != SCHEMA || triggers != 0 {
        return Err(Invalid("scene index schema"));
    }
    Ok(true)
}

fn read_pair(root: &Path) -> Result<Option<(Main, Timeline)>> {
    let conn = index::standalone(root, "project.db")?;
    let scene = optional_file(&root.join(SCENE), "unsafe scene file")?;
    let history = optional_file(&root.join(HISTORY), "unsafe history file")?;
    if !indexed(&conn)? {
        if scene.is_some() || history.is_some() {
            return Err(Invalid("unindexed scene or history"));
        }
        return Ok(None);
    }
    let scene = scene.ok_or(Invalid("missing scene"))?;
    let history = history.ok_or(Invalid("missing history"))?;
    let mut stmt = conn
        .prepare("SELECT scene,history FROM scene_snapshot")
        .map_err(sqlite)?;
    let mut rows = stmt.query([]).map_err(sqlite)?;
    let row = rows
        .next()
        .map_err(sqlite)?
        .ok_or(Invalid("empty scene index"))?;
    let a: Vec<u8> = row.get(0).map_err(sqlite)?;
    let b: Vec<u8> = row.get(1).map_err(sqlite)?;
    if rows.next().map_err(sqlite)?.is_some() {
        return Err(Invalid("duplicate scene index"));
    }
    let main: Main = serde_json::from_slice(&scene).map_err(|_| Invalid("scene JSON"))?;
    let commands: History =
        serde_json::from_slice(&history).map_err(|_| Invalid("history JSON"))?;
    if main.format_version != VERSION {
        return Err(Invalid("scene version"));
    }
    if commands.format_version != VERSION {
        return Err(Invalid("history version"));
    }
    if a[..] != Sha256::digest(&scene)[..] {
        return Err(Invalid("scene checksum"));
    }
    if b[..] != Sha256::digest(&history)[..] {
        return Err(Invalid("history checksum"));
    }
    if encode(&main)? != scene {
        return Err(Invalid("noncanonical scene"));
    }
    if encode(&commands)? != history {
        return Err(Invalid("noncanonical history"));
    }
    Ok(Some((main, commands.timeline)))
}

fn write_pair(
    root: &Path,
    main: &Main,
    history: &History,
    index_files: impl FnOnce(&Connection) -> Result<()>,
) -> Result<()> {
    let mut conn =
        Connection::open_with_flags(root.join("project.db"), OpenFlags::SQLITE_OPEN_READ_WRITE)
            .map_err(sqlite)?;
    let tx = conn.transaction().map_err(sqlite)?;
    if indexed(&tx)? {
        tx.execute("DELETE FROM scene_snapshot", [])
            .map_err(sqlite)?;
        for name in [SCENE, HISTORY] {
            fs::remove_file(root.join(name))?;
        }
    } else {
        tx.execute_batch(SCHEMA).map_err(sqlite)?;
    }
    let mut digests = vec![];
    for (name, bytes) in [(SCENE, encode(main)?), (HISTORY, encode(history)?)] {
        let path = root.join(name);
        let mut f = File::create_new(&path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        File::open(path.parent().unwrap())?.sync_all()?;
        digests.push(Sha256::digest(&bytes).to_vec());
        #[cfg(test)]
        if FAIL_AFTER_SCENE.take() {
            return Err(Invalid("injected after scene write"));
        }
    }
    tx.execute(
        "INSERT INTO scene_snapshot VALUES(?1,?2)",
        [&digests[0], &digests[1]],
    )
    .map_err(sqlite)?;
    index_files(&tx)?;
    tx.commit().map_err(sqlite)?;
    conn.close().map_err(|(_, e)| sqlite(e))?;
    File::open(root.join("project.db"))?.sync_all()?;
    Ok(())
}

impl Project {
    pub(super) fn validate_run_update(&self, run: &Run) -> Result<()> {
        if let Some((main, _)) = read_pair(&self.root)?
            && let Some(r) = main.workflow.retrain
            && run.config.run_id == r.baseline.source_run.to_string()
            && run.config.max_steps < r.baseline.step
        {
            return Err(Invalid("run would invalidate retrain baseline"));
        }
        Ok(())
    }

    fn resolve_workflow(&self, w: &Workflow) -> Result<Vec<Run>> {
        if let Some(id) = &w.dataset {
            records::check_id(id)?;
            self.dataset(id).map_err(|_| Invalid("workflow dataset"))?;
        }
        if w.stage == Stage::Train && w.active_run.is_none() {
            return Err(Invalid("training without run"));
        }
        let mut runs = vec![];
        let mut next = w.active_run.as_deref();
        while let Some(id) = next {
            records::check_id(id)?;
            let run = self
                .run(id)
                .map_err(|_| Invalid("workflow run or parent"))?;
            if runs.is_empty() && Some(&run.config.dataset_id) != w.dataset.as_ref() {
                return Err(Invalid("workflow run dataset"));
            }
            runs.push(run);
            next = runs.last().unwrap().config.parent_run.as_deref();
        }
        Ok(runs)
    }

    fn mount(&self, main: Main, history: Timeline) -> Result<Workspace> {
        if main.project_id != self.metadata.project_id {
            return Err(Invalid("wrong scene project"));
        }
        let runs = self.resolve_workflow(&main.workflow)?;
        let mut roots: BTreeSet<_> = main.root.versions().collect();
        for entry in &history.entries {
            roots.extend(entry.change.versions());
        }
        let mut pending: Vec<_> = roots.iter().copied().collect();
        let mut lineage_pins = BTreeMap::new();
        if let Some(r) = &main.workflow.retrain {
            lineage_pins.insert(r.baseline.version, 1);
            pending.push(r.baseline.version);
        }
        let mut protected = BTreeSet::new();
        let mut sources = BTreeMap::new();
        let mut points = vec![];
        while let Some(version) = pending.pop() {
            if !protected.insert(version) {
                continue;
            }
            let asset = self
                .gaussian_asset(version)
                .map_err(|_| Invalid("scene asset version"))?;
            let lineage = asset.index.lineage;
            let dependencies: BTreeSet<_> = lineage
                .parent_version
                .into_iter()
                .chain(lineage.sources.iter().map(|s| s.version))
                .collect();
            for dependency in dependencies {
                pending.push(dependency);
                *lineage_pins.entry(dependency).or_default() += 1;
            }
            if let Some(r) = &main.workflow.retrain
                && r.baseline.version == version
            {
                r.check(&runs, &asset.points)?;
            }
            if roots.contains(&version) {
                sources.insert(version, lineage.sources);
                points.push(Arc::new(asset.points));
            }
        }
        let document = Document::restore_checked(main.root, history, points, |m, map| {
            let inputs: BTreeMap<_, _> = m.inputs.iter().copied().collect();
            let mut expected: BTreeMap<_, Vec<_>> = inputs.values().map(|&v| (v, vec![])).collect();
            for i in 1..=map.count() {
                let target = pensieve_scene::StablePointId(map.retired() + i as u64);
                let p = map.source(target).ok_or("merge source")?;
                let version = inputs.get(&p.instance.0).ok_or("unknown merge source")?;
                expected
                    .get_mut(version)
                    .ok_or("missing merge input")?
                    .push((target, p.stable));
            }
            let mut actual = BTreeMap::new();
            for mut s in sources.remove(&m.output).ok_or("missing merge asset")? {
                s.inherited.sort_unstable();
                actual.insert(s.version, s.inherited);
            }
            if actual != expected {
                return Err("merge lineage");
            }
            Ok(())
        })
        .map_err(Invalid)?;
        let current = main.current.canonicalize().map_err(Invalid)?;
        if encode(document.live().scene())? != encode(&current)? {
            return Err(Invalid("scene differs from history cursor"));
        }
        Ok(Workspace {
            document,
            workflow: main.workflow,
            runs,
            protected,
            lineage_pins,
        })
    }

    pub fn load_scene(&self) -> Result<Option<Workspace>> {
        self.revalidate()?;
        if self.metadata.format_version != FORMAT_VERSION {
            return Err(Invalid("migrate before loading scene"));
        }
        read_pair(&self.root)?
            .map(|(main, h)| self.mount(main, h))
            .transpose()
    }

    pub fn save_scene(&mut self, document: &Document, workflow: &Workflow) -> Result<()> {
        self.require_writable()?;
        if self.metadata.format_version != FORMAT_VERSION {
            return Err(Invalid("migrate before editing"));
        }
        read_pair(&self.root)?;
        let stage = storage::stage(&self.root)?;
        storage::copy_tree(&self.root, stage.path())?;
        self.stage_scene(stage.path(), document, workflow, |_| Ok(()))?;
        let mut next = self.metadata.clone();
        next.revision = next
            .revision
            .checked_add(1)
            .ok_or(Invalid("revision overflow"))?;
        index::write(stage.path(), &next, index::Change::Rename)?;
        self.exchange(stage, next)
    }

    pub(super) fn stage_scene(
        &self,
        path: &Path,
        document: &Document,
        workflow: &Workflow,
        index_files: impl FnOnce(&Connection) -> Result<()>,
    ) -> Result<()> {
        let main = Main {
            format_version: VERSION,
            project_id: self.metadata.project_id.clone(),
            workflow: workflow.clone(),
            root: document.root().clone(),
            current: document.live().scene().clone(),
        };
        let history = History {
            format_version: VERSION,
            timeline: document.history().clone(),
        };
        write_pair(path, &main, &history, index_files)?;
        let (main, timeline) = read_pair(path)?.ok_or(Invalid("missing staged scene"))?;
        let restored = self.mount(main, timeline)?;
        for &v in document.references().keys() {
            let p = document.points(v).map_err(Invalid)?;
            if !p.history().last().is_some_and(|s| {
                restored
                    .document
                    .points(v)
                    .is_ok_and(|other| s.matches(other))
            }) {
                return Err(Invalid("asset content differs from publication"));
            }
        }
        Ok(())
    }

    /// Regenerate a derived draw list (instance, world matrix, visible count).
    /// Cache bytes are never used to reconstruct authoritative editor state.
    pub fn rebuild_scene_cache(&self) -> Result<()> {
        let _guard = self.guard_legacy_write()?;
        let mut workspace = self.load_scene()?.ok_or(Invalid("no scene"))?;
        let doc = &mut workspace.document;
        let mut draw = vec![];
        let instances: Vec<_> = doc
            .live()
            .scene()
            .nodes
            .iter()
            .filter_map(|n| n.instance().map(|i| (n.id, i.version)))
            .collect();
        for (id, version) in instances {
            let (world, visible, _) = doc.live().world(id).map_err(Invalid)?;
            if !visible {
                continue;
            }
            let scene = doc.evaluate(id).map_err(Invalid)?;
            let count = (0..scene.ids().len())
                .filter(|&r| scene.is_visible(r))
                .count();
            draw.push((id, version, world, count));
        }
        let dir = self.root.join("cache");
        if !dir.try_exists()? {
            fs::create_dir(&dir)?;
        }
        let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
        temp.write_all(&encode(&draw)?)?;
        temp.as_file().sync_all()?;
        temp.persist(dir.join("draw.json")).map_err(|e| e.error)?;
        File::open(dir)?.sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static FAIL_AFTER_SCENE:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}
