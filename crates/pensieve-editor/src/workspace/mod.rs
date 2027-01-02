//! Commands on a pinned RunStore checkpoint. The only authority to mutate is
//! a scheduler lease. Neither scripts nor the desktop own scheduler state.
mod tools;
use crate::{
    EditCommandHistory, EditCommandTarget, Modifier, ModifierAdjustment as Change, ModifierId,
    ModifierNode, ModifierScope,
    delivery::{Error, Format, deliver_locked, reopen},
};
use pensieve_application::{
    RunState,
    editing::{EditFrame, EditLease, EditPhase, PauseRequest},
    retrain::{Destination, Run, RunEdit, RunStore, history_sha256},
};
use pensieve_brush::BrushViewer;
use pensieve_core::{AssetId, Cancellation, SceneNodeId, TrainingRunId};
use pensieve_gpu::Gpu;
use pensieve_scene::{EvaluatedScene, StablePointId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Arc};
pub use tools::{Mode, SelectionOp, Tool, View};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Script {
    pub run: u64,
    pub step: u32,
    pub instance: u64,
    pub view: View,
    pub commands: Vec<Action>,
}

/// Script parsing keeps serde's exact line and column in the user-facing
/// diagnostic. GUI and CLI entry points use the same parser so an invalid
/// command cannot lose its source location when it crosses the boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScriptParseError {
    line: usize,
    column: usize,
    message: String,
}

impl ScriptParseError {
    pub fn line(&self) -> usize {
        self.line
    }

    pub fn column(&self) -> usize {
        self.column
    }
}

impl std::fmt::Display for ScriptParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "script line {} column {}: {}",
            self.line, self.column, self.message
        )
    }
}

impl std::error::Error for ScriptParseError {}

impl Script {
    pub fn parse(bytes: &[u8]) -> Result<Self, ScriptParseError> {
        serde_json::from_slice(bytes).map_err(|error| ScriptParseError {
            line: error.line(),
            column: error.column(),
            message: error.to_string(),
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Scope {
    All,
    Selected,
    Ids(Vec<StablePointId>),
}
impl Scope {
    fn resolve(self, h: &EditCommandHistory) -> ModifierScope {
        match self {
            Self::All => ModifierScope::All,
            Self::Selected => ModifierScope::Ids(h.state().selected.clone()),
            Self::Ids(ids) => ModifierScope::ids(ids),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Action {
    State,
    Pause,
    Lock,
    Return,
    Select {
        tool: Tool,
        op: SelectionOp,
    },
    Add {
        id: u64,
        value: Modifier,
        scope: Scope,
    },
    Update {
        id: u64,
        value: Modifier,
    },
    Remove {
        id: u64,
    },
    Scope {
        id: u64,
        scope: Scope,
    },
    Enable {
        id: u64,
        enabled: bool,
    },
    Stack {
        enabled: bool,
    },
    Reorder {
        id: u64,
        index: usize,
    },
    SortDefault,
    Undo,
    Redo,
    Seek {
        version: u64,
    },
    Deliver {
        format: Format,
        name: String,
    },
    Retrain {
        run: u64,
        asset: u64,
        steps: u32,
    },
}
impl Action {
    fn adjustment(self, h: &EditCommandHistory) -> Result<Change, Error> {
        let target = h.target();
        let merge_key = None;
        Ok(match self {
            Self::Add { id, value, scope } => Change::Add {
                target,
                merge_key,
                node: ModifierNode {
                    id: ModifierId(id),
                    enabled: true,
                    modifier: value,
                    scope: scope.resolve(h),
                },
            },
            Self::Update { id, value } => Change::Update {
                target,
                merge_key,
                modifier: ModifierId(id),
                value,
            },
            Self::Remove { id } => Change::Remove {
                target,
                merge_key,
                modifier: ModifierId(id),
            },
            Self::Scope { id, scope } => Change::SetScope {
                target,
                merge_key,
                modifier: ModifierId(id),
                scope: scope.resolve(h),
            },
            Self::Enable { id, enabled } => Change::SetEnabled {
                target,
                merge_key,
                modifier: ModifierId(id),
                enabled,
            },
            Self::Stack { enabled } => Change::SetStackEnabled {
                target,
                merge_key,
                enabled,
            },
            Self::Reorder { id, index } => Change::Reorder {
                target,
                merge_key,
                modifier: ModifierId(id),
                index,
            },
            Self::SortDefault => Change::SortDefault { target, merge_key },
            _ => return Err("expected stack adjustment".into()),
        })
    }
}

pub struct Center {
    pub pixel: [f32; 2],
    pub selected: bool,
    pub rgba: [u8; 4],
}

pub struct Session<'a> {
    gpu: &'a Gpu,
    brush: &'a BrushViewer,
    store: &'a RunStore<'a>,
    root: &'a Path,
    run: &'a Run<'a>,
    edit: RunEdit<'a>,
    target: EditCommandTarget,
    view: View,
    paused: Option<PauseRequest>,
    lock: Option<(EditLease, EditFrame)>,
    history: Option<EditCommandHistory>,
    epoch: u64,
}

/// The callback lifetime pins the source trainer and directory writer lock
/// for the entire interactive session or replay, including read-only periods.
pub fn with_session<R>(
    gpu: &Gpu,
    brush: &BrushViewer,
    root: &Path,
    script: &Script,
    drive: impl FnOnce(&mut Session<'_>) -> Result<R, Error>,
) -> Result<R, Error> {
    script.view.camera()?;
    let store = RunStore::open(root, gpu, brush)?;
    let run = store.restore(TrainingRunId(script.run), script.step)?;
    with_run(&run, script, drive)
}

/// Enter directly from a resident, saved optimizer at a step boundary. The
/// borrow excludes training steps until the driver yields the Run back.
pub fn with_run<R>(
    run: &Run<'_>,
    script: &Script,
    drive: impl FnOnce(&mut Session<'_>) -> Result<R, Error>,
) -> Result<R, Error> {
    if run.record().run != script.run || run.trainer().completed() != script.step {
        return Err("run or checkpoint mismatch".into());
    }
    script.view.camera()?;
    let store = run.store();
    let (root, gpu, brush) = store.resources();
    let target = EditCommandTarget {
        document_id: run.record().run,
        asset: AssetId(run.record().asset),
        instance: SceneNodeId(script.instance),
    };
    let mut session = Session {
        gpu,
        brush,
        store,
        root,
        run,
        edit: run.edit()?,
        target,
        view: script.view,
        paused: None,
        lock: None,
        history: None,
        epoch: 0,
    };
    if session.completed() {
        session.pause()?;
    }
    drive(&mut session)
}
fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn planes(model: &pensieve_engine::PackedGaussians) -> Value {
    json!({"transforms":model.transforms(),"sh":model.sh(),"opacity":model.opacity_logits()})
}
impl Session<'_> {
    fn completed(&self) -> bool {
        self.run.trainer().completed() == self.run.record().schedule().steps
    }
    fn pause(&mut self) -> Result<(), Error> {
        self.paused = Some(self.edit.pause()?);
        Ok(())
    }
    fn acquire(&mut self) -> Result<(), Error> {
        let request = self.paused.ok_or("pause training before locking")?;
        if !self.edit.poll_pause(request)? {
            return Err("waiting for the active training or camera ticket to finish".into());
        }
        let (lease, frame) = self.edit.acquire(request)?;
        self.paused = None;
        let scheduler = self.edit.scheduler();
        let binding = if let Some(h) = self.history.as_mut() {
            h.relock(scheduler, lease, &frame, self.gpu)
        } else {
            EditCommandHistory::bind(scheduler, lease, &frame, self.gpu, self.target)
                .map(|h| self.history = Some(h))
        };
        if let Err(e) = binding {
            self.leave_lock(lease, &frame)?;
            return Err(e.into());
        }
        self.epoch += 1;
        self.lock = Some((lease, frame));
        Ok(())
    }
    fn leave_lock(&mut self, lease: EditLease, frame: &EditFrame) -> Result<(), Error> {
        if self.completed() {
            self.paused = Some(self.edit.unlock_completed(lease, frame)?);
        } else {
            self.edit.release(lease)?;
        }
        Ok(())
    }
    fn leave(&mut self) -> Result<(), Error> {
        if let Some((lease, frame)) = self.lock.clone() {
            self.leave_lock(lease, &frame)?;
            self.lock = None;
        } else if let Some(request) = self.paused
            && !self.completed()
        {
            self.edit.cancel_pause(request)?;
            self.paused = None;
        } else {
            return Err("already observing".into());
        }
        Ok(())
    }
    fn evaluated(&self) -> Result<EvaluatedScene, Error> {
        let points = self.edit.scheduler().points()?;
        let mut stack = self
            .history
            .as_ref()
            .map(|h| h.state().modifiers.clone())
            .unwrap_or_else(|| crate::ModifierEvaluator::new(points));
        Ok(stack.evaluate(points)?)
    }
    /// Geometry for the desktop point-centre overlay uses the exact same
    /// calibrated projection, visibility and IDs as the selection queries.
    pub fn preview(&self) -> Result<Vec<Center>, Error> {
        let scene = self.evaluated()?;
        let points = self.edit.scheduler().points()?;
        let input = pensieve_viewport::picking::PickInstance {
            node: self.target.instance,
            version: points.version(),
            points,
        };
        let camera = self.view.camera()?;
        let mut projected = input.lasso_points_evaluated(camera, &scene)?;
        projected.sort_unstable_by(|a, b| b.depth.total_cmp(&a.depth).then(b.id.cmp(&a.id)));
        let model = scene.parameters();
        let eye = camera.pose.center().as_vec3().to_array();
        projected
            .into_iter()
            .map(|p| {
                let [r, g, b] = pensieve_gpu::color_select::preview_srgb(model, p.row, eye)
                    .ok_or("invalid preview row")?;
                let alpha = 1. / (1. + (-model.opacity_logits()[p.row]).exp());
                Ok(Center {
                    pixel: p.pixel,
                    selected: self
                        .history
                        .as_ref()
                        .is_some_and(|h| h.state().selected.contains(&p.id)),
                    rgba: [r, g, b, alpha].map(|x| (x * 255.).round() as u8),
                })
            })
            .collect()
    }
    pub fn state(&self) -> Result<Value, Error> {
        let scheduler = self.edit.scheduler();
        let session = scheduler.session();
        let scene = self.evaluated()?;
        let visible: Vec<_> = scene
            .ids()
            .iter()
            .enumerate()
            .filter_map(|(i, id)| scene.is_visible(i).then_some(id))
            .collect();
        let mut value = json!({
            "run": self.run.record().run, "step":session.completed_steps(),
            "checkpoint_sha256":self.run.checkpoint_sha256()?,
            "source_run": self.run.record().run,
            "source_run_locked": self.lock.is_some(),
            "source_record_sha256": self.run.record_sha256()?,
            "instance":self.target.instance.0, "source":scene.source_version(),
            "training":format!("{:?}",session.state()), "completed":self.completed(),
            "phase":format!("{:?}",scheduler.phase()), "epoch":self.epoch,
            "visible":visible, "parameters_sha256":digest(scene.parameter_bytes()),
            "selected":[], "nodes":[], "enabled":true, "version":0, "stack_version":0
        });
        if let Some((_, frame)) = &self.lock {
            let s = &frame.snapshot;
            value["snapshot"] = json!({
                "version":s.point_version,"step":s.training_step,"revision":s.revision.0,
                "parameters":s.parameter_digest,"ids":s.id_digest,"last_issued":s.last_issued,
                "optimizer":s.optimizer_generation,"statistics":s.statistics_generation,
                "refinement":s.refinement_generation
            });
        }
        if let Some(h) = &self.history {
            let stack = &h.state().modifiers;
            let storage = h.storage();
            let records = h
                .records()
                .into_iter()
                .map(|record| {
                    json!({
                        "version": record.version,
                        "label": record.label,
                        "merge_key": record.merge_key,
                        "transaction_group": record.transaction_group,
                        "payload_bytes": record.payload_bytes,
                    })
                })
                .collect::<Vec<_>>();
            value["nodes"] = json!(stack.nodes());
            value["enabled"] = json!(stack.stack_enabled());
            value["stack_version"] = json!(stack.stack_version());
            value["selected"] = json!(h.state().selected);
            value["selection_words"] =
                json!(h.selection().read_words(self.gpu, self.target.instance)?);
            value["version"] = json!(h.current_version());
            value["versions"] = json!(h.valid_versions());
            value["cursor"] = json!(h.cursor());
            value["history_sha256"] = json!(history_sha256(h)?);
            value["history"] = json!({
                "cursor": h.cursor(),
                "current": h.current_version(),
                "next": h.next_version(),
                "generation": h.generation(),
                "bytes": storage.capacity_bytes(),
                "delta_bytes": h.delta_bytes(),
                "branch": {
                    "undo": h.undo_len(),
                    "redo": h.redo_len(),
                    "length": records.len(),
                },
                "records": records,
            });
        }
        value["state_sha256"] = json!(digest(serde_json::to_vec(&value)?));
        Ok(value)
    }
    /// An optional epoch fences queued desktop gestures. It never grants access.
    pub fn execute(&mut self, action: Action, epoch: Option<u64>) -> Result<Value, Error> {
        match action {
            Action::State => return self.state(),
            Action::Pause => self.pause()?,
            Action::Lock => self.acquire()?,
            Action::Return => self.leave()?,
            action => {
                let scheduler = self.edit.scheduler();
                if scheduler.session().state() == RunState::Running {
                    return Err("training running: pause and lock an edit snapshot".into());
                }
                let (lease, frame) = self
                    .lock
                    .as_ref()
                    .ok_or("read-only: no locked edit snapshot")?;
                if epoch.is_some_and(|id| id != self.epoch)
                    || scheduler.session().state() != RunState::Paused
                    || scheduler.phase() != EditPhase::Locked
                {
                    return Err("stale edit lock".into());
                }
                let lease = *lease;
                scheduler.validate_result(lease, frame)?;
                let gpu = self.gpu;
                let target = self.target;
                let history = self.history.as_mut().ok_or("missing bound history")?;
                let source = || scheduler.pick_instance(lease, frame, target.instance);
                match action {
                    Action::Select { tool, op } => {
                        let scene = history
                            .state()
                            .modifiers
                            .clone()
                            .evaluate(scheduler.points()?)?;
                        let active = source()?.with_evaluated(Arc::new(scene))?;
                        let staged = tool.apply(
                            op,
                            self.view,
                            gpu,
                            self.brush,
                            active,
                            history.selection().clone(),
                        )?;
                        history.execute_selection(scheduler, lease, frame, gpu, &staged)?;
                    }
                    Action::Undo => {
                        if !history.undo(scheduler, lease, frame, gpu, target)? {
                            return Err("nothing to undo".into());
                        }
                    }
                    Action::Redo => {
                        if !history.redo(scheduler, lease, frame, gpu, target)? {
                            return Err("nothing to redo".into());
                        }
                    }
                    Action::Seek { version } => {
                        history.seek(scheduler, lease, frame, gpu, target, version)?
                    }
                    Action::Deliver { format, name } => {
                        if Path::new(&name).file_name() != Some(name.as_ref())
                            || name.starts_with("run-")
                        {
                            return Err("expected a fresh delivery directory name".into());
                        }
                        let path = self.root.join(name);
                        let mut stack = history.state().modifiers.clone();
                        let scene = stack.evaluate(scheduler.points()?)?;
                        let active = source()?.with_evaluated(Arc::new(scene))?;
                        let meta = deliver_locked(
                            gpu,
                            &active,
                            &stack,
                            format,
                            &path,
                            &Cancellation::default(),
                        )?;
                        let mut result = self.state()?;
                        result["delivery"] = json!(meta);
                        if let Format::Bake { asset, .. } = format {
                            let (baked, _) = reopen(&path, AssetId(asset))?;
                            result["baked"] = planes(baked.parameters());
                        }
                        return Ok(result);
                    }
                    Action::Retrain { run, asset, steps } => {
                        let source_run = self.run.record().run;
                        let source_step = frame.snapshot.training_step;
                        let source_checkpoint_sha256 = self.run.checkpoint_sha256()?;
                        let source_record_sha256 = self.run.record_sha256()?;
                        let mut schedule = self.run.record().schedule();
                        schedule.steps = steps;
                        let id = TrainingRunId(run);
                        let dest = Destination {
                            run: id,
                            asset: AssetId(asset),
                            schedule,
                        };
                        let branch = self.edit.branch(
                            TrainingRunId(self.run.record().run),
                            lease,
                            frame,
                            history,
                            dest,
                            &Cancellation::default(),
                        )?;
                        let seal = self.store.verify_baseline(id)?;
                        if seal.source_run != source_run
                            || seal.step != source_step
                            || seal.checkpoint_sha256 != source_checkpoint_sha256
                            || seal.source_record_sha256 != source_record_sha256
                        {
                            return Err(
                                "source checkpoint changed during branch publication".into()
                            );
                        }
                        let initial = branch
                            .trainer()
                            .checkpoint()
                            .map_err(|e| format!("branch checkpoint: {e:?}"))?;
                        let mut result = self.state()?;
                        if !branch.source_locked() {
                            return Err("branch source is not locked".into());
                        }
                        result["branch"] = json!({
                            "record":branch.record(),"seal":seal,"step":initial.completed,
                            "source_run": source_run,
                            "source_step": source_step,
                            "source_checkpoint_sha256": source_checkpoint_sha256,
                            "source_record_sha256": source_record_sha256,
                            "source_locked": branch.source_locked(),
                            "topology": "fixed",
                            "step_boundary": {"step": initial.completed, "state": "ready"},
                            "initial":planes(&initial.model),"shapes":branch.trainer().parameter_shapes(),
                            "statistics":initial.statistics.each_ref().map(|p|&p.shape),
                            "adam":initial.adam.is_some()
                        });
                        return Ok(result);
                    }
                    adjustment => {
                        history.execute_modifier(
                            scheduler,
                            lease,
                            frame,
                            gpu,
                            adjustment.adjustment(history)?,
                        )?;
                    }
                }
            }
        }
        self.state()
    }
}

/// Each step carries the actual post-command state. Failed commands stop
/// replay and expose the state again, so clients can audit refusal.
pub fn replay(
    gpu: &Gpu,
    brush: &BrushViewer,
    root: &Path,
    script: &Script,
) -> Result<Value, Error> {
    with_session(gpu, brush, root, script, |session| {
        let initial = session.state()?;
        let mut steps = Vec::new();
        for (i, action) in script.commands.iter().enumerate() {
            match session.execute(action.clone(), None) {
                Ok(value) => steps.push(value),
                Err(e) => {
                    return Ok(
                        json!({"schema":1,"command":"edit","status":"error","exit_code":1,"index":i,"message":e.to_string(),"initial":initial,"steps":steps,"final":session.state()?}),
                    );
                }
            }
        }
        Ok(
            json!({"schema":1,"command":"edit","status":"ok","exit_code":0,"initial":initial,"steps":steps,"final":session.state()?}),
        )
    })
}

pub fn run_cli(root: &Path, path: &Path) -> Result<Value, Error> {
    let script = Script::parse(&std::fs::read(path)?)?;
    let source = pollster::block_on(pensieve_gpu::Source::request(
        if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::PRIMARY
        },
    ))?;
    let gpu = Gpu::register(pollster::block_on(source.open())?)?;
    let result = {
        let (brush, preview) = BrushViewer::attach(&gpu)?;
        drop(preview);
        replay(&gpu, &brush, root, &script)?
    };
    gpu.handles().wait(None)?;
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    eprintln!(
        "edit release host active={} reserved={} gpu active={} reserved={}",
        host.active, host.reserved, device.active, device.reserved
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::Script;

    #[test]
    fn script_parse_reports_exact_source_line() {
        let error = Script::parse(
            br#"{
  "run": 1,
  "step": 0,
  "instance": 3,
  "view": {"size":[32,32],"pinhole":[1,1,1,1],"rotation_wxyz":[1,0,0,0],"translation":[0,0,0],"clip":[0.1,10]},
  "commands": [
    {"Unknown": true}
  ]
}"#,
        )
        .unwrap_err();
        assert_eq!(error.line(), 7);
        assert!(error.to_string().starts_with("script line 7 column "));
    }
}
