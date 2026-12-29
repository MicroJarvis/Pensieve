use super::*;
use pensieve_application::save_generation::{Coordinator, Source};

use pensieve_editor::document::{Document, Instance, Kind, Node, Scene};
use pensieve_project::{Stage, Workflow, checkpoint::TrainingFrame};
use pensieve_scene::StablePointId;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Edit {
    Select(u64),
    Undo,
    Redo,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Training {
    pub run: u64,
    pub asset: u64,
    pub from: u32,
    pub to: u32,
    pub seed: u64,
    pub end: Option<f64>,
    pub replace: Option<u32>,
    #[serde(default)]
    pub preview: bool,
    #[serde(default)]
    pub audit: bool,
    branch: String,
    cursor: usize,
    #[serde(default)]
    auto: bool,
    #[serde(default)]
    edits: Vec<Edit>,
}
impl Training {
    pub(super) fn validate(&self, p: &Project, cfg: &RunConfig) -> Result<(), Error> {
        if self.branch != cfg.branch {
            return Err(("checkpoint_branch", "different training branch".into()));
        }
        let cursor = if self.from > 0 {
            let pos = p
                .checkpoint_position(&cfg.run_id, self.from)
                .map_err(storage)?;
            if pos.version.asset != AssetId(self.asset) {
                return Err(("checkpoint_asset", "different training asset".into()));
            }
            pos.cursor
        } else {
            if !p.checkpoint_steps(&cfg.run_id).map_err(storage)?.is_empty() && !self.preview {
                return Err(invalid("select a published checkpoint"));
            }
            p.load_scene()
                .map_err(storage)?
                .map_or(0, |ws| ws.document.history().cursor)
        };
        if cursor != self.cursor {
            return Err(("checkpoint_cursor", format!("expected cursor {cursor}")));
        }
        if self.preview && (self.auto || !self.edits.is_empty()) {
            return Err(invalid("read-only continuation"));
        }
        Ok(())
    }
    pub(super) fn publish(
        &self,
        p: Project,
        frame: TrainingFrame,
        observe: Observer,
    ) -> Result<i64, Error> {
        let points = frame.points();
        let version = points.version();
        let (mut doc, workflow) = match p.load_scene().map_err(storage)? {
            None => {
                let scene = Scene {
                    id: self.run,
                    nodes: vec![Node::new(
                        1,
                        None,
                        "Training source",
                        Kind::Instance(Instance::new(version)),
                    )],
                    ..Default::default()
                };
                let workflow = Workflow {
                    stage: Stage::Train,
                    dataset: Some(
                        p.run(&self.run.to_string())
                            .map_err(storage)?
                            .config
                            .dataset_id,
                    ),
                    active_run: Some(self.run.to_string()),
                    retrain: None,
                };
                (
                    Document::new(scene, [points.clone()]).map_err(invalid)?,
                    workflow,
                )
            }
            Some(ws) => (ws.document, ws.workflow),
        };
        let detached = workflow.active_run != Some(self.run.to_string());
        if detached && !self.edits.is_empty() {
            return Err(invalid("cannot edit detached parent"));
        }
        for edit in &self.edits {
            let changed = match edit {
                Edit::Select(id) => {
                    doc.select(1, [StablePointId(*id)].into())
                        .map_err(invalid)?;
                    true
                }
                Edit::Undo => doc.undo().map_err(invalid)?,
                Edit::Redo => doc.redo().map_err(invalid)?,
            };
            if !changed {
                return Err(invalid("history boundary"));
            }
        }
        let session = p
            .training_session(frame, doc, workflow, detached.then_some(self.from))
            .map_err(storage)?;
        let mut editor = Coordinator::new(session, true, None).with_batches(1, observe);
        editor
            .request(if self.auto {
                Source::Auto
            } else {
                Source::Manual
            })
            .map_err(storage)?;
        let generation = editor
            .generation_in_flight()
            .ok_or_else(|| invalid("missing publication"))?;
        editor.wait().map_err(storage)?;
        Ok(generation)
    }
}
