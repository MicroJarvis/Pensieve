use super::*;
use pensieve_application::{
    dataset::Dataset,
    retrain::{Destination, RunStore},
    save_generation::{Coordinator, Source},
};
use pensieve_brush::BrushLoader;
use pensieve_editor::{
    Modifier, ModifierAdjustment, ModifierId, ModifierNode, document::branch_lineage,
};
use pensieve_engine::{checkpoint::Cursor, retrain::Schedule};
use pensieve_project::{AssetLineage, Retrain};
use pensieve_scene::{PointVersion, TrainingRunId, camera::ClipPlanes};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    source: u64,
    step: u32,
    run: u64,
    asset: u64,
    cursor: usize,
    translate: [f32; 3],
    seed: u64,
    end: f64,
}
impl Branch {
    pub(super) fn apply(
        &self,
        path: &Path,
        gpu: &Gpu,
        viewer: &BrushViewer,
    ) -> Result<Value, Error> {
        let (p, ws) = Project::open_workspace(path).map_err(storage)?;
        let mut ws = ws.ok_or_else(|| invalid("missing scene"))?;
        let doc = &mut ws.document;
        let src = self.source.to_string();
        let position = p.checkpoint_position(&src, self.step).map_err(storage)?;
        let version = position.version;
        if version.topology != 0
            || version.data != u64::from(self.step)
            || doc.live().scene().versions().next() != Some(version)
            || doc.history().cursor != self.cursor
            || ws.workflow.retrain.is_some()
            || ws.workflow.active_run.as_ref() != Some(&src)
            || p.run_ids()
                .map_err(storage)?
                .contains(&self.run.to_string())
            || p.gaussian_versions()
                .map_err(storage)?
                .iter()
                .any(|v| v.asset.0 == self.asset)
            || self.run == 0
            || self.asset == 0
        {
            return Err(invalid("wrong branch source or destination"));
        }
        let mut cfg = p.run(&src).map_err(storage)?.config;
        let d = p.dataset(&cfg.dataset_id).map_err(storage)?;
        let clip = ClipPlanes::new(0.1, 10.).map_err(invalid)?;
        let data = Dataset::synthetic(
            &d.reconstruction().map_err(storage)?,
            &d.index().root,
            clip,
            &d.index().sampling.validation,
        )
        .map_err(invalid)?;
        let mut stream = data
            .prefetch(
                Cursor {
                    seed: self.seed,
                    position: 0,
                },
                2,
                Box::new(BrushLoader),
            )
            .map_err(invalid)?;
        let temp = tempfile::tempdir().map_err(invalid)?;
        let store = RunStore::open(temp.path(), gpu, viewer).map_err(invalid)?;
        let schedule = Schedule {
            initial: cfg.rates,
            position_end: self.end,
            steps: cfg.max_steps,
        };
        let initial = p
            .gaussian_asset(PointVersion {
                asset: version.asset,
                topology: 0,
                data: 0,
            })
            .map_err(storage)?;
        // #162 owns its fixed-topology format. Reproduce the selected source
        // from its independent initial asset, then require byte-identical
        // parameters and a live #164 pin before sealing any edited result.
        let mut source = store
            .create(
                Destination {
                    run: TrainingRunId(self.source),
                    asset: version.asset,
                    schedule,
                },
                initial.points.parameters().clone(),
            )
            .map_err(invalid)?;
        {
            let mut gate = source
                .step_boundary(
                    d.checkpoint_fingerprint(clip).map_err(storage)?,
                    &mut stream,
                )
                .map_err(invalid)?;
            for _ in 0..self.step {
                gate.begin_step().map_err(invalid)?;
                gate.audited_step().map_err(invalid)?;
                gate.flush().map_err(invalid)?;
            }
            p.verify_edit_source(gate.capture().map_err(invalid)?, clip)
                .map_err(storage)?;
        }
        source.save().map_err(invalid)?;
        let model = doc.points(version).map_err(invalid)?.parameters();
        let mut upload = viewer
            .assets(gpu)
            .begin(version.asset, model.len(), model.sh_count(), model.len())
            .map_err(invalid)?;
        upload.write(model, || {}).map_err(invalid)?;
        upload
            .finish_at(self.step)
            .map_err(invalid)?
            .publish()
            .map_err(invalid)?;
        let child = TrainingRunId(self.run);
        let result = (|| {
            let mut edit = source.edit().map_err(invalid)?;
            let (lease, frame) = edit.lock().map_err(invalid)?;
            let mut cursors = vec![doc.history().cursor];
            doc.modify(ModifierAdjustment::Add {
                target: doc.target(1).map_err(invalid)?,
                node: ModifierNode::new(
                    ModifierId(doc.history().entries.len() as u64 + 1),
                    Modifier::translate(self.translate).map_err(invalid)?,
                ),
                merge_key: None,
            })
            .map_err(invalid)?;
            cursors.push(doc.history().cursor);
            if !doc.undo().map_err(invalid)? {
                return Err(invalid("undo"));
            }
            cursors.push(doc.history().cursor);
            if !doc.redo().map_err(invalid)? {
                return Err(invalid("redo"));
            }
            cursors.push(doc.history().cursor);
            let history = doc
                .bind(1, edit.scheduler(), lease, &frame, gpu)
                .map_err(invalid)?;
            let dest = Destination {
                run: child,
                asset: AssetId(self.asset),
                schedule,
            };
            let next = edit
                .branch(
                    TrainingRunId(self.source),
                    lease,
                    &frame,
                    &history,
                    dest,
                    &Cancellation::default(),
                )
                .map_err(invalid)?;
            let pin = next
                .into_lineage_source()
                .ok_or_else(|| invalid("lineage not resident"))?;
            let (baseline, lineage) = branch_lineage(&store, child).map_err(invalid)?;
            if pin.baseline() != &baseline
                || baseline.version != version
                || lineage.history_cursor != history.cursor()
                || gpu.asset_holders(version.asset).map_err(invalid)?.lineages != 1
            {
                return Err(invalid("wrong sealed source"));
            }
            let (bake, _) = pensieve_application::delivery::reopen(
                &store.path(child).join("bake"),
                AssetId(self.asset),
            )
            .map_err(invalid)?;
            Ok((
                cursors,
                Retrain {
                    run: self.run,
                    baseline,
                    lineage,
                },
                bake,
            ))
        })();
        gpu.handles().wait(None).map_err(invalid)?;
        gpu.release_asset(version.asset).map_err(invalid)?;
        let (cursors, retrain, bake) = result?;
        drop(source);
        drop(store);
        cfg.parent_run = Some(src);
        cfg.run_id = self.run.to_string();
        cfg.branch = format!("edit-{}", self.run);
        ws.workflow.active_run = Some(cfg.run_id.clone());
        ws.workflow.retrain = Some(retrain.clone());
        let mut session = p
            .into_save_session(ws.document, ws.workflow)
            .map_err(storage)?;
        session.queue_lineage(temp).map_err(storage)?;
        session.queue_run(Run {
            config: cfg,
            metrics: vec![],
            evaluations: vec![],
        });
        session
            .queue_asset(
                bake.into(),
                AssetLineage {
                    parent_version: Some(version),
                    sources: vec![],
                },
                65536,
            )
            .map_err(storage)?;
        let mut editor = Coordinator::new(session, true, None);
        editor.request(Source::Manual).map_err(storage)?;
        let generation = editor.generation_in_flight();
        editor.wait().map_err(storage)?;
        Ok(
            json!({"generation":generation,"cursors":cursors,"lineage_pinned":true,"retrain":retrain}),
        )
    }
}
