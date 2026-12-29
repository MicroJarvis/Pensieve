//! Headless, independently bound v1 continuation. Only publish can write.
//! A zero FROM starts a new run from its independent #169 initial asset.
//! For a retrain branch require the sealed #162 store and match #170 too.
mod audit;
use super::Error;
use pensieve_application::{
    dataset::{Dataset, context::Inputs},
    retrain::RunStore,
};
use pensieve_brush::{BrushLoader, BrushViewer, StepBoundary};
use pensieve_engine::{
    checkpoint::{Binding, Cursor},
    retrain::Schedule,
};
use pensieve_gpu::{Gpu, Source};
use pensieve_project::{Project, ProjectError};
use pensieve_scene::{AssetId, PointVersion, TrainingRunId, camera::ClipPlanes};
use pollster::block_on;
use serde_json::{Value, json};
use std::{fmt::Debug, path::Path};

fn usage() -> Error {
    (
        "usage",
        concat!(
            "checkpoint list PROJECT RUN | checkpoint publish|resume PROJECT RUN ASSET FROM TO ",
            "[--seed N] [--split STEP | --replace STEP] [--end RATE] [--store TRAINING_DIR] [--trace | --audit] ",
            "(publish FROM=0 starts from the initial asset, retrain requires --store)"
        )
        .into(),
    )
}
pub(crate) fn invalid(e: impl Debug) -> Error {
    ("checkpoint_invalid", format!("{e:?}"))
}
pub(crate) fn storage(e: ProjectError) -> Error {
    (
        match e {
            ProjectError::Busy => "checkpoint_busy",
            ProjectError::PublishedSyncFailed(_) => "checkpoint_published_uncertain",
            ProjectError::Invalid("checkpoint already exists") => "checkpoint_exists",
            ProjectError::Invalid("missing or changed media" | "checkpoint dataset") => {
                "checkpoint_dataset"
            }
            ProjectError::Invalid("checkpoint configuration" | "checkpoint backend") => {
                "checkpoint_incompatible"
            }
            ProjectError::Invalid("checkpoint lineage" | "checkpoint branch") => {
                "checkpoint_branch"
            }
            _ => "checkpoint_invalid",
        },
        e.to_string(),
    )
}
fn number<T: std::str::FromStr + ToString>(s: &str) -> Result<T, Error> {
    s.parse::<T>()
        .ok()
        .filter(|n| n.to_string() == s)
        .ok_or_else(usage)
}

struct Request<'a> {
    project: Option<(&'a crate::training::Training, crate::Observer)>,
    publish: bool,
    run: u64,
    asset: u64,
    from: u32,
    to: u32,
    seed: u64,
    split: Option<u32>,
    end: Option<f64>,
    store: Option<&'a Path>,
    trace: bool,
    audit: bool,
    replace: Option<u32>,
}
impl<'a> Request<'a> {
    fn parse(action: &str, run: &str, args: &'a [String]) -> Result<Self, Error> {
        let [asset, from, to, options @ ..] = args else {
            return Err(usage());
        };
        let publish = match action {
            "publish" => true,
            "resume" => false,
            _ => return Err(usage()),
        };
        let mut r = Self {
            project: None,
            publish,
            run: number(run)?,
            asset: number(asset)?,
            from: number(from)?,
            to: number(to)?,
            seed: 128,
            split: None,
            end: None,
            store: None,
            trace: false,
            audit: false,
            replace: None,
        };
        if r.run == 0
            || r.asset == 0
            || r.to == 0
            || r.from > r.to
            || (!publish && r.from == 0)
            || (publish && r.from == r.to)
        {
            return Err(usage());
        }
        let mut args = options.iter();
        let mut seen = std::collections::BTreeSet::new();
        while let Some(key) = args.next() {
            if !seen.insert(key) {
                return Err(usage());
            }
            if key == "--audit" || key == "--trace" {
                r.audit |= key == "--audit";
                r.trace = true;
                continue;
            }
            let value = args.next().ok_or_else(usage)?;
            match key.as_str() {
                "--seed" => r.seed = number(value)?,
                "--replace" if cfg!(feature = "internal-training") => {
                    r.replace = Some(number(value)?)
                }
                "--split" => r.split = Some(number(value)?),
                "--end" => r.end = Some(value.parse().map_err(|_| usage())?),
                "--store" => r.store = Some(Path::new(value)),
                _ => return Err(usage()),
            }
        }
        if r.replace.is_some() && r.split.is_some() {
            return Err(usage());
        }
        Ok(r)
    }

    fn train(&self, path: &Path, gpu: &Gpu, viewer: &BrushViewer) -> Result<Value, Error> {
        let p = if self.publish {
            Project::open(path)
        } else {
            Project::open_read_only(path)
        }
        .map_err(storage)?;
        let run = self.run.to_string();
        let cfg = p.run(&run).map_err(storage)?.config;
        if self.to > cfg.max_steps {
            return Err(usage());
        }
        let clip = ClipPlanes::new(0.1, 10.).map_err(invalid)?;
        let data = p.dataset(&cfg.dataset_id).map_err(storage)?;
        let fingerprint = data.checkpoint_fingerprint(clip).map_err(storage)?;
        let idx = data.index();
        let dataset = Dataset::synthetic(
            &data.reconstruction().map_err(storage)?,
            &idx.root,
            clip,
            &idx.sampling.validation,
        )
        .map_err(invalid)?;
        if !dataset
            .training_ids()
            .eq(cfg.sample_to_image.iter().copied())
        {
            return Err(invalid("dataset split"));
        }
        let mut stream = dataset
            .prefetch(
                Cursor {
                    seed: self.seed,
                    position: 0,
                },
                2,
                Box::new(BrushLoader),
            )
            .map_err(invalid)?;

        let inputs = Inputs::Shuffled(&dataset);
        let managed = if let Some((t, _)) = self.project {
            t.validate(&p, &cfg)?;
            if cfg.parent_run.is_some() {
                Some(p.lineage_directory().map_err(storage)?)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(dir) = self.store.or(managed.as_deref()) {
            if cfg.parent_run.is_none() || self.split.is_some() || self.end.is_some() {
                return Err(usage());
            }
            let store = RunStore::open(dir, gpu, viewer).map_err(invalid)?;
            // An audit pins the verified #164 source while the independent
            // #162 branch owns its optimizer. The parent is never trained here.
            let id = TrainingRunId(self.run);
            let source = if self.project.is_some() || self.audit || self.replace.is_some() {
                let seal = store.verify_baseline(id).map_err(invalid)?;
                let asset = p.gaussian_asset(seal.version).map_err(storage)?;
                let m = asset.points.parameters();
                let mut upload = viewer
                    .assets(gpu)
                    .begin(seal.version.asset, m.len(), m.sh_count(), m.len())
                    .map_err(invalid)?;
                upload.write(m, || {}).map_err(invalid)?;
                Some(
                    upload
                        .finish_at(seal.step)
                        .map_err(invalid)?
                        .publish()
                        .map_err(invalid)?,
                )
            } else {
                None
            };
            let result = (|| {
                let mut owner = store.restore(TrainingRunId(self.run), 0).map_err(invalid)?;
                if let Some(version) = source
                    && gpu.asset_holders(version.asset).map_err(invalid)?.lineages != 1
                {
                    return Err(invalid("missing lineage pin"));
                }
                let record = owner.record();
                let retrain = p
                    .load_scene()
                    .map_err(storage)?
                    .and_then(|s| s.workflow.retrain)
                    .filter(|r| r.run == self.run);
                if record.asset != self.asset
                    || record.schedule().steps != cfg.max_steps
                    || record.schedule().initial != cfg.rates
                    || record.lineage.as_ref() != retrain.as_ref().map(|r| &r.lineage)
                    || record.lineage.is_some() != cfg.parent_run.is_some()
                    || retrain.is_some_and(|r| {
                        store.verify_baseline(TrainingRunId(self.run)).ok() != Some(r.baseline)
                    })
                {
                    return Err(storage(ProjectError::Invalid("checkpoint lineage")));
                }
                #[cfg(feature = "internal-training")]
                if let Some(step) = self.replace {
                    return owner
                        .with_replacement(fingerprint, stream, step, |gate| {
                            self.advance(p, clip, inputs, gate)
                        })
                        .map_err(invalid)?;
                }
                let gate = owner
                    .step_boundary(fingerprint, &mut stream)
                    .map_err(invalid)?;
                self.advance(p, clip, inputs, gate)
            })();
            if let Some(version) = source {
                gpu.handles().wait(None).map_err(invalid)?;
                gpu.release_asset(version.asset).map_err(invalid)?;
            }
            result
        } else {
            if cfg.parent_run.is_some() {
                return Err(storage(ProjectError::Invalid("checkpoint lineage")));
            }
            let points = p
                .gaussian_asset(PointVersion {
                    asset: AssetId(self.asset),
                    topology: 0,
                    data: 0,
                })
                .map_err(storage)?
                .points;
            let schedule = Schedule {
                initial: cfg.rates,
                position_end: self.end.unwrap_or(cfg.rates.position),
                steps: cfg.max_steps,
            };
            let binding = Binding {
                dataset: fingerprint,
                run: self.run,
                asset: self.asset,
                lineage: None,
            };
            let mut trainer = viewer
                .fixed_trainer(points.parameters().clone(), schedule)
                .map_err(invalid)?;
            #[cfg(feature = "internal-training")]
            if let Some(step) = self.replace {
                let gate = trainer
                    .synthetic_replacement_boundary(gpu, binding, Box::new(stream), step, None)
                    .map_err(invalid)?;
                return self.advance(p, clip, inputs, gate);
            }
            let gate = trainer
                .owned_step_boundary(gpu, binding, Box::new(stream), self.split)
                .map_err(invalid)?;
            self.advance(p, clip, inputs, gate)
        }
    }

    fn advance(
        &self,
        p: Project,
        clip: ClipPlanes,
        inputs: Inputs<'_>,
        mut gate: StepBoundary<'_>,
    ) -> Result<Value, Error> {
        let mut trace = vec![];
        let mut updates = vec![];
        let observe = |gate: &StepBoundary<'_>, bytes: &[u8]| {
            let mut value = report(gate, bytes)?;
            if self.audit {
                audit::state(gate, bytes, &mut value);
            }
            Ok::<_, Error>(value)
        };
        if self.from != 0 {
            let bytes = p
                .load_checkpoint(gate.contract(), clip, self.from)
                .map_err(storage)?
                .ok_or_else(|| {
                    (
                        "checkpoint_absent",
                        format!("no published step {}", self.from),
                    )
                })?;
            inputs.restore(&mut gate, &bytes, 5).map_err(invalid)?;
            if self.trace {
                trace.push(observe(&gate, &inputs.capture(&gate).map_err(invalid)?)?);
            }
        }
        for step in self.from + 1..=self.to {
            gate.begin_step().map_err(invalid)?;
            // The project and its #162 replay use identical step barriers.
            // Only the diagnostic output is optional.
            if self.audit || self.project.is_some() {
                let (_, planes) = gate.audited_step().map_err(invalid)?;
                if self.audit {
                    updates.push(json!({"step":step, "planes": planes.iter().map(|p| json!({
                    "shape":p.shape, "bits":p.values.iter().map(|v|v.to_bits()).collect::<Vec<_>>()
                })).collect::<Vec<_>>()}));
                }
            } else {
                gate.finish_step().map_err(invalid)?;
            }
            if (self.trace || self.project.is_some()) && step != self.to {
                gate.flush().map_err(invalid)?;
            }
            if self.trace && step != self.to {
                trace.push(observe(&gate, &inputs.capture(&gate).map_err(invalid)?)?);
            }
        }
        if self.from < self.to {
            gate.flush().map_err(invalid)?;
        }
        let bytes = inputs.capture(&gate).map_err(invalid)?;
        let result = observe(&gate, &bytes)?;
        if self.trace && self.from < self.to {
            trace.push(result.clone());
        }
        let mut generation = None;
        if self.publish {
            let state = gate.capture().map_err(invalid)?;
            if let Some((plan, observe)) = self.project {
                let frame = p
                    .training_frame(
                        gate.contract(),
                        clip,
                        state,
                        gate.last_report().map_err(invalid)?,
                        bytes,
                    )
                    .map_err(storage)?;
                generation = Some(plan.publish(p, frame, observe)?);
            } else {
                let checkpoint = p
                    .prepare_checkpoint(gate.contract(), clip, &state, bytes)
                    .map_err(storage)?;
                p.publish_checkpoint(checkpoint).map_err(storage)?;
            }
        }
        let mut output = json!({"status":"ok","run":self.run,"from":self.from,"published":self.publish,"result":result,"trace":trace});
        if let Some(id) = generation {
            output["generation"] = json!(id);
        }
        if self.audit {
            output["updates"] = json!(updates);
            output["pid"] = json!(std::process::id());
            output["lineage_pinned"] = json!(gate.contract().binding.lineage.is_some());
        }
        Ok(output)
    }
}

// PCTX ends with the SHA-256 of all preceding bytes, including shape,
// sampler and split history. No rounded JSON floats are used as evidence.
fn report(gate: &StepBoundary<'_>, bytes: &[u8]) -> Result<Value, Error> {
    let r = gate.last_report().map_err(invalid)?;
    let c = gate.contract();
    let rates = |v: pensieve_engine::LearningRates| v.named().map(|(_, r)| r.to_bits());
    Ok(
        json!({"step":r.step,"sample":r.sample.0,"loss_bits":r.loss.to_bits(),"visible":r.visible,
        "rates":rates(r.rates),"next_rates":c.schedule.rates(r.step).ok().map(rates),
        "pctx_sha256":&bytes[bytes.len()-32..]}),
    )
}

pub fn run(action: &str, args: &[String]) -> Result<Value, Error> {
    let [path, run, rest @ ..] = args else {
        return Err(usage());
    };
    let path = Path::new(path);
    if action == "list" && rest.is_empty() {
        let p = Project::open_read_only(path).map_err(storage)?;
        let steps = p.checkpoint_steps(run).map_err(storage)?;
        return Ok(
            json!({"schema":1,"status":"ok","command":"checkpoint","action":action,"run":run,"steps":steps}),
        );
    }
    let request = Request::parse(action, run, rest)?;
    let source = block_on(Source::request(wgpu::Backends::METAL)).map_err(invalid)?;
    let gpu = Gpu::register(block_on(source.open()).map_err(invalid)?).map_err(invalid)?;
    let result = {
        let (viewer, preview) = BrushViewer::attach(&gpu).map_err(invalid)?;
        drop(preview);
        request.train(path, &gpu, &viewer)
    };
    let mut output = crate::finish(&gpu, result)?;
    output["schema"] = json!(1);
    output["command"] = json!("checkpoint");
    output["action"] = json!(action);
    Ok(output)
}

pub(crate) fn train_project(
    t: &crate::training::Training,
    path: &Path,
    gpu: &Gpu,
    viewer: &BrushViewer,
    observe: crate::Observer,
) -> Result<Value, Error> {
    if t.to == 0
        || t.to < t.from
        || (t.to == t.from && !t.preview)
        || (!cfg!(feature = "internal-training") && t.replace.is_some())
    {
        return Err(usage());
    }
    Request {
        project: Some((t, observe)),
        publish: !t.preview,
        run: t.run,
        asset: t.asset,
        from: t.from,
        to: t.to,
        seed: t.seed,
        split: None,
        end: t.end,
        store: None,
        trace: t.audit,
        audit: t.audit,
        replace: t.replace,
    }
    .train(path, gpu, viewer)
}
