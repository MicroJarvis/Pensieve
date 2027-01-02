//! Shared project actions. The desktop supplies its own registered device.
//! The headless process registers exactly once, including on rejections.
mod branch;
pub mod checkpoint;
mod export;
mod training;
use checkpoint::{invalid, storage};
use pensieve_application::{TrainingConfig, save_generation::Recovery};
use pensieve_brush::{BrushPly, BrushViewer};
use pensieve_core::Cancellation;
use pensieve_engine::TrainingSample;
use pensieve_gpu::{Gpu, Source};
use pensieve_project::{Project, Run, RunConfig, Sampling, save_generation::Progress};
use pensieve_reconstruction::{Reconstruction, ScalePolicy};
use pensieve_scene::{AssetId, AssetPoints};
use pollster::block_on;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub type Error = (&'static str, String);
pub type Observer = fn(Progress) -> bool;

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    Create {
        input: PathBuf,
        project_id: String,
        name: String,
        run: u64,
        asset: u64,
        steps: u32,
    },
    SaveAs {
        destination: PathBuf,
    },
    Open {
        generation: i64,
    },
    Train(training::Training),
    Branch(branch::Branch),
    Export {
        run: u64,
        step: u32,
        output: PathBuf,
        sog_version: u32,
    },
}
impl Action {
    pub fn read(file: &Path) -> Result<Self, Error> {
        serde_json::from_slice(&fs::read(file).map_err(invalid)?).map_err(invalid)
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Create { .. } => "Create project",
            Self::SaveAs { .. } => "Save as",
            Self::Open { .. } => "Open generation",
            Self::Train(_) => "Train checkpoint",
            Self::Branch(_) => "Branch from edit",
            Self::Export { .. } => "Export asset",
        }
    }
    pub fn apply(
        &self,
        path: &Path,
        gpu: &Gpu,
        viewer: &BrushViewer,
        observe: Observer,
    ) -> Result<Value, Error> {
        let mut value = match self {
            Self::Create {
                input,
                project_id,
                name,
                run,
                asset,
                steps,
            } => {
                if *run == 0 || *asset == 0 || *steps == 0 {
                    return Err(invalid("zero ID or step count"));
                }
                let read = |key| fs::read(input.join(key)).map_err(invalid);
                let model = Reconstruction::from_json(
                    &read("reconstruction.json")?,
                    input,
                    ScalePolicy::AllowUnknown,
                )
                .map_err(invalid)?;
                let sampling: Sampling =
                    serde_json::from_slice(&read("sampling.json")?).map_err(invalid)?;
                let sample_to_image = sampling.sample_to_image.clone();
                let [n, k]: [usize; 2] =
                    serde_json::from_slice(&read("shape.json")?).map_err(invalid)?;
                let initial = pensieve_io::delivery::decode_bake(&read("gaussians.f32")?, n, k)
                    .map_err(invalid)?;
                let initial = AssetPoints::fresh(AssetId(*asset), initial).map_err(invalid)?;
                let m = model.manifest();
                let image = &m
                    .images
                    .first()
                    .ok_or_else(|| invalid("empty images"))?
                    .original;
                let p = Project::create_populated(path, project_id, name, |p| {
                    p.save_dataset("images", &model, input, sampling)?;
                    p.save_run(&Run {
                        config: RunConfig {
                            run_id: run.to_string(),
                            dataset_id: "images".into(),
                            scale: m.scale,
                            resolution: [image.width, image.height],
                            sample_to_image,
                            sample: TrainingSample(0),
                            max_steps: *steps,
                            rates: TrainingConfig::default().rates,
                            branch: format!("root-{run}"),
                            parent_run: None,
                        },
                        metrics: vec![],
                        evaluations: vec![],
                    })?;
                    p.save_gaussian_asset(&initial, Default::default(), 65536)?;
                    Ok(())
                })
                .map_err(storage)?;
                json!({"generation":p.metadata().revision,"images":m.images.len(),"asset":asset,"points":n})
            }
            Self::SaveAs { destination } => {
                let p = Project::open(path).map_err(storage)?;
                let copy = p.save_as(destination).map_err(storage)?;
                json!({"generation":p.metadata().revision,"copy":copy})
            }
            Self::Open { generation } => {
                let recovery = Recovery::<Project>::check(path).map_err(invalid)?;
                let p = recovery.recover(*generation).map_err(invalid)?;
                let mut v = inspect(&p)?;
                v["recovery"] = json!(recovery.report());
                v
            }
            Self::Train(t) => checkpoint::train_project(t, path, gpu, viewer, observe)?,
            Self::Branch(b) => b.apply(path, gpu, viewer)?,
            Self::Export {
                run,
                step,
                output,
                sog_version,
            } => export::export(path, *run, *step, output, *sog_version, viewer)?,
        };
        value["status"] = json!("ok");
        Ok(value)
    }
}
fn inspect(p: &Project) -> Result<Value, Error> {
    let mut assets = vec![];
    for v in p.gaussian_versions().map_err(storage)? {
        assets.push(p.gaussian_asset(v).map_err(storage)?.index);
    }
    let mut data = vec![];
    for id in p.dataset_ids().map_err(storage)? {
        let d = p.dataset(&id).map_err(storage)?;
        d.reconstruction().map_err(storage)?;
        data.push(json!(d.index()));
    }
    let mut runs = vec![];
    for id in p.run_ids().map_err(storage)? {
        let config = p.run(&id).map_err(storage)?.config;
        let steps = p.checkpoint_steps(&id).map_err(storage)?;
        let positions = steps
            .iter()
            .map(|s| p.checkpoint_position(&id, *s))
            .collect::<Result<Vec<_>, _>>()
            .map_err(storage)?;
        runs.push(json!({"config":config,"steps":steps,"positions":positions}));
    }
    let mut value = json!({"metadata":p.metadata(),"generation":p.metadata().revision,"assets":assets,"data":data,"runs":runs});
    if let Some(ws) = p.load_scene().map_err(storage)? {
        let mut d = ws.document.clone();
        let mut undo = vec![];
        let mut redo = vec![];
        let mut back = d.clone();
        while back.undo().map_err(invalid)? {
            undo.push(back.history().cursor);
        }
        while d.redo().map_err(invalid)? {
            redo.push(d.history().cursor);
        }
        value["workspace"] = json!({"scene":ws.document.live().scene(),"history":ws.document.history(),"workflow":ws.workflow,"protected":ws.protected,"undo":undo,"redo":redo});
    }
    Ok(value)
}

pub fn execute(path: &Path, action: &Action, observe: Observer) -> Result<Value, Error> {
    let source = block_on(Source::request(wgpu::Backends::METAL)).map_err(invalid)?;
    let gpu = Gpu::register(block_on(source.open()).map_err(invalid)?).map_err(invalid)?;
    let result = {
        let (viewer, preview) = BrushViewer::attach(&gpu).map_err(invalid)?;
        drop(preview);
        action.apply(path, &gpu, &viewer, observe)
    };
    finish(&gpu, result)
}
pub fn finish(gpu: &Gpu, result: Result<Value, Error>) -> Result<Value, Error> {
    gpu.handles().wait(None).map_err(invalid)?;
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let g = gpu.ledger().snapshot();
    let mut output = result.unwrap_or_else(
        |(code, message)| json!({"status":"error","code":code,"message":message,"exit_code":1}),
    );
    let info = gpu.handles().adapter().get_info();
    output["adapter"] = json!(info.name);
    output["backend"] = json!(format!("{:?}", info.backend));
    output["host_gpu"] = json!([h.active, h.reserved, g.active, g.reserved]);
    output["pid"] = json!(std::process::id());
    output["internal"] = json!(cfg!(feature = "internal-training"));
    Ok(output)
}

/// Parse `benchmark --manifest <path> --out <dir>` arguments after budget flags
/// have been stripped by the CLI entrypoint.
pub fn parse_benchmark_args<'a>(
    first: &'a str,
    rest: &'a [String],
) -> Result<(&'a Path, &'a Path), Error> {
    match (first, rest) {
        ("--manifest", [manifest, out_flag, out_dir]) if out_flag == "--out" => {
            Ok((Path::new(manifest), Path::new(out_dir)))
        }
        ("--out", [out_dir, manifest_flag, manifest]) if manifest_flag == "--manifest" => {
            Ok((Path::new(manifest), Path::new(out_dir)))
        }
        _ => Err((
            "usage",
            "benchmark requires --manifest MANIFEST.json --out DIR".to_owned(),
        )),
    }
}

#[cfg(test)]
mod benchmark_cli_tests {
    use super::*;
    use pensieve_application::pipeline::benchmark::{
        BENCHMARK_SCHEMA, BenchmarkManifest, PoseSource,
    };
    use std::collections::BTreeMap;

    #[test]
    fn parse_benchmark_args_accepts_both_flag_orders_and_rejects_bad_flags() {
        let rest = vec!["m.json".into(), "--out".into(), "/tmp/out".into()];
        let (m, o) = parse_benchmark_args("--manifest", &rest).unwrap();
        assert_eq!(m, Path::new("m.json"));
        assert_eq!(o, Path::new("/tmp/out"));

        let swapped = vec!["/tmp/out".into(), "--manifest".into(), "m.json".into()];
        let (m2, o2) = parse_benchmark_args("--out", &swapped).unwrap();
        assert_eq!(m2, Path::new("m.json"));
        assert_eq!(o2, Path::new("/tmp/out"));

        assert_eq!(
            parse_benchmark_args("--config", &rest).unwrap_err().0,
            "usage"
        );
        assert_eq!(
            parse_benchmark_args("--manifest", &["m.json".into()])
                .unwrap_err()
                .0,
            "usage"
        );
    }

    #[test]
    fn benchmark_manifest_split_hash_matches_canonical_json_contract() {
        let manifest = BenchmarkManifest {
            schema: BENCHMARK_SCHEMA,
            dataset: "office".into(),
            scene: "office64_colmap".into(),
            pose_source: PoseSource::Colmap,
            photos_dir: None,
            reconstruction_root: Some(PathBuf::from("/tmp/office64")),
            reconstruction_json: Some(PathBuf::from("/tmp/office64/reconstruction.json")),
            source_hw: Some([1058, 1883]),
            train_image_ids: vec![2, 3, 4],
            eval_image_ids: vec![1],
            long_side: 512,
            steps: 1000,
            seed: 31,
            export_ply: true,
            metadata: BTreeMap::new(),
        };
        manifest.validate().unwrap();
        let digest = manifest.split_sha256().unwrap();
        assert_eq!(digest.len(), 64);
        assert_eq!(digest, manifest.split_sha256().unwrap());
    }
}
