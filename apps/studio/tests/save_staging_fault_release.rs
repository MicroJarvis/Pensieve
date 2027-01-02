#![cfg(target_os = "macos")]

use pensieve_application::TrainingConfig;
use pensieve_application::retrain::{Destination, RunStore};
use pensieve_brush::BrushViewer;
use pensieve_core::TrainingRunId;
use pensieve_engine::{HostBatch, PackedGaussians, TrainingSample, retrain::Schedule};
use pensieve_gpu::{Budget, Gpu, Source};
use pensieve_project::Project;
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use pollster::block_on;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const RUN: TrainingRunId = TrainingRunId(625);
const SAVE_STAGING_BYTES: u64 = 240;

struct Batch(Vec<u8>);

impl HostBatch<Camera> for Batch {
    fn camera(&self) -> Camera {
        Camera {
            intrinsics: Intrinsics::from_colmap([16, 16].into(), "PINHOLE", &[14., 14., 8., 8.])
                .unwrap(),
            pose: Pose::new(Default::default(), Default::default()).unwrap(),
            clip: ClipPlanes::new(0.1, 10.).unwrap(),
        }
    }

    fn rgba(&self) -> &[u8] {
        &self.0
    }

    fn masked(&self) -> bool {
        true
    }

    fn has_alpha(&self) -> bool {
        true
    }
}

fn model() -> PackedGaussians {
    let mut transforms = Vec::new();
    for [x, y, z] in [
        [-0.2, -0.2, 2.],
        [0.2, -0.2, 2.2],
        [-0.2, 0.2, 1.8],
        [0.2, 0.2, 2.1],
    ] {
        transforms.extend([x, y, z, 1., 0., 0., 0., -1.5, -1.5, -1.5]);
    }
    PackedGaussians::from_parts(4, 1, transforms, vec![0.2; 12], vec![0.1; 4]).unwrap()
}

fn batch() -> Batch {
    let mut bytes = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            bytes.extend([x as u8, y as u8, 17, 255]);
        }
    }
    Batch(bytes)
}

fn schedule() -> Schedule {
    let rates = TrainingConfig::default().rates;
    Schedule {
        initial: rates,
        position_end: 1e-6,
        steps: 4,
    }
}

fn tree(path: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(root: &Path, prefix: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(root).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            let current = entry.path();
            let relative = prefix.join(name);
            if current.is_dir() {
                visit(&current, &relative, out);
            } else {
                out.insert(relative, fs::read(current).unwrap());
            }
        }
    }

    let mut out = BTreeMap::new();
    visit(path, Path::new(""), &mut out);
    out
}

#[test]
fn release_save_staging_budget_failure_preserves_published_project() {
    let root = tempfile::tempdir().unwrap();
    let project_path = root.path().join("complete.pensieve");
    Project::create(&project_path, "625", "Save Staging Release").unwrap();
    let training = project_path.join("training");

    let source = block_on(Source::request(eframe::wgpu::Backends::METAL)).unwrap();
    let owner = block_on(source.open()).unwrap();
    let gpu = Gpu::register_with_budgets(owner.clone(), Budget::default(), 4 << 30).unwrap();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let store = RunStore::open(&training, &gpu, &brush).unwrap();
    let destination = Destination {
        run: RUN,
        asset: pensieve_core::AssetId(6250),
        schedule: schedule(),
    };
    let mut run = store.create(destination, model()).unwrap();
    run.step(TrainingSample(41), &batch()).unwrap();
    let first = run.checkpoint_sha256().unwrap();
    run.save().unwrap();
    owner.wait(None).unwrap();
    let before = tree(&project_path);

    let host = Gpu::global_cpu_ledger().unwrap();
    let snapshot = host.snapshot();
    let used = snapshot.active.saturating_add(snapshot.reserved);
    assert!(
        used < SAVE_STAGING_BYTES,
        "fixture unexpectedly consumes {used} host bytes before SaveStaging"
    );
    let constrained = Budget::STARTUP_BYTES.max(used);
    host.change_budget(Budget::Custom(constrained)).unwrap();
    let error = run.save().unwrap_err();
    assert!(error.to_string().contains("GPU budget exceeded"), "{error}");
    assert_eq!(tree(&project_path), before);
    assert_eq!(run.checkpoint_sha256().unwrap(), first);
    assert_eq!(host.snapshot().active, used);
    assert_eq!(host.snapshot().reserved, 0);

    host.change_budget(Budget::Custom(4 << 30)).unwrap();
    run.step(TrainingSample(42), &batch()).unwrap();
    let second = run.checkpoint_sha256().unwrap();
    run.save().unwrap();
    owner.wait(None).unwrap();
    drop(run);
    drop(store);

    let reopened = Project::open(&project_path).unwrap();
    assert_eq!(reopened.metadata().project_id, "625");
    drop(reopened);
    let reopened_store = RunStore::open(&training, &gpu, &brush).unwrap();
    let restored = reopened_store.restore(RUN, 2).unwrap();
    assert_eq!(restored.checkpoint_sha256().unwrap(), second);
    drop(restored);
    drop(reopened_store);

    let host = Gpu::global_cpu_ledger().unwrap().snapshot();
    let device = Gpu::global_ledger().unwrap().snapshot();
    println!(
        "host.active={} host.reserved={} gpu.active={} gpu.reserved={}",
        host.active, host.reserved, device.active, device.reserved
    );
    assert_eq!(
        (host.active, host.reserved, device.active, device.reserved),
        (0, 0, 0, 0)
    );

    println!(
        "REAL-SAVESTAGING release=budget-failure published=unchanged retry=step-2 project=Project::open"
    );
}
