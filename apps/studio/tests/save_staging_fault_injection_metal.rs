#![cfg(all(target_os = "macos", feature = "fault-injection"))]

use pensieve_application::TrainingConfig;
use pensieve_application::retrain::{Destination, RunStore};
use pensieve_brush::BrushViewer;
use pensieve_core::TrainingRunId;
use pensieve_engine::{HostBatch, PackedGaussians, TrainingSample, retrain::Schedule};
use pensieve_gpu::{AllocationFault, AllocationKind, Gpu, Source};
use pensieve_project::Project;
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use pollster::block_on;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const RUN: TrainingRunId = TrainingRunId(625);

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
fn real_save_staging_fault_preserves_published_project_and_reopens() {
    let root = tempfile::tempdir().unwrap();
    let project_path = root.path().join("complete.pensieve");
    Project::create(&project_path, "625", "Save Staging").unwrap();
    let training = project_path.join("training");

    let source = block_on(Source::request(eframe::wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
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
    let expected = run.checkpoint_sha256().unwrap();
    run.save().unwrap();
    let before = tree(&project_path);

    {
        let faults = gpu.asset_store().cpu_ledger().fault_scope();
        faults.inject_next_fault(AllocationKind::SaveStaging, AllocationFault::Allocation);
        let error = run.save().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("injected GPU allocation failure")
        );
    }
    assert_eq!(tree(&project_path), before);
    drop(run);
    drop(store);

    let reopened = Project::open(&project_path).unwrap();
    assert_eq!(reopened.metadata().project_id, "625");
    drop(reopened);
    let reopened_store = RunStore::open(&training, &gpu, &brush).unwrap();
    let restored = reopened_store.restore(RUN, 1).unwrap();
    assert_eq!(restored.checkpoint_sha256().unwrap(), expected);
    println!(
        "REAL-SAVESTAGING fault=rollback published=unchanged project=Project::open restore=step-1"
    );
}
