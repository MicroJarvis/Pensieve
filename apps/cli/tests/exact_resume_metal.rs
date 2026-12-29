//! Fresh Metal lease per process. Only the test fixture can import a fault,
//! using production decode, device verification and publication barriers.
#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    dataset::{Dataset, context::Inputs},
};
use pensieve_brush::{BrushLoader, BrushViewer};
use pensieve_engine::{
    PackedGaussians, TrainingSample,
    checkpoint::{Binding, Cursor},
    retrain::Schedule,
};
use pensieve_gpu::{Gpu, Source};
use pensieve_project::{Project, Run, RunConfig, Sampling};
use pensieve_scene::{AssetId, AssetPoints, camera::ClipPlanes};
use pollster::block_on;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[path = "checkpoint_publish_metal/fixture.rs"]
mod fixture;
#[path = "checkpoint_publish_metal/setup.rs"]
mod setup;

fn clip() -> ClipPlanes {
    ClipPlanes::new(0.1, 10.).unwrap()
}
fn schedule() -> Schedule {
    Schedule {
        initial: TrainingConfig::default().rates,
        position_end: 1e-6,
        steps: 8,
    }
}

fn fault(gpu: &Gpu, brush: &BrushViewer, path: &Path) {
    let project = Project::open(path).unwrap();
    let d = project.dataset("images").unwrap();
    let data = Dataset::synthetic(
        &d.reconstruction().unwrap(),
        &d.index().root,
        clip(),
        &d.index().sampling.validation,
    )
    .unwrap();
    let views = Inputs::Shuffled(&data);
    let binding = Binding {
        dataset: d.checkpoint_fingerprint(clip()).unwrap(),
        run: 10,
        asset: 100,
        lineage: None,
    };
    let model = project
        .gaussian_asset(pensieve_scene::PointVersion {
            asset: AssetId(100),
            topology: 0,
            data: 0,
        })
        .unwrap()
        .points;
    let mut trainer = brush
        .fixed_trainer(model.parameters().clone(), schedule())
        .unwrap();
    let seed = env::var("P180_SEED").unwrap().parse().unwrap();
    let stream = Box::new(
        data.prefetch(Cursor { seed, position: 0 }, 2, Box::new(BrushLoader))
            .unwrap(),
    );
    #[cfg(feature = "internal-training")]
    let mut gate = trainer
        .synthetic_replacement_boundary(gpu, binding, stream, 4, None)
        .unwrap();
    #[cfg(not(feature = "internal-training"))]
    let mut gate = trainer
        .owned_step_boundary(gpu, binding, stream, None)
        .unwrap();
    let bytes = fs::read(path.parent().unwrap().join("fault.pctx")).unwrap();
    let expected = env::var("P180_EXPECT").unwrap();
    let result = views.restore(&mut gate, &bytes, 5);
    if expected != "publish" {
        let err = result.unwrap_err();
        assert_eq!(format!("{err:?}"), expected);
        let disk = gate.contract().payload_blocks(4, &bytes, None).unwrap_err();
        println!("REJECT180 {err:?} directory={disk:?}");
        assert!(gate.capture().is_err());
        return;
    }
    result.unwrap();
    assert_eq!(views.capture(&gate).unwrap(), bytes);
    let checkpoint = project
        .prepare_checkpoint(gate.contract(), clip(), &gate.capture().unwrap(), bytes)
        .unwrap();
    project.publish_checkpoint(checkpoint).unwrap();
}

#[test]
fn exact_resume_metal() {
    let gpu = Gpu::register(
        block_on(
            block_on(Source::request(wgpu::Backends::METAL))
                .unwrap()
                .open(),
        )
        .unwrap(),
    )
    .unwrap();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE180 {:?} pid={}", info.name, std::process::id());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("audit.pensieve");
    let import = env::var_os("P180_FAULT");
    if let Some(target) = &import {
        fault(&gpu, &brush, Path::new(target));
    } else {
        let mut parts = fixture::model().into_parts();
        if cfg!(feature = "internal-training") {
            parts.2[1] = -9.;
        }
        let initial = PackedGaussians::from_parts(4, 4, parts.0, parts.1, parts.2).unwrap();
        setup::create(&path, &gpu, &brush, initial);
    }
    drop(brush);
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let d = gpu.ledger().snapshot();
    let totals = [h.active, h.reserved, d.active, d.reserved];
    println!("RELEASE180 {totals:?}");
    assert_eq!(totals, [0; 4]);
    if import.is_none() {
        let script =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/training/exact_resume.py");
        let status = Command::new("python3")
            .args(["-I", "-B", "-u"])
            .arg(script)
            .arg(env!("CARGO_BIN_EXE_pensieve-cli"))
            .arg(env::current_exe().unwrap())
            .arg(&path)
            .arg(if cfg!(feature = "internal-training") {
                "internal"
            } else {
                "default"
            })
            .status()
            .unwrap();
        assert!(status.success());
    }
}
