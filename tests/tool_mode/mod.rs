use super::wgpu;
use pensieve_application::{
    TrainingConfig,
    retrain::{Destination, RunStore},
};
use pensieve_brush::BrushViewer;
use pensieve_core::{AssetId, TrainingRunId};
use pensieve_engine::{HostBatch, PackedGaussians, TrainingSample, retrain::Schedule};
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::camera::{Camera, ClipPlanes, Intrinsics, Pose};
use std::{path::Path, sync::Arc};
pub const SCRIPT: &[u8] = include_bytes!("script.json");
pub fn start() -> (Arc<Gpu>, BrushViewer) {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE {}", info.name);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    (Arc::new(gpu), brush)
}
pub fn release(gpu: Arc<Gpu>, _brush: BrushViewer) {
    let gpu = Arc::try_unwrap(gpu).ok().unwrap();
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    let counts = [host.active, host.reserved, device.active, device.reserved];
    println!(
        "RELEASE host active={} reserved={} gpu active={} reserved={}",
        counts[0], counts[1], counts[2], counts[3]
    );
    assert_eq!(counts, [0; 4]);
}
struct Batch(Vec<u8>);
impl HostBatch<Camera> for Batch {
    fn camera(&self) -> Camera {
        Camera {
            intrinsics: Intrinsics::from_colmap([32, 32].into(), "PINHOLE", &[29., 31., 16., 16.])
                .unwrap(),
            pose: Pose::new(
                Default::default(),
                [f64::from(self.0[0]) / 1024., 0., 0.].into(),
            )
            .unwrap(),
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
fn sample(i: u32) -> (TrainingSample, Batch) {
    let id = [41, 93, 17, 3][i as usize % 4];
    let mut bytes = Vec::new();
    for y in 0..32 {
        for x in 0..32 {
            bytes.extend([id, 2 * x + y, y + 9, if x + y / 4 >= 19 { 255 } else { 0 }]);
        }
    }
    (TrainingSample(id.into()), Batch(bytes))
}
fn model() -> PackedGaussians {
    let mut t = Vec::new();
    for p in [
        [-0.44, -0.37, 2.],
        [0.38, -0.31, 2.17],
        [-0.32, 0.41, 1.89],
        [0.41, 0.36, 2.09],
        [-0.55, -0.46, 2.5],
    ] {
        t.extend(p);
        t.extend([1., 0., 0., 0., -1.9, -2.25, -2.05]);
    }
    PackedGaussians::from_parts(
        5,
        4,
        t,
        [0.45, -0.2, 0.3, 0., 0., 0., 0., 0., 0., 0., 0., 0.].repeat(5),
        vec![-1., 0.5, 0.5, 0.5, 2.],
    )
    .unwrap()
}

pub fn seed(root: &Path, gpu: &Gpu, brush: &BrushViewer) {
    let store = RunStore::open(root, gpu, brush).unwrap();
    let mut run = store
        .create(
            Destination {
                run: TrainingRunId(10),
                asset: AssetId(100),
                schedule: Schedule {
                    initial: TrainingConfig::default().rates,
                    position_end: 1e-6,
                    steps: 2,
                },
            },
            model(),
        )
        .unwrap();
    for i in 0..2 {
        let (s, b) = sample(i);
        let r = run.step(s, &b).unwrap();
        assert_eq!(r.step, i + 1);
        assert!(r.visible > 0);
        let hash = run.save().unwrap();
        println!("STEP {} {}", r.step, hash);
        if i == 0 {
            use pensieve_editor::workspace::{Action, with_run};
            let script = serde_json::from_slice(SCRIPT).unwrap();
            with_run(&run, &script, |session| {
                let old = session.state()?;
                assert_eq!(old["training"], "Running");
                assert_eq!(old["checkpoint_sha256"], hash);
                assert!(
                    session
                        .execute(
                            Action::Retrain {
                                run: 20,
                                asset: 300,
                                steps: 5
                            },
                            None
                        )
                        .unwrap_err()
                        .to_string()
                        .contains("training running")
                );
                assert_eq!(old, session.state()?);
                Ok(())
            })
            .unwrap();
            assert!(!store.path(TrainingRunId(20)).exists());
            assert_eq!(run.checkpoint_sha256().unwrap(), hash);
        }
    }
}
