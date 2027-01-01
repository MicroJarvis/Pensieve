#![cfg(all(target_os = "macos", feature = "fault-injection"))]

use pensieve_application::viewer::Viewer;
use pensieve_brush::BrushViewer;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{AllocationFault, AllocationKind, Gpu, Source};
use pensieve_scene::{
    AssetId, EditMasks,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::{DoubleBuffer, ModelRequest};

const ASSET: AssetId = AssetId(184);
const SIZE: [u32; 2] = [64, 64];

fn camera() -> Camera {
    Camera {
        pose: Pose::new(Default::default(), Default::default()).unwrap(),
        clip: ClipPlanes::new(0.5, 20.).unwrap(),
        intrinsics: Intrinsics::from_colmap(SIZE.into(), "PINHOLE", &[48., 48., 32., 32.]).unwrap(),
    }
}

fn model() -> PackedGaussians {
    let mut transforms = Vec::new();
    for [x, y, z] in [
        [-0.4, -0.2, 2.],
        [0.3, -0.1, 3.],
        [-0.2, 0.3, 4.],
        [0.4, 0.2, 5.],
    ] {
        transforms.extend([x, y, z, 1., 0., 0., 0., -1.2, -1.2, -1.2]);
    }
    PackedGaussians::from_parts(
        4,
        1,
        transforms,
        vec![0.2, -0.3, 0.4, 0.1].repeat(3),
        vec![1.; 4],
    )
    .unwrap()
}

fn publish(viewer: &mut Viewer, brush: &BrushViewer) {
    let source = model();
    let mut upload = brush
        .assets(viewer.gpu())
        .begin(ASSET, source.len(), 1, source.len())
        .unwrap();
    upload.write(&source, || {}).unwrap();
    let version = upload
        .finish_with_masks(EditMasks::new(source.len()).unwrap())
        .unwrap()
        .publish()
        .unwrap();
    viewer
        .import(version, "sorting fault asset".into())
        .unwrap();
}

fn ledger(gpu: &Gpu) -> [u64; 4] {
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    [host.active, host.reserved, device.active, device.reserved]
}

#[test]
fn real_brush_viewer_sorting_fault_keeps_last_frame_and_recovers() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let mut viewer = Viewer::new(gpu);
    publish(&mut viewer, &brush);
    let request = ModelRequest::from_camera(ASSET, camera());
    let mut frames = DoubleBuffer::default();

    brush
        .render_selection(viewer.gpu(), &mut frames, 1, request.clone())
        .unwrap();
    viewer.gpu().handles().wait(None).unwrap();
    assert_eq!(frames.ready(), Some(1));

    {
        let faults = viewer.gpu().fault_scope();
        faults.inject_next_fault(AllocationKind::Sorting, AllocationFault::Allocation);
        let error = brush
            .render_selection(viewer.gpu(), &mut frames, 2, request.clone())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("injected GPU allocation failure")
        );
    }
    assert_eq!(frames.ready(), Some(1));

    brush
        .render_selection(viewer.gpu(), &mut frames, 2, request)
        .unwrap();
    viewer.gpu().handles().wait(None).unwrap();
    assert_eq!(frames.ready(), Some(2));
    frames.close();
    viewer.close_scene().unwrap();
    drop(brush);
    viewer.gpu().handles().wait(None).unwrap();
    viewer.gpu().collect_reclaimable();
    assert_eq!(ledger(viewer.gpu()), [0; 4]);
}
