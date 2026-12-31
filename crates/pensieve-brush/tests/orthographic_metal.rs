//! Headless Metal replacement cases for the orthographic viewport path.
#![cfg(target_os = "macos")]

use pensieve_application::viewer::Viewer;
use pensieve_brush::BrushViewer;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{
    AssetId, EditMasks, InstanceState,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::{DoubleBuffer, ModelRequest, ProjectionMode};

#[path = "../../pensieve-ui/tests/support/readback.rs"]
mod readback;

const SIZE: [u32; 2] = [320, 200];
const NEAR_ASSET: AssetId = AssetId(226);
const FAR_ASSET: AssetId = AssetId(227);
const EDGE_ASSET: AssetId = AssetId(228);

fn camera() -> Camera {
    Camera {
        pose: Pose::new(Default::default(), Default::default()).unwrap(),
        clip: ClipPlanes::new(0.5, 20.0).unwrap(),
        intrinsics: Intrinsics::from_colmap(SIZE.into(), "PINHOLE", &[200., 200., 160., 100.])
            .unwrap(),
    }
}

fn camera_with_translation(z: f64) -> Camera {
    Camera {
        pose: Pose::new(Default::default(), [0.0, 0.0, z].into()).unwrap(),
        clip: ClipPlanes::new(0.5, 20.0).unwrap(),
        intrinsics: Intrinsics::from_colmap(SIZE.into(), "PINHOLE", &[200., 200., 160., 100.])
            .unwrap(),
    }
}

fn publish(viewer: &mut Viewer, brush: &BrushViewer, asset: AssetId, z: f32) {
    publish_at(viewer, brush, asset, 0.0, 0.0, z, 0.35);
}

fn publish_at(
    viewer: &mut Viewer,
    brush: &BrushViewer,
    asset: AssetId,
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
) {
    let log_radius = radius.ln();
    let transforms = [
        x, y, z, 1.0, 0.0, 0.0, 0.0, log_radius, log_radius, log_radius,
    ];
    let source =
        PackedGaussians::from_parts(1, 1, transforms.to_vec(), vec![0.0; 3], vec![3.0_f32.ln()])
            .unwrap();
    let masks = EditMasks::new(1).unwrap();
    let mut upload = brush.assets(viewer.gpu()).begin(asset, 1, 1, 1).unwrap();
    upload.write(&source, || {}).unwrap();
    let version = upload.finish_with_masks(masks).unwrap().publish().unwrap();
    viewer
        .import(version, "orthographic replacement".into())
        .unwrap();
}

fn render(brush: &BrushViewer, gpu: &Gpu, request: ModelRequest) -> Vec<u8> {
    brush.export_rgb(gpu, request).unwrap()
}

fn render_readback(brush: &BrushViewer, gpu: &Gpu, request: ModelRequest) -> Vec<u8> {
    let mut frames = DoubleBuffer::default();
    brush
        .render_selection(gpu, &mut frames, 1, request)
        .unwrap();
    gpu.handles().wait(None).unwrap();
    let frame = frames.take(Some(1)).unwrap();
    let rgb = readback::rgba(gpu, &frame)
        .into_iter()
        .flat_map(|pixel| pixel[..3].to_vec())
        .collect::<Vec<_>>();
    drop(frame);
    frames.close();
    rgb
}

fn bounds_y(image: &[u8], y0: usize, y1: usize) -> (usize, usize, usize, usize) {
    let width = SIZE[0] as usize;
    let mut min_x = width;
    let mut max_x = 0;
    let mut min_y = y1;
    let mut max_y = y0;
    for y in y0..y1 {
        for x in 0..width {
            let index = 3 * (y * width + x);
            if image[index..index + 3].iter().any(|&value| value > 2) {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    assert!(min_x < width && min_y < y1, "empty replacement region");
    (min_x, max_x, min_y, max_y)
}

fn width(bounds: (usize, usize, usize, usize)) -> usize {
    bounds.1 - bounds.0 + 1
}

fn centroid(image: &[u8]) -> (f64, f64) {
    let width = SIZE[0] as usize;
    let mut weight = 0.0;
    let mut x = 0.0;
    let mut y = 0.0;
    for row in 0..SIZE[1] as usize {
        for column in 0..width {
            let index = 3 * (row * width + column);
            let value =
                f64::from(image[index]) + f64::from(image[index + 1]) + f64::from(image[index + 2]);
            weight += value;
            x += value * column as f64;
            y += value * row as f64;
        }
    }
    assert!(weight > 0.0, "empty image");
    (x / weight, y / weight)
}

#[test]
fn orthographic_replacement_cases_headless_metal() {
    let adapter = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(adapter.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE {} {:?}", info.name, info.backend);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let mut viewer = Viewer::new(gpu);
    publish(&mut viewer, &brush, NEAR_ASSET, 2.0);
    publish(&mut viewer, &brush, FAR_ASSET, 8.0);
    publish_at(&mut viewer, &brush, EDGE_ASSET, 10.0, 0.0, 2.0, 1.5);
    {
        let gpu = viewer.gpu();
        let camera = camera();

        let perspective = ModelRequest::from_camera(NEAR_ASSET, camera);
        let baseline = render(&brush, gpu, perspective.clone());
        let repeat = render(&brush, gpu, perspective.clone());
        assert_eq!(baseline, repeat);
        let readback = render_readback(&brush, gpu, perspective.clone());
        assert_eq!(baseline, readback);
        println!(
            "PERSPECTIVE baseline_bytes={} zero_diff=true",
            baseline.len()
        );

        let near_ortho_camera = camera_with_translation(3.0);
        let far_ortho_camera = camera_with_translation(-3.0);
        let tint_state = InstanceState {
            tint: [255, 0, 0],
            opacity: 128,
            ..Default::default()
        };
        let single = ModelRequest::from_camera(NEAR_ASSET, near_ortho_camera)
            .with_instance_state(tint_state)
            .with_projection(ProjectionMode::Orthographic);
        let scene = ModelRequest::from_instances(
            viewer.project().unwrap(),
            Some(pensieve_scene::SceneNodeId(3)),
            [pensieve_scene::SceneNodeId(3)],
            SIZE,
        )
        .unwrap()
        .with_camera(near_ortho_camera)
        .with_instance_state(tint_state)
        .with_projection(ProjectionMode::Orthographic);
        let single_pixels = render(&brush, gpu, single);
        let scene_pixels = render(&brush, gpu, scene);
        let mismatches = single_pixels
            .iter()
            .zip(&scene_pixels)
            .filter(|(a, b)| a != b)
            .count();
        let max_abs = single_pixels
            .iter()
            .zip(&scene_pixels)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        println!("SINGLE_MULTI diagnostics mismatches={mismatches} max_abs={max_abs}");
        assert!(
            max_abs <= 1,
            "single/multi pixel drift exceeds one channel: {max_abs}"
        );
        println!(
            "SINGLE_MULTI pixels={} max_abs={max_abs} mismatches={mismatches}",
            single_pixels.len()
        );
        let red = single_pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| u64::from(pixel[0]))
            .sum::<u64>();
        let green = single_pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| u64::from(pixel[1]))
            .sum::<u64>();
        let blue = single_pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| u64::from(pixel[2]))
            .sum::<u64>();
        assert!(red > 0 && green == 0 && blue == 0, "tint was not preserved");
        println!("INSTANCE tint=[255,0,0] opacity=128 rgb_sum={red},{green},{blue}");

        let near_geometry = render(
            &brush,
            gpu,
            ModelRequest::from_camera(NEAR_ASSET, near_ortho_camera)
                .with_projection(ProjectionMode::Orthographic),
        );
        let far_geometry = render(
            &brush,
            gpu,
            ModelRequest::from_camera(FAR_ASSET, far_ortho_camera)
                .with_projection(ProjectionMode::Orthographic),
        );
        let near_bounds = bounds_y(&near_geometry, 0, 200);
        let far_bounds = bounds_y(&far_geometry, 0, 200);
        let equal = width(near_bounds).abs_diff(width(far_bounds));
        assert!(equal <= 1, "orthographic widths differ by {equal} px");
        println!(
            "ORTHOGRAPHIC left_width={} right_width={} delta_px={equal}",
            width(near_bounds),
            width(far_bounds)
        );

        let perspective_near = bounds_y(&baseline, 0, 200);
        let perspective_far = bounds_y(
            &render(&brush, gpu, ModelRequest::from_camera(FAR_ASSET, camera)),
            0,
            200,
        );
        let near = width(perspective_near) as f64;
        let far = width(perspective_far) as f64;
        let ratio = near / far;
        println!(
            "PERSPECTIVE near_width={} far_width={} ratio={ratio:.6}",
            width(perspective_near),
            width(perspective_far)
        );
        assert!((3.0..=5.0).contains(&ratio), "perspective ratio {ratio}");

        let (cx, cy) = centroid(&single_pixels);
        assert!((cx - 160.0).abs() <= 1.0 && (cy - 100.0).abs() <= 1.0);
        println!("ORTHOGRAPHIC centroid=({cx:.3},{cy:.3}) cpu_gpu_delta<=1px");

        let edge = render(
            &brush,
            gpu,
            ModelRequest::from_camera(EDGE_ASSET, near_ortho_camera)
                .with_projection(ProjectionMode::Orthographic),
        );
        let edge_bounds = bounds_y(&edge, 0, 200);
        assert_eq!(edge_bounds.1, SIZE[0] as usize - 1);
        println!("EDGE outside-center footprint bounds={edge_bounds:?} edge_pixel_lit=true");
    }

    viewer.remove(pensieve_scene::SceneNodeId(3)).unwrap();
    viewer.remove(pensieve_scene::SceneNodeId(4)).unwrap();
    viewer.remove(pensieve_scene::SceneNodeId(5)).unwrap();
    drop(brush);
    viewer.gpu().handles().wait(None).unwrap();
    viewer.collect().unwrap();
    let gpu = viewer.share_gpu();
    drop(viewer);
    gpu.handles().wait(None).unwrap();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    println!("LEDGER Host={host:?} GPU={device:?}");
    assert_eq!(
        [host.active, host.reserved, device.active, device.reserved],
        [0; 4]
    );
    println!("PASS orthographic Metal replacement cases and four-ledger zero");
}
