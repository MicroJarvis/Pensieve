//! #156. One registration in a dedicated process. No window or swapchain.
#![cfg(target_os = "macos")]

#[path = "support/modifier.rs"]
mod support;
use pensieve_application::editing::{EditKind, EditScheduler};
use pensieve_brush::BrushViewer;
use pensieve_editor::{
    ColorCorrection, ColorSelectQuery, ColorSpace, CropKeep, CropVolume, Modifier,
    ModifierEvaluator, ModifierId, ModifierNode, ModifierScope, Operation, SelectionSet,
    ShEvaluation, Transform,
};
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{AssetId, EvaluatedScene, SceneNodeId, StablePointId, camera::Pose};
use pensieve_viewport::ModelRequest;
use std::sync::Arc;
use support::{HEIGHT, WIDTH, bytes, camera, highlights};

const ASSET: AssetId = AssetId(156);
const A: SceneNodeId = SceneNodeId(1);
const B: SceneNodeId = SceneNodeId(2);
const FIRST: ModifierId = ModifierId(1);
const SECOND: ModifierId = ModifierId(2);
const K: usize = 16;
const C0: f64 = 0.28209479177387814;
const COLORS: [[f64; 3]; 8] = [
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [0.5; 3],
    [1.; 3],
    [0.; 3],
    [0.5; 3],
    [0.35; 3],
];
const SELECTED: u8 = 0b0100_1001;

fn model() -> PackedGaussians {
    let mut transforms = Vec::new();
    let mut sh = Vec::new();
    for (row, rgb) in COLORS.into_iter().enumerate() {
        let x = (row % 4) as f32 - 1.5;
        let y = (row / 4) as f32 - 0.5;
        transforms.extend([x, y, 2., 1., 0., 0., 0., -3.5, -3.5, -3.5]);
        let mut bands = [[-0.; 3]; K];
        bands[0] = rgb.map(|v| ((v - 0.5) / C0) as f32);
        if row >= 6 {
            bands[3] = [0.75, -0.4, 0.2];
            bands[6] = [-0.1, 0.22, 0.05];
            bands[12] = [0.18, -0.06, 0.27];
        }
        sh.extend(bands.into_iter().flatten());
    }
    PackedGaussians::from_parts(8, K, transforms, sh, vec![3.; 8]).unwrap()
}

// Scalar oracle. Work on radiance rather than building the modifier matrix.
// Recover a directional coefficient by differencing F(h) and F(0).
fn correct(mut rgb: [f64; 3], chain: &[ColorCorrection]) -> [f64; 3] {
    for c in chain {
        for (v, gain) in rgb.iter_mut().zip(c.gain) {
            *v = *v * f64::from(gain) + f64::from(c.bias);
        }
        let y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        rgb = rgb
            .map(|v| 0.5 + f64::from(c.contrast) * (y + f64::from(c.saturation) * (v - y) - 0.5));
    }
    rgb
}

struct Expected<'a> {
    chain: &'a [ColorCorrection],
    scope: u8,
    combined: bool,
}

impl Expected<'_> {
    fn chain_for(&self, row: usize) -> &[ColorCorrection] {
        if self.scope & (1 << row) != 0 {
            self.chain
        } else {
            &[]
        }
    }

    fn check(&self, raw: &PackedGaussians, scene: &EvaluatedScene) {
        let mut errors = [0f64; 2];
        let mut expected_transforms = raw.transforms().to_vec();
        for (row, values) in expected_transforms
            .as_chunks_mut::<10>()
            .0
            .iter_mut()
            .enumerate()
        {
            if self.combined {
                values[0] += 0.125;
            }
            assert_eq!(scene.is_visible(row), !self.combined || row >= 4);
            let source = raw.point(row).unwrap();
            let actual = scene.parameters().point(row).unwrap();
            assert_eq!(
                actual.opacity_logit.to_bits(),
                source.opacity_logit.to_bits()
            );
            let chain = self.chain_for(row);
            let zero = correct([0.; 3], chain);
            for (j, (&h, &out)) in source.sh.iter().zip(actual.sh).enumerate() {
                if chain.is_empty() {
                    assert_eq!(out.map(f32::to_bits), h.map(f32::to_bits));
                }
                let target = if j == 0 {
                    correct(h.map(|v| 0.5 + C0 * f64::from(v)), chain).map(|v| (v - 0.5) / C0)
                } else {
                    let high = correct(h.map(f64::from), chain);
                    std::array::from_fn(|i| high[i] - zero[i])
                };
                let index = usize::from(j != 0);
                for (v, want) in out.into_iter().zip(target) {
                    let err = (f64::from(v) - want).abs();
                    assert!(err <= 5e-7, "row={row} band={j} err={err}");
                    errors[index] = errors[index].max(err);
                }
            }
        }
        assert_eq!(scene.parameters().transforms(), expected_transforms);
        eprintln!(
            "scope={:#x} nodes={} combined={} max_abs_dc={} max_abs_high={}",
            self.scope,
            self.chain.len(),
            self.combined,
            errors[0],
            errors[1]
        );
    }

    // Independent f64 pinhole renderer for these disjoint spherical splats.
    // Evaluate the original SH at each view, then correct the resulting RGB.
    // J sigma² I Jᵀ + 0.3 I is the blurred screen-space covariance.
    fn render(&self, raw: &PackedGaussians, eye: f64) -> Vec<u8> {
        let mut frame = vec![0; WIDTH * HEIGHT * 3];
        for row in 0..raw.len() {
            if self.combined && row < 4 {
                continue;
            }
            let p = raw.point(row).unwrap();
            let [mut x, y, z] = p.position.map(f64::from);
            x += if self.combined { 0.125 } else { 0. };
            x -= eye;
            let norm = (x * x + y * y + z * z).sqrt();
            let vz = z / norm;
            let rgb = std::array::from_fn(|i| {
                let h = |j: usize| f64::from(p.sh[j][i]);
                0.5 + C0 * h(0) - 0.4886025119 * (x / norm) * h(3)
                    + 0.3153915653 * (3. * vz * vz - 1.) * h(6)
                    + 0.3731763326 * (5. * vz * vz - 3.) * vz * h(12)
            });
            let corrected = correct(rgb, self.chain_for(row));
            let (u, v) = (x / z, y / z);
            let factor = (128. * (-3.5f64).exp() / z).powi(2);
            let (a, b, d) = (
                factor * (1. + u * u) + 0.3,
                factor * u * v,
                factor * (1. + v * v) + 0.3,
            );
            let opacity = 1. / (1. + (-3f64).exp());
            let (cx, cy) = ((128. + 128. * u) as usize, (96. + 128. * v) as usize);
            // Support at 1/255 alpha lies within ten pixels on both axes.
            for py in cy - 10..=cy + 10 {
                for px in cx - 10..=cx + 10 {
                    let (dx, dy) = (px as f64 - cx as f64, py as f64 - cy as f64);
                    let sigma =
                        0.5 * (d * dx * dx - 2. * b * dx * dy + a * dy * dy) / (a * d - b * b);
                    let alpha = opacity * (-sigma).exp();
                    if alpha >= 1. / 255. {
                        let i = 3 * (py * WIDTH + px);
                        frame[i..i + 3].copy_from_slice(
                            &corrected.map(|c| (255. * alpha * c.clamp(0., 1.)).round() as u8),
                        );
                    }
                }
            }
        }
        frame
    }
}

fn request(eye: f64) -> ModelRequest {
    let mut view = camera();
    view.pose = Pose::from_colmap([1., 0., 0., 0.], [-eye, 0., 0.].into()).unwrap();
    ModelRequest::from_camera(ASSET, view)
}

fn query(rgb: [f64; 3]) -> ColorSelectQuery {
    ColorSelectQuery::new(
        rgb.map(|v| v as f32),
        0.001,
        ColorSpace::LinearRgb,
        ShEvaluation::DcOnly,
        [0.; 3],
    )
}

fn exercise(gpu: &Gpu, brush: &BrushViewer) {
    let store = brush.assets(gpu);
    let raw = model();
    let mut upload = store.begin(ASSET, raw.len(), K, raw.len()).unwrap();
    upload.write(&raw, || {}).unwrap();
    let version = upload.finish().unwrap().publish().unwrap();
    let host = store.get(ASSET).unwrap();
    let points = host.points();
    let snapshot = points.snapshot_at(version).unwrap();
    let mut run = EditScheduler::<(), (), ()>::published(host.clone()).unwrap();
    let edit = run.request_edit(EditKind::Select).unwrap();
    run.confirm_pause(edit).unwrap();
    let lease = run.acquire(edit).unwrap();
    let frame = run.preview().unwrap();
    let lock = |node| run.pick_instance(lease, &frame, node).unwrap();
    let mut selection = SelectionSet::default();
    for (node, index) in [(A, 0), (B, 1)] {
        let source = lock(node);
        selection.sync(gpu, &source).unwrap();
        selection
            .apply_color_select(gpu, &source, query(COLORS[index]), Operation::Replace)
            .unwrap();
    }
    selection
        .apply_color_select(gpu, &lock(A), query(COLORS[3]), Operation::Union)
        .unwrap();
    assert_eq!(selection.read_words(gpu, A).unwrap(), [u32::from(SELECTED)]);
    assert_eq!(selection.read_words(gpu, B).unwrap(), [2]);
    let scope = selection.modifier_scope(&lock(A)).unwrap();
    assert_eq!(scope, ModifierScope::ids([1, 4, 7].map(StablePointId)));
    assert_ne!(
        highlights(gpu, &selection, &lock(A)),
        highlights(gpu, &selection, &lock(B))
    );

    let views = [0., 0.25];
    let baseline = views.map(|eye| brush.export_rgb(gpu, request(eye)).unwrap());
    let peer = Arc::new(ModifierEvaluator::new(points).evaluate(points).unwrap());
    let check = |label: &str, scene: EvaluatedScene, expected: Expected<'_>| {
        let scene = Arc::new(scene);
        let edited = lock(A).with_evaluated(scene.clone()).unwrap();
        let other = lock(B).with_evaluated(peer.clone()).unwrap();
        assert!(std::ptr::eq(edited.input().points, other.input().points));
        assert_eq!(scene.source_version(), version);
        assert_eq!(scene.ids(), snapshot.ids());
        expected.check(&raw, &scene);
        let restore = expected.chain.is_empty() && !expected.combined;
        if restore {
            assert!(scene.is_bypassed());
            assert_eq!(scene.parameter_bytes(), bytes(&raw));
        }
        let frames = std::array::from_fn::<_, 2, _>(|index| {
            let eye = views[index];
            let render = |s| {
                brush
                    .export_rgb(gpu, request(eye).with_evaluated(s).unwrap())
                    .unwrap()
            };
            let rgb = render(scene.clone());
            let reference = expected.render(&raw, eye);
            assert_eq!(rgb.len(), reference.len());
            let max = rgb
                .iter()
                .zip(&reference)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            let changed = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .zip(baseline[index].as_chunks::<3>().0)
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "state={label} eye={eye} pixels={} rgb_max_error={max} changed_pixels={changed}",
                WIDTH * HEIGHT
            );
            assert!(max <= 1);
            assert_eq!(changed == 0, restore);
            assert!(render(peer.clone()) == baseline[index]);
            rgb
        });
        if !expected.combined {
            let center = |i: usize, x: usize| {
                let start = 3 * (128 * WIDTH + x);
                &frames[i][start..start + 3]
            };
            assert_ne!(
                center(0, 160),
                center(1, 144),
                "directional lobe must move with eye"
            );
        }
        assert!(snapshot.matches(points) && scene.matches_source(points));
        assert_eq!(bytes(&snapshot.parameters), bytes(&raw));
        assert_eq!(bytes(points.parameters()), bytes(&raw));
        BrushViewer::check_parameters(gpu, ASSET).unwrap();
        eprintln!("source host_diff=0 resident_diff=0 peer_diff=0");
        (scene, frames)
    };
    let mut stack = ModifierEvaluator::from_snapshot(snapshot.clone());
    let gain = ColorCorrection::new([0.55, 0.8, 0.7], 0., 1., 1.).unwrap();
    let adjust = ColorCorrection::new([1.2, 0.65, 0.95], 0.12, 0.6, 1.15).unwrap();
    let color = Modifier::ColorCorrection;
    fn all(chain: &[ColorCorrection]) -> Expected<'_> {
        Expected {
            chain,
            scope: u8::MAX,
            combined: false,
        }
    }
    let scoped = || Expected {
        chain: std::slice::from_ref(&adjust),
        scope: SELECTED,
        combined: false,
    };
    stack.add(ModifierNode::new(FIRST, color(gain))).unwrap();
    check("gain", stack.evaluate(points).unwrap(), all(&[gain]));
    stack.add(ModifierNode::new(SECOND, color(adjust))).unwrap();
    let (_, forward) = check(
        "gain-adjust",
        stack.evaluate(points).unwrap(),
        all(&[gain, adjust]),
    );
    assert_eq!(stack.cache_stats().reused_nodes, 1);
    stack.reorder(SECOND, 0).unwrap();
    let (_, reverse) = check(
        "adjust-gain",
        stack.evaluate(points).unwrap(),
        all(&[adjust, gain]),
    );
    assert!(forward != reverse);
    stack.remove(FIRST).unwrap();
    stack.set_scope(SECOND, scope).unwrap();
    let (published, selected_frames) =
        check("selection", stack.evaluate(points).unwrap(), scoped());

    // Re-select against the corrected output. This live edit cannot change
    // either the frozen modifier scope or the other instance's bitmap.
    let corrected = lock(A).with_evaluated(published.clone()).unwrap();
    selection
        .apply_color_select(
            gpu,
            &corrected,
            query(correct(COLORS[3], &[adjust])),
            Operation::Replace,
        )
        .unwrap();
    assert_eq!(selection.read_words(gpu, A).unwrap(), [0b0100_1000]);
    assert_eq!(selection.read_words(gpu, B).unwrap(), [2]);
    let mut replay = ModifierEvaluator::new(points);
    replay.add(stack.nodes()[0].clone()).unwrap();
    let (again, replayed) = check("replay", replay.evaluate(points).unwrap(), scoped());
    assert_eq!(again.parameter_bytes(), published.parameter_bytes());
    assert!(replayed == selected_frames);

    for bad in [
        ColorCorrection {
            gain: [-1.; 3],
            ..adjust
        },
        ColorCorrection {
            bias: f32::NAN,
            ..adjust
        },
        ColorCorrection {
            contrast: f32::INFINITY,
            ..adjust
        },
        ColorCorrection {
            saturation: -1.,
            ..adjust
        },
        ColorCorrection {
            contrast: -1.,
            ..adjust
        },
        ColorCorrection { bias: 2., ..adjust },
    ] {
        assert!(stack.set_modifier(SECOND, color(bad)).is_err());
    }
    assert!(stack.add(stack.nodes()[0].clone()).is_err());
    assert!(
        stack
            .set_scope(SECOND, ModifierScope::ids([StablePointId(99)]))
            .is_err()
    );
    assert!(stack.reorder(SECOND, 1).is_err());
    let (unchanged, after) = check("rejected", stack.evaluate(points).unwrap(), scoped());
    assert_eq!(unchanged.stack_version(), published.stack_version());
    assert!(std::ptr::eq(unchanged.parameters(), published.parameters()));
    assert!(after == selected_frames);
    for label in ["reset", "disable", "stack-off", "remove"] {
        match label {
            "reset" => stack
                .set_modifier(SECOND, color(ColorCorrection::default()))
                .unwrap(),
            "disable" => stack.set_enabled(SECOND, false).unwrap(),
            "stack-off" => stack.set_stack_enabled(false).unwrap(),
            "remove" => {
                stack.remove(SECOND).unwrap();
            }
            _ => unreachable!(),
        }
        check(label, stack.evaluate(points).unwrap(), all(&[]));
        match label {
            "reset" => stack.set_modifier(SECOND, color(adjust)).unwrap(),
            "disable" => stack.set_enabled(SECOND, true).unwrap(),
            "stack-off" => stack.set_stack_enabled(true).unwrap(),
            "remove" => break,
            _ => unreachable!(),
        }
        let (_, restored) = check("re-enable", stack.evaluate(points).unwrap(), scoped());
        assert!(restored == selected_frames);
    }

    let translated = Transform {
        translation: [0.125, 0., 0.],
        ..Default::default()
    };
    stack
        .add(ModifierNode::new(
            ModifierId(3),
            Modifier::Transform(translated),
        ))
        .unwrap();
    let crop = CropVolume::sphere(
        Transform {
            translation: [0.625, -0.5, 2.],
            ..Default::default()
        },
        0.05,
        CropKeep::KeepOutside,
    )
    .unwrap();
    stack
        .add(ModifierNode::new(ModifierId(4), Modifier::Crop(crop)))
        .unwrap();
    for (id, row, m) in [
        (5, 1, Modifier::Hide),
        (6, 2, Modifier::LogicalDelete),
        (7, 4, Modifier::noise_removal(0.25, 1.).unwrap()),
    ] {
        let mut n = ModifierNode::new(ModifierId(id), m);
        n.scope = ModifierScope::ids([StablePointId(row)]);
        stack.add(n).unwrap();
    }
    stack.add(ModifierNode::new(SECOND, color(adjust))).unwrap();
    let combined = || Expected {
        combined: true,
        ..all(std::slice::from_ref(&adjust))
    };
    let (last, filtered) = check("combined", stack.evaluate(points).unwrap(), combined());
    stack.reorder(SECOND, 1).unwrap();
    let (early, moved) = check(
        "combined-reorder",
        stack.evaluate(points).unwrap(),
        combined(),
    );
    assert_eq!(stack.cache_stats().reused_nodes, 1);
    assert_eq!(last.parameter_bytes(), early.parameter_bytes());
    assert!(filtered == moved);
    stack.clear().unwrap();
    check("clear", stack.evaluate(points).unwrap(), all(&[]));
    run.release(lease).unwrap();
}

#[test]
fn color_correction_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    exercise(&gpu, &brush);
    gpu.release_asset(ASSET).unwrap();
    gpu.handles().wait(None).unwrap();
    assert!(gpu.asset_store().get(ASSET).is_none());
    let device = gpu.ledger().snapshot();
    let host = gpu.asset_store().cpu_ledger().snapshot();
    assert_eq!(
        (device.active, device.reserved, host.active, host.reserved),
        (0, 0, 0, 0)
    );
    eprintln!(
        "#156 Metal PASS device={} active={} reserved={} host_active={} host_reserved={}",
        info.name, device.active, device.reserved, host.active, host.reserved
    );
}
