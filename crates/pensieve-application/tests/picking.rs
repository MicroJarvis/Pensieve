#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    editing::{EditError, EditFrame, EditKind, EditLease, EditScheduler},
    picking::{LockedInstance, pick},
};
use pensieve_brush::BrushViewer;
use pensieve_engine::{
    PackedGaussians,
    editing::{TrainingRow, TrainingRows},
};
use pensieve_gpu::{
    Gpu, Source,
    picking::{Hit, Identity, Picks},
};
use pensieve_scene::{
    AssetId, AssetPoints, EditMasks, Mask, SceneNodeId, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_viewport::{
    ModelRequest,
    picking::{
        PickInstance, PickPoint, PickQuery, PickingMode, VISIBLE_CONTRIBUTION_THRESHOLD, select,
    },
};

#[path = "picking/modes.rs"]
mod modes;

const A: AssetId = AssetId(0x1_0000_0001);
const B: AssetId = AssetId(0x2_0000_0001);
const LEFT: SceneNodeId = SceneNodeId(0x3_0000_0002);
const RIGHT: SceneNodeId = SceneNodeId(0x4_0000_0002);
const RETIRED: u64 = 0x5_0000_0000;
const CENTER: [u32; 2] = [317, 234];

fn query(origin: [u32; 2], extent: [u32; 2], slots: u32) -> PickQuery {
    // World (x,y,z) -> camera (z+1/8, x-1/4, y+1/2).
    let camera = Camera {
        pose: Pose::from_colmap([0.5; 4], [0.125, -0.25, 0.5].into()).unwrap(),
        clip: ClipPlanes::new(1., 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(
            [640, 480].into(),
            "PINHOLE",
            &[256., 240., 317.5, 234.5],
        )
        .unwrap(),
    };
    let request = ModelRequest::from_camera(A, camera);
    assert_eq!(request.size(), [640, 480]);
    PickQuery::new(
        request
            .camera(Default::default(), Default::default())
            .unwrap(),
        origin,
        extent,
        slots,
    )
    .unwrap()
}

type Run = EditScheduler<(), (), ()>;

struct Fixture {
    run: Run,
    lease: EditLease,
    frame: EditFrame,
    node: SceneNodeId,
}

impl Fixture {
    fn new(
        asset: AssetId,
        node: SceneNodeId,
        layers: &[(f32, f32, f32)],
        hidden: &[usize],
    ) -> Self {
        // Each layer gives camera Z, projected horizontal offset and alpha.
        Self::from_world_y(
            asset,
            node,
            layers.iter().map(|&(z, dx, alpha)| (z - 0.5, dx, alpha)),
            hidden,
        )
    }

    // Allow adjacent world Y values whose camera Z would round to the same f32.
    fn from_world_y(
        asset: AssetId,
        node: SceneNodeId,
        layers: impl IntoIterator<Item = (f32, f32, f32)>,
        hidden: &[usize],
    ) -> Self {
        // Insert then retire row 1, reversing the other rows so stable IDs
        // cannot accidentally be reconstructed from depth or buffer offsets.
        let mut transforms = Vec::new();
        let mut logits = Vec::new();
        for (wy, dx, alpha) in layers {
            let z = wy + 0.5;
            transforms.extend([
                0.25,
                wy,
                z * dx / 256. - 0.125,
                0.9238795,
                0.,
                0.38268343,
                0.,
                (z * 0.007).ln(),
                (z * 0.01).ln(),
                (z * 0.018).ln(),
            ]);
            logits.push((alpha / (1. - alpha)).ln());
        }
        let n = logits.len();
        let model = PackedGaussians::from_parts(n, 1, transforms, vec![0.; 3 * n], logits).unwrap();
        let mut masks = EditMasks::new(n).unwrap();
        masks.set_many(Mask::Visibility, hidden, false).unwrap();
        let mut points = AssetPoints::new(asset, model, masks, RETIRED).unwrap();
        let keep: Vec<_> = (0..n).rev().filter(|&i| i != 1).collect();
        points.compact(points.version(), &keep).unwrap();
        let mut run = Run::start(
            TrainingConfig::default(),
            points,
            TrainingRows {
                rows: vec![TrainingRow::default(); n - 1],
                optimizer_generation: 4,
                statistics_generation: 6,
            },
        )
        .unwrap();
        let pause = run.request_edit(EditKind::Delete).unwrap();
        run.confirm_pause(pause).unwrap();
        let lease = run.acquire(pause).unwrap();
        let frame = run.preview().unwrap();
        Self {
            run,
            lease,
            frame,
            node,
        }
    }

    fn source(&self) -> LockedInstance<'_> {
        self.run
            .pick_instance(self.lease, &self.frame, self.node)
            .unwrap()
    }
}

// Independent f64 pinhole and covariance calculation specialized to the
// fixture. No Brush helpers, projected rows, shader bounds or GPU ordering.
fn reference(fixtures: &[&Fixture], [x, y]: [u32; 2], k: usize) -> Vec<Hit> {
    let mut samples = Vec::new();
    for fixture in fixtures {
        let points = fixture.run.points().unwrap();
        let p = points.parameters();
        for i in 0..p.len() {
            if !points.masks().get(Mask::Visibility, i).unwrap() {
                continue;
            }
            let g = p.point(i).unwrap();
            let [wx, wy, wz] = g.position.map(f64::from);
            let z = wy + 0.5;
            if !(1.0..=10.0).contains(&z) {
                continue;
            }
            let u = (wz + 0.125) / z;
            let v = (wx - 0.25) / z;
            let dx = f64::from(x) - 317. - 256. * u;
            let dy = f64::from(y) - 234. - 240. * v;
            // R_y(45°) followed by the cyclic camera rotation maps local
            // axes to (-s,c,0), (0,0,1), (c,s,0) where s=c=sqrt(1/2).
            let [sx, sy, sz] = g.log_scale.map(|s| (2. * f64::from(s)).exp());
            let f = 256. / z;
            let h = 240. / z;
            let xx = f * f * (0.5 * (sx + sz) + u * u * sy) + 0.3;
            let yy = h * h * (0.5 * (sx + sz) + v * v * sy) + 0.3;
            let xy = f * h * (0.5 * (sz - sx) + u * v * sy);
            let d2 = (yy * dx * dx + xx * dy * dy - 2. * xy * dx * dy) / (xx * yy - xy * xy);
            let opacity = 1. / (1. + (-f64::from(g.opacity_logit)).exp());
            let alpha = (opacity * (-0.5 * d2).exp()).min(0.999);
            if alpha < 1. / 255. {
                continue;
            }
            let id = Identity {
                asset: points.version().asset,
                instance: fixture.node,
                stable_id: points.point_at(points.version(), i).unwrap().id,
                depth: z as f32,
            };
            samples.push((id, i, alpha));
        }
    }
    samples.sort_by(|(a, i, _), (b, j, _)| {
        a.depth
            .total_cmp(&b.depth)
            .then(a.instance.cmp(&b.instance))
            .then(a.stable_id.cmp(&b.stable_id))
            .then(i.cmp(j))
    });
    let mut hits = vec![];
    let mut t = 1.;
    for (id, _, alpha) in samples.into_iter().take(k) {
        let remaining = t * (1. - alpha);
        hits.push(Hit {
            id,
            transmittance: t as f32,
            contribution: (t * alpha) as f32,
            occluded: remaining <= 1e-4,
        });
        t = remaining;
    }
    hits
}

fn compare(
    viewer: &BrushViewer,
    gpu: &Gpu,
    fixtures: &[&Fixture],
    origin: [u32; 2],
    extent: [u32; 2],
    k: u32,
) -> Picks {
    let q = query(origin, extent, k);
    let sources: Vec<_> = fixtures.iter().map(|f| f.source()).collect();
    let result = pick(viewer, gpu, q, &sources)
        .unwrap()
        .accept(q, &sources)
        .unwrap();
    let metrics = &result.metrics;
    let area = extent[0] * extent[1];
    assert_eq!(result.pixels.len(), area as usize);
    assert_eq!(metrics.frame_bytes, 640 * 480 * 4);
    let bytes = if metrics.projected == 0 {
        0
    } else {
        u64::from(area * k) * 36
    };
    assert_eq!(metrics.readback_bytes, bytes);
    assert!(metrics.readback_bytes * 16 <= metrics.frame_bytes);
    let mut worst = 0.0f32;
    let mut hits = 0;
    for i in 0..area {
        let pixel = [origin[0] + i % extent[0], origin[1] + i / extent[0]];
        let expected = reference(fixtures, pixel, k as usize);
        let actual = &result.pixels[i as usize];
        assert_eq!(
            actual.len(),
            expected.len(),
            "{pixel:?} {actual:?} vs {expected:?}"
        );
        hits += actual.len();
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.id, e.id, "pixel {pixel:?}");
            assert_eq!(a.occluded, e.occluded, "pixel {pixel:?}");
            for error in [
                (a.transmittance - e.transmittance).abs(),
                (a.contribution - e.contribution).abs(),
            ] {
                assert!(
                    error <= 3e-6,
                    "pixel {pixel:?} {a:?} vs {e:?} error={error}"
                );
                worst = worst.max(error);
            }
        }
    }
    println!(
        "origin={origin:?} extent={extent:?} slots={k} pixels={area} hits={hits} max_abs_error={worst:e} {metrics:?}"
    );
    result
}

#[test]
fn headless_metal_matches_cpu_per_pixel() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
    assert_eq!(
        gpu.handles().adapter().get_info().backend,
        wgpu::Backend::Metal
    );
    let (viewer, _preview) = BrushViewer::attach(&gpu).unwrap();
    modes::check(&viewer, &gpu);
    let mut layers = vec![
        (4., 0., 0.35),
        (2., 0., 0.99),
        (1., 0., 0.25),
        (1.5, 0., 0.9999),
        (8., 0., 0.8),
        (0.99, 0., 0.99),
        (11., 0., 0.99),
        (1., -319., 0.7),
    ];
    // Off-screen rows span a whole candidate word before the middle layer.
    layers.extend([(1.75, 800., 0.9); 35]);
    let a = Fixture::new(A, LEFT, &layers, &[3]);
    let mut b = Fixture::new(
        B,
        RIGHT,
        &[
            (2., 0., 0.55),
            (1., 0., 0.9),
            (6., 0., 0.9999),
            (10., 0., 0.75),
            (3., 0., 0.9999),
        ],
        &[4],
    );
    let both = [&a, &b];
    let rect = compare(&viewer, &gpu, &both, [311, 229], [13, 11], 10);
    assert_eq!(rect.metrics.projected, 39 + 3);
    let center = compare(&viewer, &gpu, &[&b, &a], CENTER, [1, 1], 10);
    assert_eq!(
        rect.metrics.readback_bytes,
        143 * center.metrics.readback_bytes
    );
    assert_eq!(center.pixels[0], rect.pixels[71]);
    let front = &center.pixels[0];
    // Through keeps candidates behind the local transmittance cutoff. Mode
    // selection later excludes them when their contribution is below the
    // public threshold.
    assert_eq!(
        front.iter().map(|h| h.id.depth).collect::<Vec<_>>(),
        [1., 2., 4., 6., 8., 10.]
    );
    assert_eq!(front[0].id.stable_id, StablePointId(RETIRED + 3));
    assert_eq!(front[2].id.stable_id, StablePointId(RETIRED + 1));
    assert!((front[3].transmittance - 0.219375).abs() < 1e-6);
    assert!(front[4].contribution < VISIBLE_CONTRIBUTION_THRESHOLD);
    assert!(front[5].contribution < VISIBLE_CONTRIBUTION_THRESHOLD);
    let all = [
        modes::id(A, LEFT, 3),
        modes::id(B, RIGHT, 1),
        modes::id(A, LEFT, 1),
        modes::id(B, RIGHT, 3),
        modes::id(A, LEFT, 5),
        modes::id(B, RIGHT, 4),
    ];
    modes::expect("overlap", &center, [&all[..1], &all, &all[1..2]]);
    let short = compare(&viewer, &gpu, &both, CENTER, [1, 1], 2);
    assert_eq!(short.pixels[0], front[..2]);
    let empty = compare(&viewer, &gpu, &both, [639, 479], [1, 1], 4);
    assert!(empty.pixels[0].is_empty());
    let edge = compare(&viewer, &gpu, &both, [0, 234], [2, 1], 4);
    assert_eq!(edge.pixels[0].len(), 1);
    let hidden = Fixture::new(A, LEFT, &layers, &(0..layers.len()).collect::<Vec<_>>());
    let none = compare(&viewer, &gpu, &[&hidden], CENTER, [1, 1], 4);
    assert_eq!(none.metrics.projected, 0);
    assert!(none.pixels[0].is_empty());

    // More than two candidate words. Equal depth uses instance ID and then
    // stable point ID in ascending order.
    let tied = Fixture::new(A, LEFT, &[(2., 0., 0.01); 70], &[]);
    let full = compare(&viewer, &gpu, &[&tied], CENTER, [1, 1], 64);
    assert_eq!(full.metrics.projected, 69);
    assert_eq!(full.pixels[0].len(), 64);
    assert_eq!(full.pixels[0][63].id.stable_id, StablePointId(RETIRED + 65));

    let q = query(CENTER, [1, 1], 3);
    {
        use pensieve_scene::modifiers::{
            CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode,
            ModifierScope, Transform,
        };
        let points = a.run.points().unwrap();
        let mut stack = ModifierEvaluator::new(points);
        let volume = CropVolume::sphere(Transform::default(), 0.01, CropKeep::KeepInside).unwrap();
        stack
            .add(ModifierNode::new(ModifierId(153), Modifier::Crop(volume)))
            .unwrap();
        let scene = std::sync::Arc::new(stack.evaluate(points).unwrap());
        let bound = || a.source().with_evaluated(scene.clone()).unwrap();
        let submit = || pick(&viewer, &gpu, q, &[bound()]).unwrap();
        assert!(submit().accept(q, &[bound()]).unwrap().pixels[0].is_empty());
        assert!(matches!(
            submit().accept(q, &[a.source()]),
            Err(EditError::StaleFrame)
        ));
        let other = a
            .source()
            .with_evaluated(stack.evaluate(points).unwrap().into())
            .unwrap();
        assert!(matches!(
            submit().accept(q, &[other]),
            Err(EditError::StaleFrame)
        ));
        assert!(matches!(
            b.source().with_evaluated(scene),
            Err(EditError::StaleFrame)
        ));

        let points = a.run.points().unwrap();
        let hidden_id = reference(&[&a], CENTER, 1)[0].id.stable_id;
        let mut hide_stack = ModifierEvaluator::new(points);
        hide_stack
            .add(ModifierNode::new(ModifierId(154), Modifier::Hide))
            .unwrap();
        hide_stack
            .set_scope(ModifierId(154), ModifierScope::ids([hidden_id]))
            .unwrap();
        let hidden_scene = std::sync::Arc::new(hide_stack.evaluate(points).unwrap());
        let hidden_source = a.source().with_evaluated(hidden_scene.clone()).unwrap();
        let hidden_picks = pick(&viewer, &gpu, q, &[hidden_source]).unwrap();
        let hidden_accept_source = a.source().with_evaluated(hidden_scene).unwrap();
        let accepted = hidden_picks.accept(q, &[hidden_accept_source]).unwrap();
        for mode in [
            PickingMode::Through,
            PickingMode::VisibleOnly,
            PickingMode::Dominant,
        ] {
            let selection = select(&accepted, mode);
            assert!(
                selection
                    .points
                    .iter()
                    .all(|point| point.stable_id != hidden_id)
            );
        }
        hide_stack.set_enabled(ModifierId(154), false).unwrap();
        let restored_scene = std::sync::Arc::new(hide_stack.evaluate(points).unwrap());
        let restored_source = a.source().with_evaluated(restored_scene.clone()).unwrap();
        let restored_picks = pick(&viewer, &gpu, q, &[restored_source]).unwrap();
        let restored_accept_source = a.source().with_evaluated(restored_scene).unwrap();
        let restored = restored_picks.accept(q, &[restored_accept_source]).unwrap();
        assert!(
            restored
                .pixels
                .iter()
                .flatten()
                .any(|hit| hit.id.stable_id == hidden_id)
        );
    }
    let shared = [
        a.source(),
        a.run.pick_instance(a.lease, &a.frame, RIGHT).unwrap(),
    ];
    let repeated = pick(&viewer, &gpu, q, &shared)
        .unwrap()
        .accept(q, &shared)
        .unwrap();
    let first = &repeated.pixels[0][..2];
    assert_eq!([first[0].id.instance, first[1].id.instance], [LEFT, RIGHT]);
    assert_eq!(first[0].id.stable_id, first[1].id.stable_id);
    assert!((first[1].transmittance - 0.75).abs() < 1e-6);
    let different = tied
        .run
        .pick_instance(tied.lease, &tied.frame, RIGHT)
        .unwrap();
    assert!(pick(&viewer, &gpu, q, &[a.source(), different]).is_err());
    let wrong_query = query([318, 234], [1, 1], 3);
    assert_eq!(
        pick(&viewer, &gpu, q, &shared)
            .unwrap()
            .accept(wrong_query, &shared),
        Err(EditError::StaleFrame)
    );
    let points = a.run.points().unwrap();
    let mut version = points.version();
    version.data += 1;
    assert!(
        viewer
            .pick(
                &gpu,
                q,
                &[PickInstance {
                    node: LEFT,
                    version,
                    points
                }]
            )
            .is_err()
    );
    let mut stale = a.frame.clone();
    stale.snapshot.statistics_generation += 1;
    assert!(matches!(
        a.run.pick_instance(a.lease, &stale, LEFT),
        Err(EditError::SnapshotChanged)
    ));
    let pending = pick(&viewer, &gpu, q, &[a.source(), b.source()]).unwrap();
    b.frame = b.run.preview().unwrap();
    assert_eq!(
        pending.accept(q, &[a.source(), b.source()]),
        Err(EditError::StaleFrame)
    );
}
