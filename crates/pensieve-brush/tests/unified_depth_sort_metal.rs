//! Offscreen Metal. The oracle below uses only fixture constants, a pinhole
//! Jacobian and f64 covariance algebra, never a production projector or sorter.
#![cfg(target_os = "macos")]
use glam::{DMat3, DVec3, Quat};
use pensieve_application::viewer::Viewer;
use pensieve_brush::BrushViewer;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{
    AssetId, EditMasks, InstanceState, LocalTransform, Mask, SceneNodeId, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
    modifiers::*,
};
use pensieve_viewport::{
    DoubleBuffer, ModelRequest,
    picking::{PickQuery, PickingMode, select},
};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};

#[path = "../../pensieve-ui/tests/support/readback.rs"]
mod readback;

const SIZE: [u32; 2] = [320, 200];
const A: SceneNodeId = SceneNodeId(3);
const B: SceneNodeId = SceneNodeId(4);
const MODES: [PickingMode; 3] = [
    PickingMode::VisibleFrontmost,
    PickingMode::DepthFiltered,
    PickingMode::AllProjected,
];
// Screen offsets, two crossing depths, two raw opacities, screen radius.
const DATA: [[f64; 7]; 7] = [
    [-76., -24., 3., 5., 0.88, 0.77, 19.],
    [76., -24., 5., 3., 0.89, 0.81, 19.],
    [0., -24., 4., 4., 0.82, 0.79, 18.],
    [0., 45., 2., 3., 0.13, 0.79, 13.],
    [0., 45., 4., 5., 0.69, 0.71, 13.],
    [91., 45., 2., 3., 0.996, 0.998, 11.],
    [91., 45., 4., 5., 0.8, 0.7, 11.],
];

fn camera() -> Camera {
    Camera {
        pose: Pose::new(Default::default(), Default::default()).unwrap(),
        clip: ClipPlanes::new(0.5, 10.).unwrap(),
        intrinsics: Intrinsics::from_colmap(SIZE.into(), "PINHOLE", &[200., 200., 160.5, 100.5])
            .unwrap(),
    }
}

fn publish(v: &mut Viewer, b: &BrushViewer, which: usize) {
    let id = AssetId(10 + which as u64);
    let mut t = vec![];
    let mut sh = vec![];
    let mut o = vec![];
    let k = if which == 0 { 1 } else { 4 };
    for [dx, dy, za, zb, pa, pb, r] in DATA
        .into_iter()
        .chain((0..5).map(|i| [-110. + i as f64 * 17., 50., 1., 1., 0.99, 0.99, 9.]))
    {
        let z = [za, zb][which];
        let p = [pa, pb][which];
        let radius = (r * z / 200.).ln() as f32;
        t.extend([
            (dx * z / 200.) as f32,
            (dy * z / 200.) as f32,
            z as f32,
            1.,
            0.,
            0.,
            0.,
            radius,
            radius,
            radius,
        ]);
        o.push((p / (1. - p)).ln() as f32);
        sh.extend([[1.5, -1., -1.5], [-1.5, -1., 1.5]][which]);
        sh.resize(sh.len() + 3 * (k - 1), 0.);
    }
    let n = o.len();
    let source = PackedGaussians::from_parts(n, k, t, sh, o).unwrap();
    let mut masks = EditMasks::new(n).unwrap();
    masks.set(Mask::Visibility, 7, false).unwrap();
    let mut upload = b.assets(v.gpu()).begin(id, n, k, n).unwrap();
    upload.write(&source, || {}).unwrap();
    let version = upload.finish_with_masks(masks).unwrap().publish().unwrap();
    v.import(version, format!("model {which}")).unwrap();
    assert_eq!(v.selected(), Some([A, B][which]));
}

fn evaluated(v: &Viewer, node: SceneNodeId) -> Arc<pensieve_scene::EvaluatedScene> {
    let source = v.resolve(v.target(node).unwrap().expected).unwrap();
    let mut stack = ModifierEvaluator::new(source.points());
    if node != A && node != B {
        stack
            .add(ModifierNode::new(
                ModifierId(99),
                Modifier::translate([0.125, 0., 0.]).unwrap(),
            ))
            .unwrap();
    }
    let changes = [
        (
            Modifier::Crop(
                CropVolume::sphere(Transform::default(), 0.1, CropKeep::KeepInside).unwrap(),
            ),
            9,
        ),
        (Modifier::Hide, 10),
        (Modifier::LogicalDelete, 11),
        (Modifier::noise_removal(0.001, 1.).unwrap(), 12),
        (
            Modifier::ColorCorrection(ColorCorrection::new([1., 0.5, 1.], 0., 1., 1.).unwrap()),
            0,
        ),
        (
            Modifier::OpacityAdjustment(OpacityAdjustment::new(0.8, 0.).unwrap()),
            1,
        ),
    ];
    for (i, (change, id)) in changes.into_iter().enumerate() {
        let mut m = ModifierNode::new(ModifierId(i as u64 + 1), change);
        if id != 0 {
            m.scope = ModifierScope::ids([StablePointId(id)]);
        }
        stack.add(m).unwrap();
    }
    let scene = stack.evaluate(source.points()).unwrap();
    for i in 0..12 {
        assert_eq!(scene.is_visible(i), i < 7);
    }
    Arc::new(scene)
}

fn request(v: &Viewer) -> ModelRequest {
    let mut request = v
        .scene_request(SIZE)
        .unwrap_or_else(|| {
            ModelRequest::from_instances(v.project().unwrap(), v.preview(), [], SIZE).unwrap()
        })
        .with_camera(camera());
    for node in [A, B] {
        if request.instances().unwrap().iter().any(|i| i.node == node) {
            request = request
                .with_instance_evaluated(node, evaluated(v, node))
                .unwrap();
        }
    }
    request
}

fn render(v: &Viewer, b: &BrushViewer, r: &ModelRequest) -> (Vec<u8>, Vec<u8>) {
    let mut frames = DoubleBuffer::default();
    assert_eq!(
        b.render_selection(v.gpu(), &mut frames, 1, r.clone())
            .unwrap(),
        camera()
    );
    v.gpu().handles().wait(None).unwrap();
    let frame = frames.take(Some(1)).unwrap();
    assert_eq!(frame.id(), 1);
    let rgba = readback::rgba(v.gpu(), &frame);
    drop(frame);
    frames.close();
    let rgb = b.export_rgb(v.gpu(), r.clone()).unwrap();
    assert!(
        rgb.as_chunks::<3>()
            .0
            .iter()
            .eq(rgba.iter().map(|pixel| &pixel[..3]))
    );
    (rgb, rgba.iter().map(|pixel| pixel[3]).collect())
}

#[test]
fn unified_depth_sort_metal() {
    let adapter = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(pollster::block_on(adapter.open()).unwrap()).unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE {} {:?}", info.name, info.backend);
    let (b, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let mut v = Viewer::new(gpu);
    publish(&mut v, &b, 0);
    publish(&mut v, &b, 1);
    let sources = [A, B].map(|id| audit(&v, id));
    assert_eq!(sources[0].allocations, [2, 6]);
    let ab = request(&v);
    let (actual, alpha) = render(&v, &b, &ab);
    v.add_group().unwrap();
    let group = v.selected().unwrap();
    v.reparent(A, group).unwrap();
    v.select(B).unwrap();
    let ba = request(&v);
    let nodes = |r: &ModelRequest| {
        r.instances()
            .unwrap()
            .iter()
            .map(|i| i.node)
            .collect::<Vec<_>>()
    };
    assert_eq!(nodes(&ab), [A, B]);
    assert_eq!(nodes(&v.viewport_request(SIZE).unwrap()), [B, A]);
    assert_eq!(nodes(&ba), [B, A]);
    let (swapped, swapped_alpha) = render(&v, &b, &ba);
    let reference = Oracle::new(
        [A, B]
            .into_iter()
            .flat_map(|id| layers(id, InstanceState::default(), DVec3::ZERO))
            .collect(),
    );
    assert_eq!(alpha, swapped_alpha);
    compare(&reference, &actual, &swapped, &alpha);
    check_picks(&v, &b, &reference, &ab, &ba, &actual);
    drop((ab, ba));
    shared(&mut v, &b, group);
    assert_eq!(sources, [A, B].map(|id| audit(&v, id)));
    visibility(&mut v, &b, group);
    drop(b);
    v.gpu().handles().wait(None).unwrap();
    v.collect().unwrap();
    let cpu = v.gpu().asset_store().cpu_ledger().snapshot();
    let gpu = v.gpu().ledger().snapshot();
    println!("RELEASE Host={cpu:?} GPU={gpu:?}");
    assert_eq!([cpu.active, cpu.reserved, gpu.active, gpu.reserved], [0; 4]);
}
type Id = [u64; 2];

struct Layer {
    id: Id,
    z: f64,
    color: DVec3,
    opacity: f64,
    center: [f64; 2],
    conic: [f64; 3],
}

// Push a 3D covariance through the pinhole Jacobian directly. This avoids
// Brush's quaternion packing and the scene's SVD, including for mirrors.
fn layers(node: SceneNodeId, state: InstanceState, offset: DVec3) -> Vec<Layer> {
    let m = state.local.matrix().as_dmat4();
    let linear = DMat3::from_mat4(m);
    let second = node == B;
    let color = DVec3::splat(0.5)
        + DVec3::from_array(if second {
            [-1.5, -1., 1.5]
        } else {
            [1.5, -1., -1.5]
        }) / (4. * std::f64::consts::PI).sqrt();
    let color =
        color * DVec3::new(1., 0.5, 1.) * DVec3::from_array(state.tint.map(f64::from)) / 255.;
    DATA.into_iter()
        .enumerate()
        .map(|(i, [dx, dy, za, zb, pa, pb, r])| {
            let (depth, p) = if second { (zb, pb) } else { (za, pa) };
            let v = m.transform_point3(DVec3::new(dx / 200., dy / 200., 1.) * depth + offset);
            let z = v.z;
            let scale = r * depth / 200.;
            let jac = |axis: DVec3| {
                linear.transpose() * (axis - DVec3::Z * (axis.dot(v) / z)) * (scale * 200. / z)
            };
            let x = jac(DVec3::X);
            let y = jac(DVec3::Y);
            let (xx, xy, yy) = (x.dot(x) + 0.3, x.dot(y), y.dot(y) + 0.3);
            let det = xx * yy - xy * xy;
            Layer {
                id: [node.0, i as u64 + 1],
                z,
                color,
                opacity: p * if i == 0 { 0.8 } else { 1. } * f64::from(state.opacity) / 255.,
                center: [160.5 + 200. * v.x / z, 100.5 + 200. * v.y / z],
                conic: [yy / det, -xy / det, xx / det],
            }
        })
        .collect()
}

struct Oracle(Vec<Layer>);
type Sample<'a> = (&'a Layer, f64);

impl Oracle {
    fn new(mut rows: Vec<Layer>) -> Self {
        rows.sort_by(|a, b| (a.z as f32).total_cmp(&(b.z as f32)).then(a.id.cmp(&b.id)));
        Self(rows)
    }
    fn samples(&self, [x, y]: [u32; 2]) -> Vec<Sample<'_>> {
        self.0
            .iter()
            .filter_map(|l| {
                let dx = f64::from(x) + 0.5 - l.center[0];
                let dy = f64::from(y) + 0.5 - l.center[1];
                let [a, b, c] = l.conic;
                let alpha = (l.opacity
                    * (-0.5 * (a * dx * dx + 2. * b * dx * dy + c * dy * dy)).exp())
                .min(0.999);
                (alpha >= 1. / 255.).then_some((l, alpha))
            })
            .collect()
    }
}

#[derive(Default)]
struct Pixel {
    rgb: DVec3,
    t: f64,
    through: Vec<Id>,
    first: Vec<Id>,
    dominant: Vec<Id>,
}
fn composite<'a>(samples: impl Iterator<Item = Sample<'a>>) -> Pixel {
    let mut pixel = Pixel {
        t: 1.,
        ..Default::default()
    };
    let mut best = 0.;
    let mut stopped = false;
    for (l, a) in samples {
        pixel.through.push(l.id);
        let next = pixel.t * (1. - a);
        let weight = pixel.t * a;
        stopped |= next <= 1e-4;
        if stopped {
            continue;
        }
        pixel.t = next;
        pixel.rgb += l.color * weight;
        if weight >= 1. / 255. {
            if pixel.first.is_empty() {
                pixel.first.push(l.id);
            }
            if weight > best {
                best = weight;
                pixel.dominant = vec![l.id];
            }
        }
    }
    pixel
}

fn bytes(rgb: DVec3) -> [u8; 3] {
    rgb.to_array().map(|x| (x * 255.).round() as u8)
}

#[derive(Default, Clone, Copy)]
struct Errors {
    count: usize,
    different: usize,
    max: u8,
    sum: usize,
}
impl Errors {
    fn add(&mut self, expected: [u8; 3], actual: [u8; 3]) {
        self.count += 1;
        self.different += usize::from(expected != actual);
        for (a, b) in expected.into_iter().zip(actual) {
            self.max = self.max.max(a.abs_diff(b));
            self.sum += usize::from(a.abs_diff(b));
        }
    }
    fn report(self, region: &str, name: &str) {
        let mae = self.sum as f64 / (3 * self.count) as f64;
        println!(
            "PIXELS {region} {name} {} {} {} {mae:.9}",
            self.count, self.different, self.max
        );
        if name.starts_with("wrong") {
            assert!(self.different > 2500 && self.max >= 80 && mae > 1.);
        } else {
            assert!(self.max <= 1 && mae < 0.01);
        }
    }
}

fn compare(reference: &Oracle, actual: &[u8], swapped: &[u8], alpha: &[u8]) {
    let mut alpha_errors = Errors::default();
    assert_eq!(actual.len(), (SIZE[0] * SIZE[1] * 3) as usize);
    assert_eq!(actual, swapped);
    let mut table = [[Errors::default(); 5]; 2];
    let mut fronts = [0; 3];
    for (i, (a, b)) in actual
        .as_chunks::<3>()
        .0
        .iter()
        .zip(swapped.as_chunks::<3>().0.iter())
        .enumerate()
    {
        let p = [i as u32 % SIZE[0], i as u32 / SIZE[0]];
        let hits = reference.samples(p);
        let pixel = composite(hits.iter().copied());
        alpha_errors.add([((1. - pixel.t) * 255.).round() as u8; 3], [alpha[i]; 3]);
        let color = bytes(pixel.rgb);
        if color != *a && table[0][1].different < 3 {
            println!(
                "ROUND pixel={p:?} reference_255={:?} expected={color:?} actual={a:?}",
                pixel.rgb * 255.
            );
        }
        let [left, right] =
            [A, B].map(|node| composite(hits.iter().copied().filter(|(l, _)| l.id[0] == node.0)));
        let both = !left.through.is_empty() && !right.through.is_empty();
        if both {
            let [za, zb] =
                [A, B].map(|node| hits.iter().find(|(l, _)| l.id[0] == node.0).unwrap().0.z);
            fronts[if za < zb {
                0
            } else if zb < za {
                1
            } else {
                2
            }] += 1;
        }
        let values = [
            color,
            *a,
            *b,
            bytes(right.rgb + right.t * left.rgb),
            bytes(left.rgb + left.t * right.rgb),
        ];
        for stats in &mut table[..=usize::from(both)] {
            for (slot, value) in stats.iter_mut().zip(values) {
                slot.add(color, value);
            }
        }
    }
    println!(
        "FRONT A={} B={} tie={} swapped_rgb_different_bytes=0",
        fronts[0], fronts[1], fronts[2]
    );
    alpha_errors.report("alpha", "metal");
    println!(
        "SWAP rgba_bytes={} differing_bytes=0 export_display_rgb_mismatches=0",
        actual.len() + alpha.len()
    );
    assert!(fronts.into_iter().all(|n| n > 1000));
    for (region, row) in ["frame", "overlap"].into_iter().zip(table) {
        for (name, stats) in [
            "reference",
            "metal",
            "swapped",
            "wrong_A_then_B",
            "wrong_B_then_A",
        ]
        .into_iter()
        .zip(row)
        {
            stats.report(region, name);
        }
    }
}

fn check_picks(
    v: &Viewer,
    b: &BrushViewer,
    reference: &Oracle,
    ab: &ModelRequest,
    ba: &ModelRequest,
    frame: &[u8],
) {
    let mut checked = 0;
    let mut compared = 0;
    let encode = |selection: &pensieve_viewport::picking::PickSelection| {
        let mut bytes = Vec::new();
        for points in std::iter::once(&selection.points).chain(&selection.per_pixel) {
            bytes.extend((points.len() as u64).to_le_bytes());
            for p in points {
                for id in [p.asset.0, p.instance.0, p.stable_id.0] {
                    bytes.extend(id.to_le_bytes());
                }
            }
        }
        bytes
    };
    for (name, [x, y]) in [
        ("A", [84, 76]),
        ("B", [236, 76]),
        ("tie", [160, 76]),
        ("mixed", [160, 145]),
        ("cutoff", [251, 145]),
        ("wing", [99, 87]),
        ("background", [5, 5]),
    ] {
        let query = PickQuery::new(camera(), [x - 2, y - 2], [5, 5], 14).unwrap();
        let hits = b.pick_scene(v.gpu(), ab, query).unwrap();
        let swapped = b.pick_scene(v.gpu(), ba, query).unwrap();
        assert_eq!(hits, swapped);
        assert_eq!(hits.metrics.projected, 14);
        for (mode_index, mode) in MODES.into_iter().enumerate() {
            let selected = select(&hits, mode);
            let other = select(&swapped, mode);
            assert_eq!(selected, other);
            let bytes_ab = encode(&selected);
            assert_eq!(bytes_ab, encode(&other));
            compared += bytes_ab.len();
            for (i, points) in selected.per_pixel.iter().enumerate() {
                let p = [x - 2 + i as u32 % 5, y - 2 + i as u32 / 5];
                let samples = reference.samples(p);
                let pixel = composite(samples.iter().copied());
                let expected = [pixel.first, pixel.dominant, pixel.through];
                let actual = points
                    .iter()
                    .map(|pt| [pt.instance.0, pt.stable_id.0])
                    .collect::<Vec<_>>();
                assert_eq!(expected[mode_index], actual, "{p:?} {mode:?}");
                let j = 3 * (p[1] * SIZE[0] + p[0]) as usize;
                let rgb = &frame[j..j + 3];
                assert!(
                    bytes(pixel.rgb)
                        .into_iter()
                        .zip(rgb)
                        .all(|(a, &v)| a.abs_diff(v) <= 1)
                );
                if i == 12 {
                    println!(
                        "PICK {name} {mode:?} {p:?} rgb={rgb:?} expected={:?} actual={actual:?} samples=25 mismatches=0",
                        expected[mode_index]
                    );
                }
                if mode_index == 0 {
                    let mut t = 1.;
                    let raw = &hits.pixels[i];
                    assert_eq!(raw.len(), samples.len());
                    for (hit, (layer, alpha)) in raw.iter().zip(samples) {
                        assert_eq!(hit.id.depth.to_bits(), (layer.z as f32).to_bits());
                        assert_eq!(
                            hit.id.asset,
                            AssetId(if layer.id[0] == A.0 { 10 } else { 11 })
                        );
                        assert!((f64::from(hit.transmittance) - t).abs() < 1e-5);
                        assert!((f64::from(hit.contribution) - t * alpha).abs() < 1e-5);
                        t *= 1. - alpha;
                        assert_eq!(hit.occluded, t <= 1e-4);
                    }
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 525);
    println!(
        "PICKS checks={checked} mismatches=0 swapped_id_bytes={compared} swapped_id_bytes_different=0"
    );
}
#[derive(Debug, PartialEq, Eq)]
struct SourceAudit {
    host: usize,
    planes: [usize; 3],
    slices: Vec<(u64, u64, usize, u64)>,
    allocations: [u64; 2],
    active: [u64; 2],
}

fn audit(v: &Viewer, node: SceneNodeId) -> SourceAudit {
    let gpu = v.gpu();
    let id = v.target(node).unwrap().expected;
    let host = v.resolve(id).unwrap();
    let params = host.points().parameters();
    let fields = [params.transforms(), params.sh(), params.opacity_logits()];
    let mut slices = vec![];
    BrushViewer::inspect_parameters(gpu, id.asset, |handle, offset, data| {
        let field = fields[slices.len()];
        assert_eq!(data, brush_cube::bytemuck::cast_slice::<f32, u8>(field));
        let mut hash = DefaultHasher::new();
        data.hash(&mut hash);
        slices.push((handle, offset, data.len(), hash.finish()));
    })
    .unwrap();
    assert_eq!(slices.len(), 3);
    let bytes = slices.iter().map(|s| s.2 as u64).sum::<u64>();
    assert_eq!(gpu.asset_status(id.asset).unwrap().bytes, bytes);
    gpu.handles().wait(None).unwrap();
    let store = gpu.asset_store();
    let [cpu, device] = [store.cpu_ledger().snapshot(), gpu.ledger().snapshot()];
    assert_eq!([cpu.reserved, device.reserved], [0, 0]);
    let audit = SourceAudit {
        host: Arc::as_ptr(&host) as usize,
        planes: fields.map(|f| f.as_ptr() as usize),
        slices,
        allocations: [
            store.source_allocations(),
            BrushViewer::source_allocations(),
        ],
        active: [cpu.active, device.active],
    };
    println!("SOURCE node={} bytes={bytes} {audit:?}", node.0);
    audit
}

fn shared(v: &mut Viewer, b: &BrushViewer, group: SceneNodeId) {
    audit(v, A);
    let peer = v.instantiate(v.target(A).unwrap().expected, group).unwrap();
    assert_eq!(v.gpu().asset_status(AssetId(10)).unwrap().references, 2);
    v.set_node_visible(B, false).unwrap();
    let query = PickQuery::new(camera(), [160, 76], [1, 1], 14).unwrap();
    for (dz, first) in [(-0.25, peer), (0.25, A)] {
        v.set_position(v.target(peer).unwrap(), [0., 0., dz])
            .unwrap();
        let req = request(v)
            .with_instance_evaluated(peer, evaluated(v, peer))
            .unwrap();
        let hits = b.pick_scene(v.gpu(), &req, query).unwrap();
        let ids = select(&hits, PickingMode::AllProjected).points;
        assert_eq!(ids.len(), 2);
        assert!(
            ids.iter()
                .all(|p| p.asset == AssetId(10) && p.stable_id == StablePointId(3))
        );
        assert_eq!(ids[0].instance, first);
        assert_ne!(ids[0].instance, ids[1].instance);
        for mode in [PickingMode::VisibleFrontmost, PickingMode::DepthFiltered] {
            assert_eq!(select(&hits, mode).points, [ids[0]]);
        }
        println!("SHARED z_offset={dz} front={} hits={ids:?}", first.0);
    }
    let mut project = v.project().unwrap().clone();
    let state = InstanceState {
        local: LocalTransform::from_trs(
            [0.3, -0.1, 0.2],
            Quat::from_xyzw(0.03, -0.04, 0.15, 0.98)
                .normalize()
                .to_array(),
            [-1.15, 0.65, 1.1],
        )
        .unwrap(),
        tint: [95, 200, 255],
        opacity: 190,
        visible: true,
    };
    project.set_instance(peer, state).unwrap();
    let req = ModelRequest::from_instances(&project, Some(peer), [peer, A, B], SIZE)
        .unwrap()
        .with_camera(camera())
        .with_instance_evaluated(A, evaluated(v, A))
        .unwrap()
        .with_instance_evaluated(peer, evaluated(v, peer))
        .unwrap();
    let (frame, _) = render(v, b, &req);
    let rows = layers(A, InstanceState::default(), DVec3::ZERO)
        .into_iter()
        .chain(layers(peer, state, DVec3::new(0.125, 0., 0.)))
        .collect();
    let oracle = Oracle::new(rows);
    let mut stats = Errors::default();
    for (i, rgb) in frame.as_chunks::<3>().0.iter().enumerate() {
        let samples = oracle.samples([i as u32 % SIZE[0], i as u32 / SIZE[0]]);
        stats.add(bytes(composite(samples.into_iter()).rgb), *rgb);
    }
    stats.report("frame", "shared_mirror");
    let mut matched = 0;
    for layer in oracle.0.iter().filter(|l| l.id[0] == peer.0) {
        let p = layer.center.map(|v| v.floor() as u32);
        let Some(query) = PickQuery::new(camera(), p, [1, 1], 14) else {
            continue;
        };
        let pixel = composite(oracle.samples(p).into_iter());
        let hits = b.pick_scene(v.gpu(), &req, query).unwrap();
        for (mode, expected) in MODES
            .into_iter()
            .zip([pixel.first, pixel.dominant, pixel.through])
        {
            let actual = select(&hits, mode)
                .points
                .iter()
                .map(|p| [p.instance.0, p.stable_id.0])
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            matched += 1;
        }
    }
    assert!(matched >= 15);
    println!("MIRROR checks={matched} mismatches=0");
    b.clear_preview_cache();
    let released = audit(v, peer);
    assert_eq!(released.active, [3328, 2744]);
    // Exercise mask words beyond the first 32 ranks with resident sources
    // and no parameter overrides. Include all peers in Through even at cutoff.
    v.set_position(v.target(peer).unwrap(), [0.; 3]).unwrap();
    let mut peers = vec![peer];
    for _ in 0..5 {
        peers.push(v.instantiate(v.target(A).unwrap().expected, group).unwrap());
    }
    let many = v.viewport_request(SIZE).unwrap().with_camera(camera());
    let hits = b.pick_scene(v.gpu(), &many, query).unwrap();
    assert_eq!(hits.metrics.projected, 77);
    assert_eq!(hits.pixels[0].len(), 7);
    assert!(hits.pixels[0].last().unwrap().occluded);
    assert_eq!(select(&hits, PickingMode::AllProjected).points.len(), 7);
    let (rgb, _) = render(v, b, &many);
    let i = 3 * (76 * 320 + 160);
    assert!(rgb[i] > 230);
    println!("WORDS projected=77 covered=7 cutoff=true");
    let live = audit(v, peer);
    assert_eq!(live.active, [3328, 2744]);
    for id in peers {
        v.remove(id).unwrap();
    }
    v.set_node_visible(B, true).unwrap();
}

fn visibility(v: &mut Viewer, b: &BrushViewer, group: SceneNodeId) {
    v.set_node_visible(group, false).unwrap();
    let only_b = request(v);
    assert_eq!(only_b.instances().unwrap().len(), 1);
    let query = PickQuery::new(camera(), [84, 76], [1, 1], 14).unwrap();
    let hits = b.pick_scene(v.gpu(), &only_b, query).unwrap();
    assert_eq!(hits.pixels[0].len(), 1);
    assert_eq!(hits.pixels[0][0].id.instance, B);
    let (frame, _) = render(v, b, &only_b);
    let oracle = Oracle::new(layers(B, InstanceState::default(), DVec3::ZERO));
    let mut stats = Errors::default();
    for (i, rgb) in frame.as_chunks::<3>().0.iter().enumerate() {
        stats.add(
            bytes(
                composite(
                    oracle
                        .samples([i as u32 % SIZE[0], i as u32 / SIZE[0]])
                        .into_iter(),
                )
                .rgb,
            ),
            *rgb,
        );
    }
    stats.report("frame", "hidden_group");
    v.set_node_visible(B, false).unwrap();
    for phase in ["all_hidden", "empty"] {
        if phase == "empty" {
            v.remove(A).unwrap();
            v.remove(B).unwrap();
        }
        let empty = request(v);
        assert!(empty.instances().unwrap().is_empty());
        let (rgb, alpha) = render(v, b, &empty);
        assert!(rgb.iter().chain(&alpha).all(|&c| c == 0));
        let hits = b.pick_scene(v.gpu(), &empty, query).unwrap();
        assert!(hits.pixels[0].is_empty());
        println!("EMPTY {phase} rgb=0 hits=0");
    }
}
