use pensieve_editor::{
    ColorCorrection, CropKeep, CropVolume, Modifier, ModifierEvaluator, ModifierId, ModifierNode,
    ModifierScope, OpacityAdjustment, Transform,
    delivery::{Format, Provenance},
};
use pensieve_engine::PackedGaussians;
use pensieve_scene::{AssetId, AssetPoints, EvaluatedScene, StablePointId};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

pub const SOURCE: AssetId = AssetId(158);
pub const OUTPUTS: [(Format, AssetId); 4] = [
    (
        Format::Bake {
            asset: 901,
            mode: pensieve_editor::delivery::BakeMode::CompactLogicalDeleted,
        },
        AssetId(901),
    ),
    (Format::Ply, AssetId(902)),
    (Format::SogV2, AssetId(903)),
    (Format::SogV3, AssetId(904)),
];
// Independent of the visibility mask. Rows 1,3,5,7 fall to crop, hide,
// logical delete and isolation respectively. Remaining centers are not sorted.
const KEEP: [usize; 4] = [0, 2, 4, 6];
pub struct Scratch(pub PathBuf);
impl Scratch {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bake-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

pub fn model() -> PackedGaussians {
    let mut t = Vec::new();
    let mut sh = Vec::new();
    let mut o = Vec::new();
    for (i, x) in [0.25, -1.4, -0.36, -0.64, 0.04, 0.80, -0.14, 1.35]
        .into_iter()
        .enumerate()
    {
        let f = i as f32;
        let angle = 0.16 + 0.037 * f;
        t.extend([
            x,
            0.01 * f,
            2.0 + 0.015 * f,
            angle.cos(),
            angle.sin(),
            0.,
            0.,
            -3.1 + f * 0.03,
            -3.6,
            -3.35,
        ]);
        sh.extend([0.73 - 0.1 * f, -0.85 + 0.15 * f, 0.25 + 0.08 * f]);
        sh.extend((0..24).map(|j| (j as f32 - 11.5) * 0.004 + f * 0.003));
        o.push(0.21 * f);
    }
    PackedGaussians::from_parts(8, 9, t, sh, o).unwrap()
}

pub fn evaluate(points: &AssetPoints) -> (ModifierEvaluator, EvaluatedScene) {
    let mut stack = ModifierEvaluator::from_snapshot(points.snapshot_at(points.version()).unwrap());
    let transform = Transform {
        translation: [0.02, -0.05, 0.1],
        rotation_xyzw: [0., 0., 0.1, 0.99f32.sqrt()],
        scale: [1.15, 0.91, 1.07],
    };
    let crop = CropVolume::sphere(
        Transform {
            translation: [0., 0., 2.3],
            ..Default::default()
        },
        1.58,
        CropKeep::KeepInside,
    )
    .unwrap();
    for (i, op) in [
        Modifier::Transform(transform),
        Modifier::Crop(crop),
        Modifier::Hide,
        Modifier::LogicalDelete,
        Modifier::noise_removal(0.35, 1.).unwrap(),
        Modifier::ColorCorrection(ColorCorrection::new([0.91, 0.82, 0.76], 0., 1., 1.).unwrap()),
        Modifier::OpacityAdjustment(OpacityAdjustment::new(0.73, 0.08).unwrap()),
    ]
    .into_iter()
    .enumerate()
    {
        let mut node = ModifierNode::new(ModifierId(i as u64 + 1), op);
        if i == 2 || i == 3 {
            node.scope =
                ModifierScope::ids([points.point_at(points.version(), 2 * i - 1).unwrap().id]);
        }
        stack.add(node).unwrap();
        let step = stack.evaluate(points).unwrap();
        assert_eq!(step.ids().len(), 8);
        for row in 0..8 {
            assert_eq!(
                step.is_visible(row),
                row % 2 == 0 || row > 2 * i,
                "node={i} row={row}"
            );
        }
    }
    stack.sort_default().unwrap();
    let result = stack.evaluate(points).unwrap();
    let original = points.parameters();
    assert_ne!(result.parameters().transforms(), original.transforms());
    assert_ne!(&result.parameters().sh()[..3], &original.sh()[..3]);
    assert_ne!(&result.parameters().sh()[3..27], &original.sh()[3..27]);
    assert_ne!(
        result.parameters().opacity_logits(),
        original.opacity_logits()
    );
    (stack, result)
}

fn quat(q: &[f32; 4]) -> [f64; 4] {
    let q = q.map(f64::from);
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| x / norm)
}
fn covariance(q: [f64; 4], scale: &[f32; 3]) -> [f64; 9] {
    let [w, x, y, z] = q;
    let r = [
        [
            1. - 2. * (y * y + z * z),
            2. * (x * y - z * w),
            2. * (x * z + y * w),
        ],
        [
            2. * (x * y + z * w),
            1. - 2. * (x * x + z * z),
            2. * (y * z - x * w),
        ],
        [
            2. * (x * z - y * w),
            2. * (y * z + x * w),
            1. - 2. * (x * x + y * y),
        ],
    ];
    std::array::from_fn(|i| {
        (0..3)
            .map(|k| r[i / 3][k] * r[i % 3][k] * (2. * f64::from(scale[k])).exp())
            .sum()
    })
}
fn linear(dc: f64) -> f64 {
    let s = 0.5 + dc / (4. * std::f64::consts::PI).sqrt();
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

pub fn verify(
    scene: &EvaluatedScene,
    stack: &ModifierEvaluator,
    format: Format,
    expected: [u64; 4],
    points: &AssetPoints,
    meta: &Provenance,
) {
    assert_eq!(meta.source, scene.source_version());
    assert_eq!(meta.format, format);
    assert_eq!(meta.stack_version, stack.stack_version());
    assert_eq!(meta.stack_enabled, stack.stack_enabled());
    assert_eq!(meta.nodes, stack.nodes());
    assert_eq!(meta.stack_sha256.len(), 64);
    assert_eq!(meta.source_stable_ids, expected.map(StablePointId));
    let model = points.parameters();
    assert_eq!((model.len(), model.sh_count()), (4, 9));
    let fresh = ModifierEvaluator::new(points).evaluate(points).unwrap();
    assert!(fresh.is_bypassed() && fresh.all_visible());
    let online = scene.parameters();
    let sog = matches!(format, Format::SogV2 | Format::SogV3);
    let limit: [f64; 3] = std::array::from_fn(|axis| {
        if !sog {
            return 0.;
        }
        let logs = KEEP.map(|row| {
            let v = f64::from(online.point(row).unwrap().position[axis]);
            v.signum() * v.abs().ln_1p()
        });
        let lo = logs.into_iter().fold(f64::INFINITY, f64::min);
        let hi = logs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        lo.abs().max(hi.abs()).exp() * ((hi - lo) / 65535.).exp_m1() + 1e-5
    });
    let mut pos = [0f64; 3];
    let [
        mut dc,
        mut ac,
        mut alpha,
        mut proxy,
        mut angle,
        mut scale,
        mut cov,
        mut qdiff,
    ] = [0f64; 8];
    for (dst, src) in KEEP.into_iter().enumerate() {
        assert_eq!(meta.source_stable_ids[dst], scene.ids()[src]);
        let a = online.point(src).unwrap();
        let b = model.point(dst).unwrap();
        for j in 0..3 {
            pos[j] = pos[j].max((f64::from(a.position[j]) - f64::from(b.position[j])).abs());
            assert!(pos[j] <= limit[j]);
            scale = scale.max(f64::from((a.log_scale[j] - b.log_scale[j]).abs()));
            let x = f64::from(a.sh[0][j]);
            let y = f64::from(b.sh[0][j]);
            dc = dc.max((x - y).abs());
            proxy = proxy.max((linear(x) - linear(y)).abs());
            for k in 1..9 {
                ac = ac.max(f64::from((a.sh[k][j] - b.sh[k][j]).abs()));
            }
        }
        let sigmoid = |v: f32| 1. / (1. + (-f64::from(v)).exp());
        alpha = alpha.max((sigmoid(a.opacity_logit) - sigmoid(b.opacity_logit)).abs());
        let (qa, qb) = (quat(a.rotation_wxyz), quat(b.rotation_wxyz));
        let dot = qa.iter().zip(qb).map(|(a, b)| a * b).sum::<f64>();
        angle = angle.max(2. * dot.abs().min(1.).acos().to_degrees());
        for (&x, &y) in a.rotation_wxyz.iter().zip(b.rotation_wxyz) {
            qdiff = qdiff.max(f64::from((x - y).abs()));
        }
        for (x, y) in covariance(qa, a.log_scale)
            .into_iter()
            .zip(covariance(qb, b.log_scale))
        {
            cov = cov.max((x - y).abs());
        }
        if !sog {
            assert_eq!(a.opacity_logit.to_bits(), b.opacity_logit.to_bits());
            assert!(
                a.sh.iter()
                    .flatten()
                    .zip(b.sh.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
            assert!(qdiff <= 2e-7 && cov <= 1e-8 && scale == 0.);
            if matches!(format, Format::Bake { .. }) {
                assert_eq!(
                    a.rotation_wxyz.map(f32::to_bits),
                    b.rotation_wxyz.map(f32::to_bits)
                );
            }
        }
    }
    eprintln!(
        "#158 {format:?} rows=4 ids={expected:?} source={:?} stack={} pos={pos:?} limits={limit:?} log_scale={scale} angle_deg={angle} covariance={cov} dc={dc} ac={ac} alpha={alpha} linear={proxy}",
        meta.source, meta.stack_sha256
    );
    if sog {
        assert!(dc <= 0.5 && ac <= 0.5 && scale <= 0.5 && angle <= 1.2 && proxy <= 0.02);
        assert!(
            alpha
                <= if format == Format::SogV2 {
                    1. / 255.
                } else {
                    0.012
                }
        );
    }
}
