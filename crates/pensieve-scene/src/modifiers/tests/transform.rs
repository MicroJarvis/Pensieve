use super::*;
use glam::{DMat3, DQuat, DVec3, Mat4, Vec4};

const TRS: Transform = Transform {
    translation: [0.25, -0.5, 1.25],
    rotation_xyzw: [0.2, 0.4, 0.4, 0.8],
    scale: [2., 0.5, 1.5],
};

fn tilted() -> AssetPoints {
    let p = PackedGaussians::from_parts(
        3,
        4,
        vec![
            1., -2., 3., 3., -1., 2., 1., -0.5, -1.5, 0., -3., 1., -0., 2., 3., 1., 4., 0.4, -0.25,
            -1., 0.25, 0.5, -1., -4., 1., -3., 2., -1., 0., 0.25,
        ],
        (0..36).map(|i| -(i as f32)).collect(),
        vec![-0., 1., -2.],
    )
    .unwrap();
    AssetPoints::fresh(AssetId(152), p).unwrap()
}

// Independent scalar Hamilton expansion in WXYZ. Never call the editor
// transform, glam quaternion conversions or a factor SVD for the oracle.
fn unpack(r: &[f32]) -> (DVec3, DMat3, DVec3, DMat3, f64) {
    let [a, b, c, w, x, y, z, l, m, n] = std::array::from_fn(|i| r[i] as f64);
    let norm2 = w * w + x * x + y * y + z * z;
    let axes = DMat3::from_cols(
        DVec3::new(
            w * w + x * x - y * y - z * z,
            2. * (x * y + w * z),
            2. * (x * z - w * y),
        ),
        DVec3::new(
            2. * (x * y - w * z),
            w * w - x * x + y * y - z * z,
            2. * (y * z + w * x),
        ),
        DVec3::new(
            2. * (x * z + w * y),
            2. * (y * z - w * x),
            w * w - x * x - y * y + z * z,
        ),
    ) * (1. / norm2);
    let values = DVec3::new((2. * l).exp(), (2. * m).exp(), (2. * n).exp());
    let covariance = axes * DMat3::from_diagonal(values) * axes.transpose();
    (DVec3::new(a, b, c), axes, values, covariance, norm2.sqrt())
}

fn sh_basis_oracle(direction: DVec3) -> [f64; 25] {
    let [x, y, z] = direction.to_array();
    let z2 = z * z;
    let fc1 = x * x - y * y;
    let fs1 = 2. * x * y;
    let fc2 = x * fc1 - y * fs1;
    let fs2 = x * fs1 + y * fc1;
    let fc3 = x * fc2 - y * fs2;
    let fs3 = x * fs2 + y * fc2;
    let p6 = 0.946_174_695_757_560_1 * z2 - 0.315_391_565_252_520_05;
    let p12 = z * (1.865_881_662_950_577 * z2 - 1.119_528_997_770_346);
    [
        0.282_094_791_773_878_14,
        -0.488_602_511_902_919_9 * y,
        0.488_602_511_902_919_9 * z,
        -0.488_602_511_902_919_9 * x,
        0.546_274_215_296_039_6 * fs1,
        -1.092_548_430_592_079_2 * z * y,
        p6,
        -1.092_548_430_592_079_2 * z * x,
        0.546_274_215_296_039_6 * fc1,
        -0.590_043_589_926_643_5 * fs2,
        1.445_305_721_320_277 * z * fs1,
        (-2.285_228_997_322_182 * z2 + 0.457_045_799_464_436) * y,
        p12,
        (-2.285_228_997_322_182 * z2 + 0.457_045_799_464_436) * x,
        1.445_305_721_320_277 * z * fc1,
        -0.590_043_589_926_643_5 * fc2,
        0.625_835_735_449_176_1 * fs3,
        -1.770_130_769_779_930_4 * z * fs2,
        (3.311_611_435_151_46 * z2 - 0.473_087_347_878_78) * fs1,
        z * (-4.683_325_804_901_025 * z2 + 2.007_139_630_671_867) * y,
        1.984_313_483_298_443 * z * p12 - 1.006_230_589_668_795 * p6,
        z * (-4.683_325_804_901_025 * z2 + 2.007_139_630_671_867) * x,
        (3.311_611_435_151_46 * z2 - 0.473_087_347_878_78) * fc1,
        -1.770_130_769_779_930_4 * z * fc2,
        0.625_835_735_449_176_1 * fc3,
    ]
}

fn sh_value(sh: &[f32], direction: DVec3) -> f64 {
    sh_basis_oracle(direction)
        .into_iter()
        .enumerate()
        .map(|(index, basis)| basis * f64::from(sh[index * 3]))
        .sum()
}

fn affine(linear: DMat3) -> Mat4 {
    let [a, b, c, d, e, f, g, h, i] = linear.to_cols_array();
    Mat4::from_cols(
        Vec4::new(a as f32, b as f32, c as f32, 0.),
        Vec4::new(d as f32, e as f32, f as f32, 0.),
        Vec4::new(g as f32, h as f32, i as f32, 0.),
        Vec4::new(0., 0., 0., 1.),
    )
}

fn sh_fixture() -> PackedGaussians {
    let mut transforms = vec![0.; 10];
    transforms[3] = 1.;
    PackedGaussians::from_parts(
        1,
        25,
        transforms,
        (0..75).map(|value| value as f32 * 0.013 - 0.4).collect(),
        vec![0.],
    )
    .unwrap()
}

#[test]
fn world_sh_rotation_uses_polar_factor_for_shear_and_reflection() {
    let child = DQuat::from_rotation_z(0.73) * DQuat::from_rotation_x(-0.41);
    let stretch = DMat3::from_cols(
        DVec3::new(2., 0.4, 0.1),
        DVec3::new(0.4, 1.5, 0.2),
        DVec3::new(0.1, 0.2, 0.8),
    );
    let cases = [
        (DMat3::from_quat(child) * stretch, DMat3::from_quat(child)),
        (
            DMat3::from_diagonal(DVec3::new(-1., 1., 1.)),
            DMat3::from_diagonal(DVec3::new(-1., 1., 1.)),
        ),
    ];
    for (linear, expected_rotation) in cases {
        let mut model = sh_fixture();
        let source = model.sh().to_vec();
        transform_matrix_preview(affine(linear), &mut model).unwrap();
        for direction in [
            DVec3::new(0.31, -0.44, 0.843).normalize(),
            DVec3::new(-0.27, 0.59, 0.76).normalize(),
            DVec3::new(0.88, 0.17, -0.44).normalize(),
        ] {
            let expected = sh_value(&source, expected_rotation.transpose() * direction);
            let actual = sh_value(model.sh(), direction);
            assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
        }
    }
}

#[test]
fn world_transform_rejects_nonfinite_matrix_and_rotation() {
    let mut model = sh_fixture();
    assert_eq!(
        transform_matrix_preview(
            Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::Z, Vec4::new(f32::NAN, 0., 0., 1.),),
            &mut model
        ),
        Err(EvaluationFailed)
    );
    assert_eq!(
        transform_matrix_preview(
            Mat4::from_cols(Vec4::new(f32::NAN, 0., 0., 0.), Vec4::Y, Vec4::Z, Vec4::W,),
            &mut model
        ),
        Err(DecompositionFailed)
    );
    assert_eq!(
        rotate_sh_coefficients(&mut model, DQuat::from_array([f64::NAN; 4])),
        Err(InvalidRotation)
    );
}

#[test]
fn world_sh_rotation_preserves_color_for_a_general_quaternion() {
    let mut model = PackedGaussians::from_parts(
        1,
        25,
        vec![0.; 10],
        (0..75).map(|value| value as f32 * 0.013 - 0.4).collect(),
        vec![0.],
    )
    .unwrap();
    let original = model.sh().to_vec();
    let rotation = glam::DQuat::from_rotation_z(0.73) * glam::DQuat::from_rotation_x(-0.41);
    rotate_sh_coefficients(&mut model, rotation).unwrap();
    for direction in [
        DVec3::new(0.31, -0.44, 0.843).normalize(),
        DVec3::new(-0.27, 0.59, 0.76).normalize(),
        DVec3::new(0.88, 0.17, -0.44).normalize(),
    ] {
        let source_basis = sh_basis_oracle(rotation.inverse() * direction);
        let target_basis = sh_basis_oracle(direction);
        let source = (0..25)
            .map(|index| source_basis[index] * f64::from(original[index * 3]))
            .sum::<f64>();
        let target = (0..25)
            .map(|index| target_basis[index] * f64::from(model.sh()[index * 3]))
            .sum::<f64>();
        assert!((source - target).abs() < 2e-6, "{source} != {target}");
    }
}

// Roots of the depressed cubic for a real symmetric 3x3 matrix. Recover
// each simple eigenvector from two independent rows of C - lambda I.
fn eigen(c: DMat3) -> (DVec3, DMat3) {
    use std::f64::consts::TAU;
    let mean = (c.x_axis.x + c.y_axis.y + c.z_axis.z) / 3.;
    let b = c - DMat3::IDENTITY * mean;
    let p = (b.to_cols_array().iter().map(|x| x * x).sum::<f64>() / 6.).sqrt();
    let theta = (b.determinant() / (2. * p.powi(3))).clamp(-1., 1.).acos() / 3.;
    let roots = [theta, theta - TAU / 3., theta + TAU / 3.].map(|t| mean + 2. * p * t.cos());
    let [u, v, w] = roots.map(|lambda| {
        let m = c - DMat3::IDENTITY * lambda;
        [
            m.x_axis.cross(m.y_axis),
            m.y_axis.cross(m.z_axis),
            m.z_axis.cross(m.x_axis),
        ]
        .into_iter()
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap()
        .normalize()
    });
    (DVec3::from_array(roots), DMat3::from_cols(u, v, w))
}

fn max_abs(m: DMat3) -> f64 {
    m.to_cols_array()
        .into_iter()
        .map(f64::abs)
        .fold(0., f64::max)
}

#[test]
fn known_matrix_full_covariance_and_axes() {
    // R rows [9,-12,20], [20,15,0], [-12,16,15] / 25, then scale columns.
    let a = DMat3::from_cols_array(&[0.72, 1.6, -0.96, -0.24, 0.3, 0.32, 1.2, 0., 0.9]);
    let t = DVec3::new(0.25, -0.5, 1.25);
    let p = tilted();
    let mut stack = ModifierEvaluator::new(&p);
    stack
        .add(ModifierNode::new(A, Modifier::Transform(TRS)))
        .unwrap();
    let out = evaluate(&mut stack, &p, 0, 1);
    let mut worst = [0f64; 6];
    let tolerance = [1e-6, 2e-6, 2e-6, 3e-7, 1e-12, 1e-7];
    let mut exceeded = 0;
    eprintln!("matrix={a:?} translation={t:?} input={TRS:?}");
    for (i, (r, s)) in p
        .parameters()
        .transforms()
        .as_chunks::<10>()
        .0
        .iter()
        .zip(out.parameters().transforms().as_chunks::<10>().0)
        .enumerate()
    {
        let (center, axes, values, cov, _) = unpack(r);
        let expected = a * cov * a.transpose();
        let (lambda, basis) = eigen(expected);
        let (actual, frame, eig, covariance, norm) = unpack(s);
        let naive = (a * DMat3::from_diagonal(DVec3::new(0.5, 2., 2. / 3.))) * axes;
        let wrong =
            naive * DMat3::from_diagonal(values * DVec3::new(4., 0.25, 2.25)) * naive.transpose();
        let naive_error = max_abs(wrong - expected);
        assert!(naive_error > 0.1);
        let axis_error = (0..3)
            .map(|j| frame.col(j).cross(basis.col(j)).length())
            .fold(0., f64::max);
        let errors = [
            (actual - (a * center + t)).abs().max_element(),
            max_abs(covariance - expected),
            (eig - lambda).abs().max_element(),
            axis_error,
            (frame.determinant() - 1.).abs(),
            (norm - 1.).abs(),
        ];
        assert!(eig.min_element() > 0. && frame.determinant() > 0.);
        for j in 0..6 {
            exceeded += usize::from(!errors[j].is_finite() || errors[j] > tolerance[j]);
            worst[j] = worst[j].max(errors[j]);
        }
        eprintln!(
            "row={i} input={r:?} output={s:?} expected_center={:?} expected_cov={expected:?} measured_cov={covariance:?} expected_eigen={lambda:?} measured_eigen={eig:?} expected_axes={basis:?} measured_axes={frame:?} det={} norm={norm} naive_error={naive_error} errors={errors:?}",
            a * center + t,
            frame.determinant()
        );
    }
    eprintln!(
        "center,cov,eigen,axis_sine,det,norm tolerance={tolerance:?} max={worst:?} exceeded={exceeded}"
    );
    assert_eq!(exceeded, 0);
}

#[test]
fn repeated_and_extreme_radii_remain_positive_and_reproducible() {
    for scale in [
        [1., 1., 1.],
        [2., 2., 2.],
        [2., 2., 1.],
        [2., 2.0000002, 1.],
        [1e-6, 1., 1e6],
    ] {
        let mut p = tilted();
        let mut packed = p.parameters().clone();
        for r in packed.transforms_mut().as_chunks_mut::<10>().0 {
            r[7..].fill(0.);
        }
        p.replace_parameters(p.version(), packed).unwrap();
        let mut s = ModifierEvaluator::new(&p);
        let op = Modifier::Transform(Transform {
            scale,
            ..Default::default()
        });
        s.add(ModifierNode::new(A, op.clone())).unwrap();
        let result = evaluate(&mut s, &p, 0, 1);
        let target = DVec3::from_array(scale.map(f64::from));
        for row in result.parameters().transforms().as_chunks::<10>().0 {
            let (_, axes, eig, cov, norm) = unpack(row);
            assert!((axes.determinant() - 1.).abs() < 1e-12 && (norm - 1.).abs() < 1e-7);
            let mut sorted = scale;
            sorted.sort_by(|a, b| b.total_cmp(a));
            assert!(
                (eig.sqrt() / DVec3::from_array(sorted.map(f64::from)) - DVec3::ONE)
                    .abs()
                    .max_element()
                    < 2e-6
            );
            assert!(
                max_abs(cov - DMat3::from_diagonal(target * target))
                    < 2e-6 * target.max_element().powi(2)
            );
        }
        s.set_modifier(A, op).unwrap();
        assert_eq!(
            evaluate(&mut s, &p, 0, 1).parameter_bytes(),
            result.parameter_bytes()
        );
    }
}

#[test]
fn scopes_and_instances_keep_raw_bits() {
    let mut p = tilted();
    let point = p.point_at(p.version(), 1).unwrap();
    p.set_mask(point, Mask::Selection, true).unwrap();
    for index in [0, 2] {
        let outside = p.point_at(p.version(), index).unwrap();
        p.set_mask(outside, Mask::Visibility, false).unwrap();
    }
    let another = AssetPoints::fresh(AssetId(153), points().parameters().clone()).unwrap();
    let mut a = ModifierEvaluator::new(&p);
    let mut shared = ModifierEvaluator::new(&p);
    let mut independent = ModifierEvaluator::new(&another);
    a.add(ModifierNode::new(A, Modifier::Transform(TRS)))
        .unwrap();
    let mut expected = p.parameters().clone();
    expected.transforms_mut()[10..20]
        .copy_from_slice(&evaluate(&mut a, &p, 0, 1).parameters().transforms()[10..20]);
    assert_ne!(bytes(&expected), bytes(p.parameters()));
    for scope in [
        ModifierScope::ids([point.id]),
        ModifierScope::Mask(ModifierMask::Selection),
        ModifierScope::Mask(ModifierMask::Visibility),
    ] {
        a.set_scope(A, scope).unwrap();
        assert_eq!(
            evaluate(&mut a, &p, 0, 1).parameter_bytes(),
            bytes(&expected)
        );
        assert!(evaluate(&mut shared, &p, 0, 0).is_bypassed());
        assert!(evaluate(&mut independent, &another, 0, 0).is_bypassed());
        assert_eq!(
            (shared.stack_version(), independent.stack_version()),
            (0, 0)
        );
    }
    a.set_enabled(A, false).unwrap();
    assert!(evaluate(&mut a, &p, 0, 1).is_bypassed());
    a.set_enabled(A, true).unwrap();
    assert_eq!(
        evaluate(&mut a, &p, 0, 1).parameter_bytes(),
        bytes(&expected)
    );
    eprintln!(
        "stable ID, visibility and selection outside rows exact, SH0+SH1 and logits exact, shared + independent unchanged"
    );
}

#[test]
fn invalid_edits_and_wire_values_are_atomic() {
    let p = tilted();
    let mut s = ModifierEvaluator::new(&p);
    s.add(ModifierNode::new(A, Modifier::Transform(TRS)))
        .unwrap();
    let saved = evaluate(&mut s, &p, 0, 1);
    let cached = s.cache[0].clone().unwrap();
    let encoded = serde_json::to_string(&s.nodes()[0]).unwrap();
    assert_eq!(
        serde_json::from_str::<ModifierNode>(&encoded).unwrap(),
        s.nodes()[0]
    );
    let mut extra = serde_json::to_value(TRS).unwrap();
    extra["matrix"] = serde_json::json!([[1, 0, 0], [0, 0, 0], [0, 0, 1]]);
    assert!(serde_json::from_value::<Transform>(extra).is_err());
    let mut invalid = Vec::new();
    for axis in 0..3 {
        for v in [0., -0., -1., 1e-9, 1_000_001., f32::NAN, f32::INFINITY] {
            let mut op = TRS;
            op.scale[axis] = v;
            invalid.push((op, InvalidScale));
        }
    }
    for v in [0., 1e-30, 1., f32::NAN, f32::INFINITY] {
        invalid.push((
            Transform {
                rotation_xyzw: [v; 4],
                ..TRS
            },
            InvalidRotation,
        ));
    }
    for v in [f32::MAX, -1_000_001., f32::NAN, f32::NEG_INFINITY] {
        invalid.push((
            Transform {
                translation: [v; 3],
                ..TRS
            },
            InvalidTranslation,
        ));
    }
    for (bad, err) in invalid {
        let value = Modifier::Transform(bad);
        let wire = serde_json::to_string(&value).unwrap();
        assert!(serde_json::from_str::<Modifier>(&wire).is_err());
        assert_eq!(s.add(ModifierNode::new(B, value.clone())), Err(err.clone()));
        assert_eq!(s.set_modifier(A, value), Err(err.clone()));
        assert_eq!(s.nodes(), &[ModifierNode::new(A, Modifier::Transform(TRS))]);
        assert_eq!(s.stack_version(), saved.stack_version());
        assert_eq!(
            evaluate(&mut s, &p, 1, 0).parameter_bytes(),
            saved.parameter_bytes()
        );
        assert!(Arc::ptr_eq(s.cache[0].as_ref().unwrap(), &cached));
        eprintln!("rejected={bad:?} error={err:?} source/cache/version/publication=exact");
    }
    for matrix in [
        DMat3::ZERO,
        DMat3::from_cols(DVec3::X, DVec3::X, DVec3::Z),
        DMat3::from_diagonal(DVec3::new(-1., 1., 1.)),
        DMat3::from_diagonal(DVec3::new(1., 1., 1e-12)),
        DMat3::from_diagonal(DVec3::new(2., 0.5, 1.)),
        DMat3::NAN,
    ] {
        assert_eq!(
            Transform::from_rotation_matrix(matrix),
            Err(InvalidRotationMatrix)
        );
        eprintln!("rejected rotation={matrix:?} det={}", matrix.determinant());
    }
    let half_turn =
        Transform::from_rotation_matrix(DMat3::from_diagonal(DVec3::new(-1., -1., 1.))).unwrap();
    s.set_modifier(A, Modifier::Transform(half_turn)).unwrap();
    let next = evaluate(&mut s, &p, 0, 1);
    assert_eq!(&next.parameters().transforms()[..3], &[-1., 2., 3.]);
    assert_eq!(next.stack_version(), saved.stack_version() + 1);
}

#[test]
fn invalid_source_rows_do_not_publish_and_new_source_rebuilds() {
    let mut p = tilted();
    let valid = p.parameters().clone();
    let mut s = ModifierEvaluator::new(&p);
    s.add(ModifierNode::new(A, Modifier::Transform(TRS)))
        .unwrap();
    let previous = evaluate(&mut s, &p, 0, 1);
    for (field, value) in [
        (0, f32::NAN),
        (5, f32::INFINITY),
        (7, -1000.),
        (9, 1000.),
        (3, 0.),
    ] {
        let mut invalid = valid.clone();
        let row = &mut invalid.transforms_mut()[20..];
        row[field] = value;
        if field == 3 {
            row[3..7].fill(0.);
        }
        p.replace_parameters(p.version(), invalid).unwrap();
        let original = bytes(p.parameters());
        assert_eq!(s.evaluate(&p).unwrap_err(), InvalidGaussian);
        assert_eq!(bytes(p.parameters()), original);
        assert!(s.cache.is_empty());
        assert_eq!(s.source_version(), p.version());
        assert_eq!(s.stack_version(), previous.stack_version());
        assert!(!previous.matches_source(&p));
    }
    p.replace_parameters(p.version(), valid).unwrap();
    assert_eq!(
        evaluate(&mut s, &p, 0, 1).parameter_bytes(),
        previous.parameter_bytes()
    );
}
