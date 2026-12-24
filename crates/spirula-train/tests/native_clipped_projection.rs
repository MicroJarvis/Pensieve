//! Truck frame 239. S0 row, point ID, historical rendered bit, XYZ, WXYZ,
//! log scales, logit, DC. Row 0 is the visible control. The other 21 rows
//! are the exact Rust-only set from the historical first projection.
use nalgebra::Vector3;
use spirula_core::{
    CameraPose, CancelToken, OpenCvDistortion, PinholeCamera, TrainConfig, try_mat3_row_major,
    try_vec3,
};
use spirula_render::{
    NativeRenderOptions, NativeRenderRequest, NativeRenderer, PixelGradient, RenderThresholds,
};
use spirula_train::{
    NativeFp32StepLifecycle, ReferenceSplatModel, SeedInitialization, SeedLayout,
    resolve_admitted_native_split_batch_update,
};

fn camera() -> PinholeCamera {
    let pose = CameraPose::try_new(
        try_mat3_row_major([
            -0.6785791160959836,
            0.20818668180225536,
            -0.7044066217168602,
            0.12096762567106663,
            -0.914224489490837,
            -0.38673041819169496,
            -0.7244979066483891,
            -0.34763758188001626,
            0.5951897973980373,
        ])
        .unwrap(),
        try_vec3(-2.90547995325557, -0.4040501520120483, 2.051103896207575).unwrap(),
    )
    .unwrap();
    PinholeCamera::try_new(
        979,
        546,
        581.924560546875,
        578.6701049804688,
        489.5,
        273.,
        OpenCvDistortion::try_new(0., 0., 0., 0.).unwrap(),
        pose,
    )
    .unwrap()
}

#[test]
fn truck_clipped_rows_do_not_reach_raster_or_adam_as_rendered() {
    let rows: Vec<[f32; 17]> = include_str!("data/truck-clip.tsv")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    let n = rows.len();
    assert_eq!(n, 22);
    assert_eq!(&rows[0][..3], &[0., 60830., 1.]);
    assert_eq!(rows[1..].iter().filter(|r| r[2] == 1.).count(), 12);
    // Point 129112 jumps to -883.205, below the |coordinate| > 1000 screen.
    for (row, id, y) in [(49779., 87597., 1.1705732), (124599., 129112., 0.6165723)] {
        assert!(rows.iter().any(|r| r[..3] == [row, id, 1.] && r[4] == y));
    }
    let cancel = CancelToken::new();
    let config = TrainConfig {
        cap_max: n as i32,
        min_init_fraction: 0.,
        preallocate_splat_tensors: true,
        sh_degree: 3,
        sb_lobes: 0,
        splat_color_is_linear: Some(false),
        ..Default::default()
    };
    let layout = SeedLayout::for_points(n, &config).unwrap();
    let vectors = |k: usize| {
        rows.iter()
            .map(|r| Vector3::from_row_slice(&r[k..k + 3]))
            .collect()
    };
    let seed = SeedInitialization {
        layout,
        means: vectors(3),
        quats_wxyz: rows.iter().map(|r| r[6..10].try_into().unwrap()).collect(),
        scales_log: vectors(10),
        opacities_logit: rows.iter().map(|r| r[13]).collect(),
        features_dc: vectors(14),
        features_sh: vec![0.; n * layout.color_basis.row_floats()],
        rng_draws: 0,
    };
    let mut model = ReferenceSplatModel::try_from_seed(seed, &config, u64::MAX, &cancel).unwrap();
    let request = NativeRenderRequest::try_new(
        camera(),
        model.tensors(),
        n,
        model.layout().basis().activate_sh(0),
        model.layout().color_space(),
        RenderThresholds {
            alpha_cutoff: 1. / 255.,
            ..Default::default()
        },
        &cancel,
    )
    .unwrap();
    let options = NativeRenderOptions::default();
    let state = NativeRenderer::forward_cpu(&request, options, &cancel).unwrap();
    let bins = state.forward().bins.as_ref().unwrap();
    assert_eq!(state.forward().visible_to_full, [0]);
    assert!(bins.projected[1..].iter().all(Option::is_none));
    assert!(bins.pairs.iter().all(|p| p.source_index == 0));
    let radii: Vec<_> = state.normalized_radii().collect();
    assert!(radii[0] > 0. && radii[1..].iter().all(|&x| x == 0.));
    // Nonzero synthetic upstream derivative exercises the actual backward and
    // visit predicate without replaying a training job or its image loss.
    let pixels = vec![
        PixelGradient {
            alpha: 1.,
            ..PixelGradient::ZERO
        };
        979 * 546
    ];
    let mut gradients =
        NativeRenderer::backward_cpu(&request, &state, &pixels, options, &cancel).unwrap();
    assert_ne!(gradients.opacities_logit[0], 0.);
    assert!(gradients.opacities_logit[1..].iter().all(|&x| x == 0.));
    assert!(gradients.means[1..].iter().all(|m| *m == Vector3::zeros()));
    let mut life = NativeFp32StepLifecycle::fresh(&model, u64::MAX, &cancel).unwrap();
    let (_, update) =
        resolve_admitted_native_split_batch_update(&config, &model, 1., &life, 1, &cancel).unwrap();
    assert!(update.scale_agnostic);
    life.update_cpu(
        &mut model,
        &mut gradients,
        &radii,
        update,
        Default::default(),
        &cancel,
        None,
    )
    .unwrap();
    assert_eq!(life.optimizer().visits()[0], 1);
    let stride = 14 + model.layout().basis().row_floats();
    for (i, r) in rows.iter().enumerate().skip(1) {
        assert_eq!(life.optimizer().visits()[i], 1 << 16);
        for moments in [life.optimizer().first(), life.optimizer().second()] {
            assert_eq!(&moments[i * stride..i * stride + 3], &[0.; 3]);
        }
        assert_eq!(
            model.tensors().means[i].as_slice(),
            &r[3..6],
            "row {} point {}",
            r[0],
            r[1]
        );
    }
}
