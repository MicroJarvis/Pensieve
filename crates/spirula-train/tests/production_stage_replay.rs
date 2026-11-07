//! Numerical replay of real TrainerSession boundaries. Admission/hash checks
//! alone cannot attest that production tensors follow the reference algorithms.
use nalgebra::Vector3;
use spirula_core::{CancelToken, LoadedTrainConfig, ReferenceModelTensors, TrainConfig};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::oracle_manifest::production::{
    ProductionBudget, ProductionBundle, ProductionRecord,
};
use spirula_render::NativeModelGradients;
use spirula_train::ReferenceSplatModel;
use spirula_train::{
    NativeFp32Optimizer, NativeStepScheduleInput, NativeUpdateBudget, SeedInitialization,
    SeedLayout, capture_native_device_bias, resolve_native_step_schedule,
};
use std::path::PathBuf;

fn root() -> PathBuf {
    spirula_io::fixtures::default_fixture_root().join("oracle/production-stage-v1")
}
fn config() -> TrainConfig {
    LoadedTrainConfig::parse(
        &std::fs::read_to_string(root().join("effective-config.json")).unwrap(),
    )
    .unwrap()
    .config
}
fn tensor(bundle: &ProductionBundle, record: &ProductionRecord, name: &str) -> Vec<f32> {
    bundle
        .read_f32(record.tensors.iter().find(|t| t.name() == name).unwrap())
        .unwrap()
}
fn flatten(rows: &[Vector3<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}
fn arrays(t: ReferenceModelTensors<'_>) -> [(&'static str, Vec<f32>); 6] {
    [
        ("means", flatten(t.means)),
        (
            "quats_wxyz",
            t.quats_wxyz.iter().flatten().copied().collect(),
        ),
        ("scales_log", flatten(t.scales_log)),
        ("opacities_logit", t.opacities_logit.to_vec()),
        ("features_dc", flatten(t.features_dc)),
        ("features_sh", t.features_sh.to_vec()),
    ]
}

fn vector3(values: Vec<f32>) -> Vec<Vector3<f32>> {
    values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vector3::from_row_slice(v))
        .collect()
}
fn from_record(
    bundle: &ProductionBundle,
    record: &ProductionRecord,
    cfg: &TrainConfig,
    gradients: bool,
) -> SeedInitialization {
    let names = if gradients {
        [
            "grad_means",
            "grad_quats",
            "grad_scales",
            "grad_opacities",
            "grad_dc",
            "grad_sh",
        ]
    } else {
        [
            "means",
            "quats_wxyz",
            "scales_log",
            "opacities_logit",
            "features_dc",
            "features_sh",
        ]
    };
    SeedInitialization {
        layout: SeedLayout::for_points(record.valid_count as usize, cfg).unwrap(),
        means: vector3(tensor(bundle, record, names[0])),
        quats_wxyz: tensor(bundle, record, names[1]).as_chunks::<4>().0.to_vec(),
        scales_log: vector3(tensor(bundle, record, names[2])),
        opacities_logit: tensor(bundle, record, names[3]),
        features_dc: vector3(tensor(bundle, record, names[4])),
        features_sh: tensor(bundle, record, names[5]),
        rng_draws: 0,
    }
}
fn refs(seed: &SeedInitialization) -> ReferenceModelTensors<'_> {
    ReferenceModelTensors {
        means: &seed.means,
        quats_wxyz: &seed.quats_wxyz,
        scales_log: &seed.scales_log,
        opacities_logit: &seed.opacities_logit,
        features_dc: &seed.features_dc,
        features_sh: &seed.features_sh,
    }
}
fn moments(bundle: &ProductionBundle, record: &ProductionRecord, prefix: &str) -> Vec<f32> {
    let fields = [
        "Means",
        "Quats",
        "Scales",
        "Opacities",
        "FeaturesDc",
        "FeaturesSh",
    ];
    let columns = fields.map(|name| tensor(bundle, record, &format!("{prefix}_{name}")));
    let cap = record.capacity as usize;
    (0..cap)
        .flat_map(|i| {
            columns.iter().flat_map(move |column| {
                let width = column.len() / cap;
                column[i * width..(i + 1) * width].iter().copied()
            })
        })
        .collect()
}
fn words(bundle: &ProductionBundle, record: &ProductionRecord, name: &str) -> Vec<u32> {
    let t = record.tensors.iter().find(|t| t.name() == name).unwrap();
    bundle
        .bytes(t)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}
fn update_gate(actual: &[f32], expected: &[f32], label: &str) -> f32 {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut fraction = 0.0_f32;
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let error = (a - e).abs();
        let limit = 2e-5 + 3e-5 * e.abs();
        assert!(
            a.is_finite() && error <= limit,
            "{label}[{i}]: {a} vs {e}, abs={error}, gate={limit}"
        );
        fraction = fraction.max(error / limit);
    }
    fraction
}

fn replay_optimizer(device_update: bool) {
    let bundle = ProductionBundle::open(&root(), ProductionBudget::default()).unwrap();
    let cancel = CancelToken::new();
    let cfg = config();
    let dataset = spirula_io::load_dataset(
        &root().join("input"),
        &spirula_io::ColmapLoadConfig {
            recon_dir: Some(cfg.colmap_recon_dir.clone()),
            train_split_fraction: cfg.train_split_fraction,
            eval_mode: cfg.eval_mode.clone(),
            scene_center: cfg.scene_center.clone(),
            scene_center_threshold: cfg.scene_center_threshold,
            ..Default::default()
        },
        Some(&cancel),
    )
    .unwrap();
    let mut ctx = match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(ctx) => ctx,
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU: {e:?}"
            );
            return;
        }
    };
    let budget = NativeUpdateBudget::default();
    let mut updates = 0;
    let mut fraction = 0.0_f32;
    for run in bundle.runs() {
        for logical_step in 0..6 {
            let previous = if logical_step == 0 {
                &run.records[0]
            } else {
                run.records
                    .iter()
                    .find(|r| r.stage == "densified" && r.step == logical_step - 1)
                    .unwrap()
            };
            let backward = run
                .records
                .iter()
                .find(|r| r.stage == "backward" && r.step == logical_step)
                .unwrap();
            let expected = run
                .records
                .iter()
                .find(|r| r.stage == "optimized" && r.step == logical_step)
                .unwrap();
            let mut model = ReferenceSplatModel::try_from_seed(
                from_record(&bundle, previous, &cfg, false),
                &cfg,
                1 << 20,
                &cancel,
            )
            .unwrap();
            let cap = model.layout().capacity();
            let count = model.layout().count();
            let d = 14 + model.layout().basis().row_floats();
            let (m1, m2, ages, visits) = if logical_step == 0 {
                (
                    vec![0.0; cap * d],
                    vec![0.0; cap * d],
                    vec![1; cap],
                    vec![0; cap],
                )
            } else {
                (
                    moments(&bundle, previous, "m1"),
                    moments(&bundle, previous, "m2"),
                    words(&bundle, previous, "ages")
                        .into_iter()
                        .map(|a| i32::try_from(a).unwrap() + 1)
                        .collect(),
                    words(&bundle, previous, "visits"),
                )
            };
            let mut optim = NativeFp32Optimizer::from_parts(
                &model,
                m1,
                m2,
                ages,
                visits,
                vec![0.0; cap],
                1 << 20,
                &cancel,
            )
            .unwrap();
            let input_grad = from_record(&bundle, backward, &cfg, true);
            let mut grad = NativeModelGradients::bind_raw(
                model.tensors(),
                count,
                model.layout().basis(),
                model.layout().color_space(),
                refs(&input_grad),
                1 << 20,
                &cancel,
            )
            .unwrap();
            let settings = resolve_native_step_schedule(
                NativeStepScheduleInput {
                    config: &cfg,
                    train_frame_scale: dataset.train_frame_scale,
                    splat_linear: model.layout().color_space().linear,
                    logical_step: logical_step as i32,
                    stored_sh_degree: model.layout().basis().sh_degree() as i32,
                },
                &cancel,
            )
            .unwrap()
            .update;
            // EngineOptim reads radii but does not write them. This capture's
            // post-optimizer radii therefore serve as an explicit fixed input;
            // it is not a replay of projection or full forward/backward.
            let radii = tensor(&bundle, expected, "radii");
            if device_update {
                optim
                    .update_gpu(
                        &mut ctx, &mut model, &mut grad, &radii, settings, budget, &cancel,
                    )
                    .unwrap();
            } else {
                let steps = if settings.per_splat_steps {
                    optim.steps()[..count].to_vec()
                } else {
                    vec![settings.scalar_step; count]
                };
                let bias = capture_native_device_bias(&mut ctx, &steps, budget, &cancel).unwrap();
                optim
                    .update_cpu_with_device_bias(
                        &mut model, &mut grad, &radii, settings, &bias, budget, &cancel,
                    )
                    .unwrap();
            }
            for (name, actual) in arrays(model.tensors()) {
                fraction = fraction.max(update_gate(
                    &actual,
                    &tensor(&bundle, expected, name),
                    &format!("{}/{logical_step}/{device_update}/{name}", run.id),
                ));
            }
            fraction = fraction.max(update_gate(
                optim.first(),
                &moments(&bundle, expected, "m1"),
                "first moment",
            ));
            fraction = fraction.max(update_gate(
                optim.second(),
                &moments(&bundle, expected, "m2"),
                "second moment",
            ));
            assert_eq!(
                optim.steps().iter().map(|a| *a as u32).collect::<Vec<_>>(),
                words(&bundle, expected, "ages")
            );
            assert_eq!(optim.visits(), words(&bundle, expected, "visits"));
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            updates += 1;
        }
    }
    assert_eq!(updates, 18);
    eprintln!(
        "production optimizer device={device_update}, frame_scale={}, updates={updates}, maximum gate fraction={fraction}",
        dataset.train_frame_scale
    );
}

#[test]
fn real_session_optimizer_boundaries_replay_on_gpu() {
    replay_optimizer(true);
}
#[test]
fn real_session_optimizer_boundaries_replay_on_cpu_with_device_bias() {
    replay_optimizer(false);
}

// Reuse the initializer's frozen absolute 2e-6 gate. Padding and discrete
// layout are exact; no production repeat/noise values become new tolerances.
#[test]
fn real_session_initialization_replays_all_capacity_rows_and_color_layout() {
    let bundle = ProductionBundle::open(&root(), ProductionBudget::default()).unwrap();
    let cancel = CancelToken::new();
    let cfg = config();
    let points =
        spirula_io::colmap::read_points3d_text(&root().join("input/points3D.txt"), Some(&cancel))
            .unwrap();
    let model = ReferenceSplatModel::initialize(&points, &cfg, 1 << 20, &cancel).unwrap();
    assert_eq!(model.layout().basis().sh_degree(), 3);
    assert_eq!(model.layout().basis().sb_lobes(), 0);
    let mut values = 0;
    let mut max_abs = 0.0_f32;
    for run in bundle.runs() {
        let initialized = &run.records[0];
        assert_eq!(initialized.stage, "initialized");
        assert_eq!(initialized.step, -1);
        assert_eq!(model.layout().count() as u64, initialized.valid_count);
        assert_eq!(model.layout().capacity() as u64, initialized.capacity);
        for (name, actual) in arrays(model.tensors()) {
            let expected = tensor(&bundle, initialized, name);
            assert_eq!(actual.len(), expected.len());
            let row_width = actual.len() / model.layout().capacity();
            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                if i >= model.layout().count() * row_width || e == 0.0 {
                    assert_eq!(a.to_bits(), e.to_bits(), "{}/{name}[{i}] zero", run.id);
                } else {
                    let error = (a - e).abs();
                    assert!(
                        a.is_finite() && error <= 2e-6,
                        "{}/{name}[{i}]: {a} vs {e}, abs={error}",
                        run.id
                    );
                    max_abs = max_abs.max(error);
                }
                values += 1;
            }
        }
    }
    assert_eq!(values, 2832);
    eprintln!("production initialization {values} values, maximum absolute error={max_abs}");
}
