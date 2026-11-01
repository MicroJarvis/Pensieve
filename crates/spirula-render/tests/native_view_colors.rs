use nalgebra::Vector3;
use spirula_core::{CancelToken, ColorBasis};
use spirula_render::{GpuViewColor, ViewColorInput, ViewColorOptions, evaluate_view_color};

fn bits(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f32::from_bits(x.as_u64().unwrap() as u32))
        .collect()
}
fn golden() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../fixtures/render/view-colors.json")).unwrap()
}
fn input<'a>(case: &serde_json::Value, values: &'a [f32]) -> ViewColorInput<'a> {
    let basis = ColorBasis::try_new(
        case["stored_sh"].as_u64().unwrap() as u32,
        case["sb_lobes"].as_u64().unwrap() as u32,
    )
    .unwrap()
    .activate_sh(case["active_sh"].as_i64().unwrap() as i32);
    ViewColorInput {
        basis,
        direction: Vector3::from_row_slice(&values[3..6]),
        dc: Vector3::from_row_slice(&values[6..9]),
        upstream: Vector3::from_row_slice(&values[9..12]),
        row: &values[12..12 + basis.stored().row_floats()],
    }
}
fn flatten(output: &spirula_render::ViewColorOutput) -> Vec<f32> {
    output
        .color
        .iter()
        .chain(output.dc_gradient.iter())
        .chain(output.direction_gradient.iter())
        .chain(&output.row_gradient)
        .copied()
        .collect()
}
#[test]
fn cpu_matches_native_slang_components() {
    let g = golden();
    let mut max = 0.0f32;
    for (i, case) in g["cases"].as_array().unwrap().iter().enumerate() {
        let values = bits(&case["input_bits"]);
        let expected = bits(&case["output_bits"]);
        let actual = flatten(&evaluate_view_color(input(case, &values)).unwrap());
        for (slot, (a, b)) in actual.iter().zip(&expected).enumerate() {
            let error = (a - b).abs();
            max = max.max(error);
            assert!(
                a.is_finite() && b.is_finite() && error <= 4e-5 + 4e-5 * b.abs(),
                "case {i} slot {slot}: {a} != {b}, error {error}"
            );
        }
    }
    eprintln!("native CPU color max absolute error {max}");
}
#[test]
fn gpu_matches_native_slang_components() {
    let mut ctx =
        match spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU: {e:?}"
                );
                return;
            }
        };
    let g = golden();
    let cases = g["cases"].as_array().unwrap();
    let values: Vec<_> = cases.iter().map(|c| bits(&c["input_bits"])).collect();
    let inputs: Vec<_> = cases
        .iter()
        .zip(&values)
        .map(|(c, v)| Some(input(c, v)))
        .collect();
    let (outputs, metrics) = GpuViewColor::run(
        &mut ctx,
        &inputs,
        ViewColorOptions::default(),
        &CancelToken::new(),
    )
    .unwrap();
    let mut max = 0.0f32;
    for (i, (actual, case)) in outputs.iter().zip(cases).enumerate() {
        for (slot, (a, b)) in flatten(actual)
            .iter()
            .zip(bits(&case["output_bits"]))
            .enumerate()
        {
            let error = (a - b).abs();
            max = max.max(error);
            assert!(
                error <= 8e-5 + 8e-5 * b.abs(),
                "GPU case {i} slot {slot}: {a} != {b}, error {error}"
            );
        }
    }
    eprintln!("native GPU color max error {max}, {metrics:?}");
}

#[test]
fn invalid_color_inputs_culled_rows_and_failure_recovery() {
    let basis = ColorBasis::try_new(4, 8).unwrap().activate_sh(4);
    let row = [0.01; 120];
    let input = ViewColorInput {
        basis,
        direction: Vector3::new(0.2, -0.3, -2.0),
        dc: Vector3::new(0.2, 0.3, 0.4),
        row: &row,
        upstream: Vector3::new(0.1, -0.2, 0.3),
    };
    assert!(
        evaluate_view_color(ViewColorInput {
            direction: Vector3::zeros(),
            ..input
        })
        .is_err()
    );
    assert!(
        evaluate_view_color(ViewColorInput {
            row: &row[..119],
            ..input
        })
        .is_err()
    );
    assert!(
        evaluate_view_color(ViewColorInput {
            direction: Vector3::new(f32::MAX, 0., 0.),
            ..input
        })
        .is_err()
    );
    let mut ctx =
        match spirula_gpu::GpuContext::open(&spirula_gpu::CapabilityRequest::diagnose_default()) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                    "required GPU {e:?}"
                );
                return;
            }
        };
    let options = ViewColorOptions::default();
    let cancel = CancelToken::new();
    let peak = ctx.resource_accounting().peak_bytes;
    assert!(
        GpuViewColor::run(
            &mut ctx,
            &[Some(input)],
            ViewColorOptions {
                max_host_bytes: 1,
                ..options
            },
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    let canceled = CancelToken::new();
    canceled.request(spirula_core::CancelReason::User);
    assert!(GpuViewColor::run(&mut ctx, &[Some(input)], options, &canceled).is_err());
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    ctx.inject_next_wait_timeout();
    assert!(GpuViewColor::run(&mut ctx, &[Some(input)], options, &cancel).is_err());
    assert!(ctx.retained_submission_count() > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(16),
        current_bytes: Some(0),
        budget_bytes: Some(1),
    });
    assert!(GpuViewColor::run(&mut ctx, &[Some(input)], options, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(GpuViewColor::run(&mut ctx, &[Some(input)], options, &cancel).is_err());
    assert_eq!(ctx.pending_resource_counts().commands, 0);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let (outputs, _) = GpuViewColor::run(&mut ctx, &[None, Some(input)], options, &cancel).unwrap();
    assert!(flatten(&outputs[0]).iter().all(|v| v.to_bits() == 0));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let mut bad_row = row;
    bad_row[77] = f32::NAN;
    assert!(
        GpuViewColor::run(
            &mut ctx,
            &[Some(ViewColorInput {
                row: &bad_row,
                ..input
            })],
            options,
            &cancel
        )
        .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
