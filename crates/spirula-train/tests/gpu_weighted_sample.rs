use spirula_core::{CancelReason, CancelToken};
use spirula_gpu::{CapabilityRequest, GpuContext};
use spirula_io::oracle_manifest::refinement_sampling::read_refinement_sampling;
use spirula_train::{
    NativeWeightedSampleBudget, NativeWeightedSampleGpuBounds, NativeWeightedSampleGpuBudget,
    native_weighted_sample_cpu, native_weighted_sample_gpu,
};

const BUDGET: NativeWeightedSampleGpuBudget = NativeWeightedSampleGpuBudget {
    max_sources: 1 << 20,
    max_host_bytes: 64 << 20,
    max_gpu_bytes: 128 << 20,
};
fn gpu() -> Option<GpuContext> {
    match GpuContext::open(&CapabilityRequest::diagnose_default()) {
        Ok(c) => Some(c),
        Err(e) => {
            assert!(
                std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
                "required GPU: {e:?}"
            );
            None
        }
    }
}
fn value(key: u32) -> f32 {
    f32::from_bits(
        key ^ if key >> 31 != 0 {
            0x8000_0000
        } else {
            u32::MAX
        },
    )
}
fn gate(actual: &[u32], expected: &[u32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut worst = 0_f64;
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let av = value(a);
        let ev = value(e);
        if ev == 0.0 || ev.is_infinite() {
            assert_eq!(a, e, "special key[{i}]");
        } else {
            let error = (f64::from(av) - f64::from(ev)).abs();
            assert!(
                av.is_finite() && error <= 2e-6 + 3e-6 * f64::from(ev).abs(),
                "key[{i}] {av} vs {ev}, error={error}"
            );
            worst = worst.max(error / f64::from(ev).abs());
        }
    }
    worst
}

#[test]
fn gpu_replays_all_original_production_and_probe_keys_with_exact_full_order() {
    let Some(mut ctx) = gpu() else { return };
    eprintln!(
        "weighted sampling adapter {:?}",
        ctx.report().unwrap().adapter.identity.name
    );
    let runs =
        read_refinement_sampling(&spirula_io::fixtures::default_fixture_root(), 256 << 10).unwrap();
    let cancel = CancelToken::new();
    let mut keys = 0;
    let mut worst = 0_f64;
    for run in runs {
        for record in run.observations {
            let out = native_weighted_sample_gpu(
                &mut ctx,
                &record.weights,
                record.mask.as_deref(),
                record.count,
                record.seed,
                BUDGET,
                &cancel,
            )
            .unwrap();
            assert_eq!(
                out.sample.order, record.order,
                "{}/{} full rank",
                run.id, record.name
            );
            assert_eq!(
                out.sample.selected, record.selected,
                "{}/{} selected",
                run.id, record.name
            );
            assert_eq!(
                out.sample.eligible, record.eligible,
                "{}/{} eligible",
                run.id, record.name
            );
            worst = worst.max(gate(&out.sample.keys, &record.keys));
            keys += out.sample.keys.len();
            assert_eq!(out.dispatch_count, 25);
            assert_eq!(out.uploaded_bytes, 12 * record.weights.len() as u64 + 144);
            assert_eq!(out.readback_bytes, 16 * record.weights.len() as u64);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
        }
    }
    assert_eq!(keys, 2385);
    eprintln!("original GPU {keys} keys; max finite relative error={worst}");
}

#[test]
fn gpu_signed_zero_mask_and_infinity_boundaries_are_exact() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let cases = [
        (vec![[0.0, 1.0]; 65], None, 5),
        (vec![[-0.0, 1.0]; 65], None, 5),
        (vec![[0.0, 0.0]; 65], Some(vec![0; 65]), 0),
        (vec![[1.0, 0.0]; 65], None, 0),
        (
            vec![[1.0, 0.0]; 65],
            Some((0..65).map(|i| if i % 2 == 0 { 0 } else { -7 }).collect()),
            5,
        ),
    ];
    for (weights, mask, seed) in cases {
        let cpu = native_weighted_sample_cpu(
            &weights,
            mask.as_deref(),
            65,
            seed,
            NativeWeightedSampleBudget {
                max_sources: 65,
                max_host_bytes: 4096,
            },
            &cancel,
        )
        .unwrap();
        let gpu = native_weighted_sample_gpu(
            &mut ctx,
            &weights,
            mask.as_deref(),
            65,
            seed,
            BUDGET,
            &cancel,
        )
        .unwrap()
        .sample;
        gate(&gpu.keys, &cpu.keys);
        assert_eq!(gpu.order, cpu.order);
        assert_eq!(gpu.eligible, cpu.eligible);
    }
    assert!(
        native_weighted_sample_gpu(&mut ctx, &[[0.0, 0.0]; 4], None, 4, 0, BUDGET, &cancel)
            .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn operation_limits_and_invalid_input_fail_without_allocating_gpu_resources() {
    let Some(mut ctx) = gpu() else { return };
    let weights = [[1.0, 0.0]; 4];
    let cancel = CancelToken::new();
    let bounds = NativeWeightedSampleGpuBounds::for_shape(4, 2).unwrap();
    let peak = ctx.resource_accounting().peak_bytes;
    for budget in [
        NativeWeightedSampleGpuBudget {
            max_sources: 3,
            ..BUDGET
        },
        NativeWeightedSampleGpuBudget {
            max_host_bytes: bounds.host_peak_bytes - 1,
            ..BUDGET
        },
        NativeWeightedSampleGpuBudget {
            max_gpu_bytes: bounds.gpu_peak_bytes - 1,
            ..BUDGET
        },
    ] {
        assert!(
            native_weighted_sample_gpu(&mut ctx, &weights, None, 2, 5, budget, &cancel).is_err()
        );
    }
    for (w, mask, count) in [
        (&[][..], None, 1),
        (&weights[..], None, 0),
        (&weights[..], None, 5),
        (&weights[..], Some(&[1][..]), 1),
    ] {
        assert!(native_weighted_sample_gpu(&mut ctx, w, mask, count, 5, BUDGET, &cancel).is_err());
    }
    for w in [[f32::NAN, 0.0], [1.0, f32::INFINITY], [-1.0, 0.0]] {
        assert!(native_weighted_sample_gpu(&mut ctx, &[w], None, 1, 5, BUDGET, &cancel).is_err());
    }
    cancel.request(CancelReason::User);
    assert!(native_weighted_sample_gpu(&mut ctx, &weights, None, 2, 5, BUDGET, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().peak_bytes, peak);
    assert!(NativeWeightedSampleGpuBounds::for_shape(u32::MAX, 1).is_err());
    assert!(NativeWeightedSampleGpuBounds::for_shape(0, 1).is_err());
}

#[test]
fn exact_peak_budget_foreign_pending_and_failure_recovery_preserve_ownership() {
    use spirula_gpu::{BufferDesc, BufferUsage, ResourceLabel, ScopeErrorInject};
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let w = [[1.0, 0.0]; 257];
    let b = NativeWeightedSampleGpuBounds::for_shape(257, 13).unwrap();
    let exact = NativeWeightedSampleGpuBudget {
        max_sources: 257,
        max_host_bytes: b.host_peak_bytes,
        max_gpu_bytes: b.gpu_peak_bytes,
    };
    ctx.set_resource_budget(Some(b.gpu_peak_bytes));
    let result = native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).unwrap();
    assert_eq!(result.sample.host_peak_bytes, b.host_peak_bytes);
    assert_eq!(ctx.resource_accounting().peak_bytes, b.gpu_peak_bytes);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.set_resource_budget(Some(b.gpu_peak_bytes - 1));
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    ctx.set_resource_budget(None);
    let live = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:train:buffer:external-draw").unwrap(),
            size: 64,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.set_resource_budget(Some(b.gpu_peak_bytes));
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    ctx.set_resource_budget(None);
    ctx.upload_buffer(&live, 0, &[0; 64]).unwrap();
    let before = ctx.pending_resource_counts();
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    assert_eq!(ctx.pending_resource_counts(), before);
    ctx.abandon_unsubmitted_pending();
    drop(live);
    ctx.inject_next_scope_error(ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(4096),
        current_bytes: Some(0),
        budget_bytes: Some(4095),
    });
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_submit_error();
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_map_deadline();
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.inject_next_wait_timeout();
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
    assert!(ctx.resource_accounting().current_bytes > 0);
    ctx.wait_retained_submissions(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let retry = native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).unwrap();
    assert_eq!(result.sample.keys, retry.sample.keys);
    assert_eq!(result.sample.selected, retry.sample.selected);
    ctx.close();
    assert!(native_weighted_sample_gpu(&mut ctx, &w, None, 13, 5, exact, &cancel).is_err());
}

#[test]
fn large_partial_group_sort_keeps_exact_source_order_for_ties_and_key_ranks() {
    let Some(mut ctx) = gpu() else { return };
    let cancel = CancelToken::new();
    let n = 65537;
    let weights = (0..n)
        .map(|i| {
            [
                if i % 11 == 0 {
                    0.0
                } else {
                    (1 + i % 17) as f32 * 0.125
                },
                i as f32,
            ]
        })
        .collect::<Vec<_>>();
    let mask = (0..n).map(|i| i32::from(i % 3 != 0)).collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let out = native_weighted_sample_gpu(
        &mut ctx,
        &weights,
        Some(&mask),
        257,
        u32::MAX,
        BUDGET,
        &cancel,
    )
    .unwrap();
    let elapsed = started.elapsed();
    let cpu = native_weighted_sample_cpu(
        &weights,
        Some(&mask),
        257,
        u32::MAX,
        NativeWeightedSampleBudget {
            max_sources: n,
            max_host_bytes: 4 << 20,
        },
        &cancel,
    )
    .unwrap();
    let error = gate(&out.sample.keys, &cpu.keys);
    let mut expected = (0..n).collect::<Vec<_>>();
    expected.sort_unstable_by_key(|&i| (out.sample.keys[i as usize], i));
    assert_eq!(out.sample.order, expected);
    assert_eq!(out.sample.selected, expected[..257]);
    assert_eq!(out.sample.eligible, cpu.eligible);
    assert!(ctx.resource_accounting().peak_bytes <= out.bounds.gpu_peak_bytes);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    eprintln!(
        "pressure N={n} K=257 {:?}; gpu payload peak={} bound={}; host bound={}; relative key error={error}",
        elapsed,
        ctx.resource_accounting().peak_bytes,
        out.bounds.gpu_peak_bytes,
        out.bounds.host_peak_bytes
    );
}

#[test]
fn narrow_dispatch_rejects_foreign_family_version_entry_alias_range_and_handles() {
    use spirula_gpu::{
        BufferDesc, BufferUsage, ComputePipelineDesc, ResourceLabel, ScopeErrorInject,
        SpecConstants,
    };
    let Some(mut ctx) = gpu() else { return };
    let shader = include_str!("../shaders/native-weighted-sample.wgsl");
    let make = |ctx: &mut GpuContext, name: &str, size, usage| {
        ctx.create_buffer(BufferDesc {
            label: ResourceLabel::parse(&format!("spirula:train:buffer:{name}")).unwrap(),
            size,
            usage,
        })
        .unwrap()
    };
    let p = make(&mut ctx, "params", 16, BufferUsage::UNIFORM_UPLOAD);
    let a = make(&mut ctx, "input", 128, BufferUsage::STORAGE_COPY);
    let b = make(&mut ctx, "output", 128, BufferUsage::STORAGE_COPY);
    let pipe = |ctx: &mut GpuContext, source: String, entry: &str| {
        ctx.obtain_compute_pipeline(ComputePipelineDesc {
            source,
            entry_point: entry.into(),
            spec: SpecConstants::empty(),
            bind_layout_version: 1,
            label: ResourceLabel::parse("spirula:train:pipeline:sampling-abi-test").unwrap(),
        })
        .unwrap()
    };
    let before = ctx.pending_resource_counts();
    for (source, entry) in [
        (
            shader.replace(
                "native-weighted-sample version: 1",
                "other-family version: 1",
            ),
            "keys",
        ),
        (shader.replace("version: 1", "version: 2"), "keys"),
        (
            format!("{shader}\n@compute @workgroup_size(64) fn other() {{}}"),
            "other",
        ),
    ] {
        let wrong = pipe(&mut ctx, source, entry);
        assert!(
            ctx.dispatch_native_weighted_sample(&wrong, &p, &a, &b, 128, 128, 4)
                .is_err()
        );
    }
    let keys = pipe(&mut ctx, shader.into(), "keys");
    for (input, output, ibytes, obytes, count) in [
        (&a, &a, 128, 128, 4),
        (&a, &b, 132, 128, 4),
        (&a, &b, 128, 132, 4),
        (&a, &b, 0, 128, 4),
        (&a, &b, 128, 128, 0),
    ] {
        assert!(
            ctx.dispatch_native_weighted_sample(&keys, &p, input, output, ibytes, obytes, count)
                .is_err()
        );
    }
    assert_eq!(ctx.pending_resource_counts(), before);
    let Some(mut other) = gpu() else { return };
    let foreign = make(&mut other, "foreign", 128, BufferUsage::STORAGE_COPY);
    assert!(
        ctx.dispatch_native_weighted_sample(&keys, &p, &foreign, &b, 128, 128, 4)
            .is_err()
    );
    let foreign_pipe = pipe(&mut other, shader.into(), "keys");
    assert!(
        ctx.dispatch_native_weighted_sample(&foreign_pipe, &p, &a, &b, 128, 128, 4)
            .is_err()
    );
    let short = make(&mut ctx, "short-params", 4, BufferUsage::UNIFORM_UPLOAD);
    assert!(
        ctx.dispatch_native_weighted_sample(&keys, &short, &a, &b, 128, 128, 4)
            .is_err()
    );
    let before = ctx.pending_resource_counts();
    for entry in ["keys", "histogram", "prefix", "scatter"] {
        let valid = pipe(&mut ctx, shader.into(), entry);
        ctx.inject_next_scope_error(ScopeErrorInject::OutOfMemory {
            requested_bytes: None,
            current_bytes: None,
            budget_bytes: None,
        });
        assert!(
            ctx.dispatch_native_weighted_sample(&valid, &p, &a, &b, 128, 128, 4)
                .is_err()
        );
        assert_eq!(ctx.pending_resource_counts(), before);
    }
    ctx.inject_lost("sampling dispatch loss probe");
    assert!(
        ctx.dispatch_native_weighted_sample(&keys, &p, &a, &b, 128, 128, 4)
            .is_err()
    );
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}
