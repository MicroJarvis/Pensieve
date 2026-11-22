//! Synthetic P2-F04: pipeline key/cache, affine dispatch, drop/budget (no host GPU).

use spirula_core::ErrorCode;
use spirula_gpu::{
    AFFINE_U32_BIND_LAYOUT_VERSION, AFFINE_U32_BIND_LAYOUT_VERSION_V2, AFFINE_U32_ENTRY,
    AFFINE_U32_WGSL, AdapterCapabilities, AdapterClass, AdapterIdentity, AdapterLimits,
    AffineU32Params, BackendKind, BufferDesc, BufferUsage, CapabilityRequest, ComputePipelineDesc,
    FeatureBits, FieldAvailability, GpuContext, RESOURCE_ACCOUNT_SOURCE, ResourceLabel,
    SpecConstants, cpu_affine_u32, parse_shader_header,
};
use std::time::Duration;

fn sample_adapter() -> AdapterCapabilities {
    AdapterCapabilities {
        identity: AdapterIdentity {
            index: 0,
            name: "synthetic".into(),
            backend: BackendKind::Metal,
            class: AdapterClass::DiscreteGpu,
            vendor: 0,
            device: 0,
            driver: "test".into(),
            driver_info: String::new(),
            dedicated_vram_bytes: FieldAvailability::Unavailable {
                reason: "synthetic",
            },
            uuid: FieldAvailability::Unavailable {
                reason: "synthetic",
            },
        },
        features: FeatureBits::default(),
        limits: AdapterLimits {
            max_buffer_size: 1 << 30,
            max_storage_buffers_per_shader_stage: 8,
            max_compute_workgroup_storage_size: 16384,
        },
    }
}

fn open_ctx() -> GpuContext {
    GpuContext::open_synthetic(
        &CapabilityRequest::diagnose_default(),
        sample_adapter(),
        false,
    )
    .expect("synthetic open")
}

fn label(s: &str) -> ResourceLabel {
    ResourceLabel::parse(s).unwrap()
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn affine_desc(source: &str, entry: &str, mode: u32, bind: u32) -> ComputePipelineDesc {
    ComputePipelineDesc {
        source: source.to_owned(),
        entry_point: entry.to_owned(),
        spec: SpecConstants::single("MODE", mode),
        bind_layout_version: bind,
        label: label("spirula:gpu:pipeline:test"),
    }
}

#[test]
fn synthetic_header_and_cpu_reference() {
    let h = parse_shader_header(AFFINE_U32_WGSL).unwrap();
    assert_eq!(h.name, "affine-u32");
    assert_eq!(h.version, 1);
    assert_eq!(cpu_affine_u32(&[1, 2, 3], 4, 5, 7), vec![16, 20, 24]);
    assert!(parse_shader_header("not a header\n").is_err());
}

#[test]
fn synthetic_affine_non_wg_multiple_and_mode_change() {
    let mut ctx = open_ctx();
    // 100 is not a multiple of workgroup 64.
    let count = 100u32;
    let input: Vec<u32> = (0..count)
        .map(|i| i.wrapping_mul(3).wrapping_add(1))
        .collect();
    let scale = 7u32;
    let bias = 11u32;

    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:params"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let in_buf = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:in"),
            size: u64::from(count) * 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out_buf = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:out"),
            size: u64::from(count) * 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();

    let p = AffineU32Params::new(scale, bias, count);
    ctx.upload_buffer(&params, 0, &p.as_bytes()).unwrap();
    ctx.upload_buffer(&in_buf, 0, &words_to_bytes(&input))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();

    let pipe0 = ctx.obtain_affine_u32_pipeline(0).unwrap();
    ctx.dispatch_affine_u32(&pipe0, &params, &in_buf, &out_buf, count)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let t = ctx
        .readback_buffer(&out_buf, 0, u64::from(count) * 4)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let got0 = bytes_to_words(&ctx.map_readback(&t).unwrap());
    assert_eq!(got0, cpu_affine_u32(&input, scale, bias, 0));

    let pipe1 = ctx.obtain_affine_u32_pipeline(9).unwrap();
    assert_ne!(pipe0.id(), pipe1.id());
    ctx.dispatch_affine_u32(&pipe1, &params, &in_buf, &out_buf, count)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let t = ctx
        .readback_buffer(&out_buf, 0, u64::from(count) * 4)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let got1 = bytes_to_words(&ctx.map_readback(&t).unwrap());
    assert_eq!(got1, cpu_affine_u32(&input, scale, bias, 9));
    assert_ne!(got0, got1);

    drop(params);
    drop(in_buf);
    drop(out_buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    assert_eq!(ctx.resource_accounting().source, RESOURCE_ACCOUNT_SOURCE);
}

#[test]
fn cached_pipeline_preserves_fault_for_next_resource_scope() {
    let mut ctx = open_ctx();
    let pipeline = ctx.obtain_affine_u32_pipeline(0).unwrap();
    ctx.inject_next_scope_error(spirula_gpu::ScopeErrorInject::OutOfMemory {
        requested_bytes: Some(16),
        current_bytes: Some(0),
        budget_bytes: Some(1),
    });
    let cached = ctx.obtain_affine_u32_pipeline(0).unwrap();
    assert_eq!(pipeline.id(), cached.id());
    let error = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:cache-hit-fault"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .err()
        .expect("cache hit must preserve the injected allocation failure");
    assert_eq!(error.code(), ErrorCode::AllocationFailed);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    // The injected scope is consumed once; retrying can allocate normally.
    let buffer = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:cache-hit-retry"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    drop(buffer);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_pipeline_key_fields_and_cache_hit() {
    let mut ctx = open_ctx();
    assert_eq!(ctx.pipeline_cache_stats().successful_build_ns, 0);
    let base = AFFINE_U32_WGSL;
    let a = ctx
        .obtain_compute_pipeline(affine_desc(
            base,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    let stats_after_miss = ctx.pipeline_cache_stats();
    assert_eq!(stats_after_miss.misses, 1);
    assert_eq!(stats_after_miss.hits, 0);

    let a2 = ctx
        .obtain_compute_pipeline(affine_desc(
            base,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    assert_eq!(a.id(), a2.id());
    let stats_hit = ctx.pipeline_cache_stats();
    assert_eq!(stats_hit.hits, 1);
    assert_eq!(stats_hit.misses, 1);
    assert_eq!(
        stats_hit.successful_build_ns,
        stats_after_miss.successful_build_ns
    );

    // spec MODE
    let b = ctx
        .obtain_compute_pipeline(affine_desc(
            base,
            AFFINE_U32_ENTRY,
            1,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    assert_ne!(a.id(), b.id());

    // entry
    let c = ctx
        .obtain_compute_pipeline(affine_desc(
            base,
            "main_alt",
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    assert_ne!(a.id(), c.id());

    // name in header
    let renamed = base.replacen("affine-u32", "affine-u32-b", 1);
    let d = ctx
        .obtain_compute_pipeline(affine_desc(
            &renamed,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    assert_ne!(a.id(), d.id());

    // version in header
    let reversioned = base.replacen("version: 1", "version: 2", 1);
    let e = ctx
        .obtain_compute_pipeline(affine_desc(
            &reversioned,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    assert_ne!(a.id(), e.id());

    // bind_layout_version v1 vs v2 → real cache miss / distinct pipeline ids
    // (same binding ABI; v2 is an explicit supported epoch for key invalidation).
    let before_v2 = ctx.pipeline_cache_stats();
    let v2 = ctx
        .obtain_compute_pipeline(affine_desc(
            base,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION_V2,
        ))
        .unwrap();
    assert_ne!(a.id(), v2.id());
    assert_ne!(a.key().bind_layout_version, v2.key().bind_layout_version);
    let after_v2 = ctx.pipeline_cache_stats();
    assert!(after_v2.misses > before_v2.misses);
    assert!(after_v2.successful_build_ns >= before_v2.successful_build_ns);
    // unsupported epoch → typed reject
    let err = ctx
        .obtain_compute_pipeline(affine_desc(base, AFFINE_U32_ENTRY, 0, 99))
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);
    assert_eq!(ctx.pipeline_cache_stats(), after_v2);

    // same key, different source body → digest miss / rebuild (no quiet reuse)
    let mutated = format!("{base}\n// body-change-marker\n");
    let before = ctx.pipeline_cache_stats();
    let f = ctx
        .obtain_compute_pipeline(affine_desc(
            &mutated,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    let after = ctx.pipeline_cache_stats();
    assert!(after.misses > before.misses);
    assert!(after.successful_build_ns >= before.successful_build_ns);
    assert!(after.successful_build_ns > 0);
    assert_ne!(a.id(), f.id());
    ctx.reopen_synthetic(
        &CapabilityRequest::diagnose_default(),
        sample_adapter(),
        false,
    )
    .unwrap();
    let reopened = ctx.pipeline_cache_stats();
    assert_eq!(reopened.successful_build_ns, after.successful_build_ns);
    assert_eq!(
        (reopened.hits, reopened.misses, reopened.entries),
        (0, 0, 0)
    );
}

#[test]
fn synthetic_stale_handle_rejected_after_same_key_rebuild() {
    let mut ctx = open_ctx();
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:stale-p"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:stale-i"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:stale-o"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&params, 0, &AffineU32Params::new(2, 5, 4).as_bytes())
        .unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&[1, 2, 3, 4]))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();

    let old = ctx.obtain_affine_u32_pipeline(0).unwrap();
    let changed = AFFINE_U32_WGSL.replace("+ MODE;", "+ MODE + 100u;");
    assert_ne!(changed, AFFINE_U32_WGSL);
    let new = ctx
        .obtain_compute_pipeline(affine_desc(
            &changed,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    assert_ne!(old.id(), new.id());
    assert_eq!(old.key(), new.key());

    // Old handle must not dispatch after same-key replace (id lookup).
    assert_eq!(
        ctx.dispatch_affine_u32(&old, &params, &inn, &out, 4)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );

    // New handle remains live. Synthetic does not interpret WGSL body deltas
    // (host covers +100 body output); MODE/spec path still produces CPU ref.
    ctx.dispatch_affine_u32(&new, &params, &inn, &out, 4)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let t = ctx.readback_buffer(&out, 0, 16).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    assert_eq!(
        bytes_to_words(&ctx.map_readback(&t).unwrap()),
        vec![7, 9, 11, 13]
    );

    // Failed obtain must not drop the live entry (header fail before cache write;
    // host also covers same-key WGSL compile fail without dropping).
    assert_eq!(
        ctx.obtain_compute_pipeline(affine_desc(
            "totally broken\n",
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap_err()
        .code(),
        ErrorCode::ShaderFailed
    );
    // New handle (still cached) remains dispatchable.
    ctx.dispatch_affine_u32(&new, &params, &inn, &out, 4)
        .unwrap();
}

#[test]
fn synthetic_alias_and_params_count_guard() {
    let mut ctx = open_ctx();
    let pipe = ctx.obtain_affine_u32_pipeline(0).unwrap();
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:alias-p"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:alias-i"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let before = ctx.resource_accounting().current_bytes;
    assert_eq!(
        ctx.dispatch_affine_u32(&pipe, &params, &inn, &inn, 4)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    // params.count=1, dispatch.count=4 → only index 0 written (shader guard).
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:alias-o"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&params, 0, &AffineU32Params::new(2, 5, 1).as_bytes())
        .unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&[1, 2, 3, 4]))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    ctx.dispatch_affine_u32(&pipe, &params, &inn, &out, 4)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let t = ctx.readback_buffer(&out, 0, 16).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    assert_eq!(
        bytes_to_words(&ctx.map_readback(&t).unwrap()),
        vec![7, 0, 0, 0]
    );
}

#[test]
fn synthetic_illegal_usage_range_and_header_retry() {
    let mut ctx = open_ctx();
    let pipe = ctx.obtain_affine_u32_pipeline(0).unwrap();
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:params-bad"),
            size: 16,
            usage: BufferUsage::COPY_SRC_DST, // missing uniform
        })
        .unwrap();
    let in_buf = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:in-bad"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out_buf = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:out-bad"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let before = ctx.resource_accounting().current_bytes;
    assert_eq!(
        ctx.dispatch_affine_u32(&pipe, &params, &in_buf, &out_buf, 4)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    // undersized output
    let tiny = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:tiny"),
            size: 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let params_ok = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:params-ok"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    assert_eq!(
        ctx.dispatch_affine_u32(&pipe, &params_ok, &in_buf, &tiny, 4)
            .unwrap_err()
            .code(),
        ErrorCode::ValueOutOfRange
    );

    // bad header → ShaderFailed; good source retries
    let bad = ctx
        .obtain_compute_pipeline(affine_desc(
            "totally broken\n",
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap_err();
    assert_eq!(bad.code(), ErrorCode::ShaderFailed);
    assert_eq!(ctx.pipeline_cache_stats().entries, 1); // only prior pipe
    let ok = ctx.obtain_affine_u32_pipeline(0).unwrap();
    assert_eq!(ok.id(), pipe.id()); // cache hit after failed attempt
}

#[test]
fn synthetic_context_generation_and_cross_context_reject() {
    let mut a = open_ctx();
    let mut b = open_ctx();
    let pipe_a = a.obtain_affine_u32_pipeline(0).unwrap();
    let pipe_b = b.obtain_affine_u32_pipeline(0).unwrap();

    let params = a
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:p"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = a
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:i"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = a
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:o"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();

    assert_eq!(
        a.dispatch_affine_u32(&pipe_b, &params, &inn, &out, 4)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );

    a.reopen_synthetic(
        &CapabilityRequest::diagnose_default(),
        sample_adapter(),
        false,
    )
    .unwrap();
    assert_eq!(a.pipeline_cache_stats().entries, 0);
    let err = a
        .dispatch_affine_u32(&pipe_a, &params, &inn, &out, 4)
        .unwrap_err();
    assert!(
        err.code() == ErrorCode::DeviceLost || err.code() == ErrorCode::InvalidArgument,
        "code={:?}",
        err.code()
    );
}

#[test]
fn synthetic_dispatch_drop_before_and_after_submit() {
    let mut ctx = open_ctx();
    let pipe = ctx.obtain_affine_u32_pipeline(0).unwrap();
    let count = 8u32;
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:p2"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:i2"),
            size: u64::from(count) * 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:o2"),
            size: u64::from(count) * 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let p = AffineU32Params::new(2, 3, count);
    ctx.upload_buffer(&params, 0, &p.as_bytes()).unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&(0..count).collect::<Vec<_>>()))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();

    ctx.dispatch_affine_u32(&pipe, &params, &inn, &out, count)
        .unwrap();
    let pending = ctx.resource_accounting().current_bytes;
    assert!(pending > 0);
    drop(params);
    drop(inn);
    drop(out);
    // pending hold retains until submit/wait
    assert_eq!(ctx.resource_accounting().current_bytes, pending);
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);

    // after-submit retain then drop zeros
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:p3"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:i3"),
            size: u64::from(count) * 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:o3"),
            size: u64::from(count) * 4,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&params, 0, &AffineU32Params::new(1, 0, count).as_bytes())
        .unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&(0..count).collect::<Vec<_>>()))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    ctx.dispatch_affine_u32(&pipe, &params, &inn, &out, count)
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let retained = ctx.resource_accounting().current_bytes;
    assert!(retained > 0);
    drop(params);
    drop(inn);
    drop(out);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_inject_lost_clears_pipeline_cache() {
    let mut ctx = open_ctx();
    let _ = ctx.obtain_affine_u32_pipeline(0).unwrap();
    assert_eq!(ctx.pipeline_cache_stats().entries, 1);
    ctx.inject_lost("pipeline lost test");
    assert_eq!(ctx.pipeline_cache_stats().entries, 0);
    assert_eq!(
        ctx.obtain_affine_u32_pipeline(0).unwrap_err().code(),
        ErrorCode::DeviceLost
    );
}

#[test]
fn synthetic_mixed_compute_readback_ticket_drop_keeps_compute() {
    let mut ctx = open_ctx();
    let pipe = ctx.obtain_affine_u32_pipeline(0).unwrap();
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:mix-p"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:mix-i"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:mix-o"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&params, 0, &AffineU32Params::new(2, 5, 4).as_bytes())
        .unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&[1, 2, 3, 4]))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();

    ctx.dispatch_affine_u32(&pipe, &params, &inn, &out, 4)
        .unwrap();
    // Synthetic has no wgpu commands; pending staging only appears on readback.
    let other = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:mix-other"),
            size: 64,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let ticket = ctx.readback_buffer(&other, 0, 64).unwrap();
    let before = ctx.pending_resource_counts();
    assert_eq!(before.stagings, 1);
    assert_eq!(before.buffers, 4); // params+in+out holds from compute + other
    drop(ticket);
    let after_ticket = ctx.pending_resource_counts();
    assert_eq!(after_ticket.stagings, 0);
    // Source still held until drop; compute buffer holds remain.
    drop(other);
    let after = ctx.pending_resource_counts();
    assert_eq!(after.stagings, 0);
    assert_eq!(after.buffers, 3); // compute pending holds only
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let t = ctx.readback_buffer(&out, 0, 16).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    assert_eq!(
        bytes_to_words(&ctx.map_readback(&t).unwrap()),
        vec![7, 9, 11, 13]
    );
    drop(params);
    drop(inn);
    drop(out);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_interleaved_readback_abandons_do_not_drop_compute_holds() {
    let mut ctx = open_ctx();
    let pipe = ctx.obtain_affine_u32_pipeline(0).unwrap();
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:il-p"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:il-i"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:il-o"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&params, 0, &AffineU32Params::new(2, 5, 4).as_bytes())
        .unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&[1, 2, 3, 4]))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();

    ctx.dispatch_affine_u32(&pipe, &params, &inn, &out, 4)
        .unwrap();
    let a = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:il-a"),
            size: 32,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let b = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:il-b"),
            size: 32,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let ta = ctx.readback_buffer(&a, 0, 32).unwrap();
    let tb = ctx.readback_buffer(&b, 0, 32).unwrap();
    assert_eq!(ctx.pending_resource_counts().stagings, 2);
    // Drop tickets before sources, interleaved.
    drop(tb);
    drop(ta);
    assert_eq!(ctx.pending_resource_counts().stagings, 0);
    drop(b);
    drop(a);
    assert_eq!(ctx.pending_resource_counts().buffers, 3);
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    let t = ctx.readback_buffer(&out, 0, 16).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
    assert_eq!(
        bytes_to_words(&ctx.map_readback(&t).unwrap()),
        vec![7, 9, 11, 13]
    );
    drop(params);
    drop(inn);
    drop(out);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_bind_layout_v1_v2_both_dispatch_cpu_exact() {
    let mut ctx = open_ctx();
    let count = 4u32;
    let params = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:layout-p"),
            size: 16,
            usage: BufferUsage::UNIFORM_UPLOAD,
        })
        .unwrap();
    let inn = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:layout-i"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    let out = ctx
        .create_buffer(BufferDesc {
            label: label("spirula:gpu:buffer:layout-o"),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        })
        .unwrap();
    ctx.upload_buffer(&params, 0, &AffineU32Params::new(2, 5, count).as_bytes())
        .unwrap();
    ctx.upload_buffer(&inn, 0, &words_to_bytes(&[1, 2, 3, 4]))
        .unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, Some(Duration::from_secs(1))).unwrap();

    let v1 = ctx
        .obtain_compute_pipeline(affine_desc(
            AFFINE_U32_WGSL,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION,
        ))
        .unwrap();
    let v2 = ctx
        .obtain_compute_pipeline(affine_desc(
            AFFINE_U32_WGSL,
            AFFINE_U32_ENTRY,
            0,
            AFFINE_U32_BIND_LAYOUT_VERSION_V2,
        ))
        .unwrap();
    assert_ne!(v1.id(), v2.id());
    assert_eq!(v1.key().bind_layout_version, AFFINE_U32_BIND_LAYOUT_VERSION);
    assert_eq!(
        v2.key().bind_layout_version,
        AFFINE_U32_BIND_LAYOUT_VERSION_V2
    );

    for pipe in [&v1, &v2] {
        ctx.dispatch_affine_u32(pipe, &params, &inn, &out, count)
            .unwrap();
        let s = ctx.submit().unwrap();
        ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
        let t = ctx.readback_buffer(&out, 0, 16).unwrap();
        let s = ctx.submit().unwrap();
        ctx.wait(s, Some(Duration::from_secs(1))).unwrap();
        assert_eq!(
            bytes_to_words(&ctx.map_readback(&t).unwrap()),
            vec![7, 9, 11, 13]
        );
    }
}
