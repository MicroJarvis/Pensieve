//! Synthetic P2-F03: budget, handles, submit/wait/drop accounting (no host GPU).

use spirula_core::ErrorCode;
use spirula_gpu::{
    AdapterCapabilities, AdapterClass, AdapterIdentity, AdapterLimits, BackendKind, BufferDesc,
    BufferUsage, CapabilityRequest, FeatureBits, FieldAvailability, GpuContext, GpuWorkCounters,
    ResourceLabel, ScopeErrorInject, Texture2dDesc, TextureFormat, TextureUsage,
    rgba8_bytes_per_row,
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

fn open_ctx_with_max_buffer(max_buffer_size: u64) -> GpuContext {
    let mut req = CapabilityRequest::diagnose_default();
    req.optional_desired_limits.max_buffer_size = Some(max_buffer_size);
    GpuContext::open_synthetic(&req, sample_adapter(), false).expect("synthetic open")
}

#[test]
fn training_lease_waits_for_last_handle_and_submission_then_uses_active_range() {
    let mut ctx = open_ctx();
    let desc = |size| BufferDesc {
        label: ResourceLabel::parse("spirula:gpu:buffer:training-lease").unwrap(),
        size,
        usage: BufferUsage::STORAGE_COPY,
    };
    const MIB: u64 = 1 << 20;
    ctx.with_training_buffer_reuse(16 * MIB, |ctx| {
        let original = ctx.create_training_buffer(desc(5 * MIB))?;
        let previous_id = original.id();
        let clone = original.clone();
        drop(original);
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 0);
        ctx.upload_buffer(&clone, 0, &[7; 4])?;
        drop(clone);
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 0);
        let submission = ctx.submit()?;
        ctx.inject_next_wait_timeout();
        assert!(ctx.wait(submission, None).is_err());
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 0);
        ctx.wait(submission, None)?;
        let settled = ctx.resource_accounting();
        assert_eq!(settled.idle_training_bytes, 8 * MIB);
        assert_eq!(settled.active_bytes(), 0);
        let next = ctx.create_training_buffer(desc(6 * MIB))?;
        assert_ne!(next.id(), previous_id);
        assert_eq!(
            ctx.resource_accounting().allocated_bytes,
            settled.allocated_bytes
        );
        assert!(ctx.readback_buffer(&next, 6 * MIB, 4).is_err());
        let zero = ctx.readback_buffer(&next, 0, 4)?;
        let submission = ctx.submit()?;
        ctx.wait(submission, None)?;
        assert_eq!(ctx.map_readback(&zero)?, [0; 4]);
        Ok(())
    })
    .unwrap();
    assert_eq!(ctx.resource_accounting().idle_training_bytes, 8 * MIB);
    ctx.inject_lost("training generation changed");
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    ctx.reopen_synthetic(
        &CapabilityRequest::diagnose_default(),
        sample_adapter(),
        false,
    )
    .unwrap();
    assert_eq!(ctx.resource_accounting().idle_training_bytes, 0);
}

#[test]
fn training_growth_prepares_capacity_before_publication_and_reuses_by_role() {
    let mut ctx = open_ctx();
    let desc = |name, size| BufferDesc {
        label: ResourceLabel::parse(name).unwrap(),
        size,
        usage: BufferUsage::STORAGE_COPY,
    };
    const MIB: u64 = 1 << 20;
    let projection = "spirula:render:buffer:growth-projection";
    let color = "spirula:render:buffer:growth-color";
    let old = ctx.create_buffer(desc(projection, 4 * MIB)).unwrap();
    let new = ctx.create_buffer(desc(projection, 8 * MIB)).unwrap();
    let prepare = [desc(projection, 9 * MIB), desc(color, 2 * MIB)];
    ctx.set_resource_budget(Some(26 * MIB - 1));
    ctx.with_training_buffer_reuse(16 * MIB, |ctx| {
        let before = ctx.resource_accounting();
        assert_eq!(
            ctx.prepare_training_buffers(&prepare).unwrap_err().code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(
            ctx.resource_accounting().allocated_bytes,
            before.allocated_bytes
        );
        ctx.set_resource_budget(Some(26 * MIB));
        ctx.prepare_training_buffers(&prepare)?;
        assert_eq!(ctx.resource_accounting().current_bytes, 26 * MIB);
        assert_eq!(ctx.resource_accounting().peak_bytes, 26 * MIB);
        let previous = ctx.resource_accounting().allocated_bytes;
        let logical = desc(projection, 6 * MIB);
        assert_eq!(ctx.migration_prepared_buffer_capacity(&logical), 12 * MIB);
        let lease = ctx.create_migration_prepared_buffer(logical)?;
        assert_eq!(ctx.training_work_buffer_capacity(&lease)?, 12 * MIB);
        assert!(ctx.readback_buffer(&lease, 6 * MIB, 4).is_err());
        let next = ctx.create_migration_prepared_buffer(desc(color, 2 * MIB))?;
        assert_eq!(ctx.training_work_buffer_capacity(&next)?, 2 * MIB);
        assert_eq!(ctx.resource_accounting().allocated_bytes, previous);
        Ok(())
    })
    .unwrap();
    drop((old, new));
    assert_eq!(ctx.resource_accounting().active_bytes(), 0);
}

#[test]
fn migration_reserves_all_roles_before_reusing_a_larger_idle_lease() {
    let mut ctx = open_ctx();
    let desc = |name, size| BufferDesc {
        label: ResourceLabel::parse(name).unwrap(),
        size,
        usage: BufferUsage::STORAGE_COPY,
    };
    let projection = "spirula:render:buffer:growth-projection";
    let color = "spirula:render:buffer:growth-color";
    ctx.with_training_buffer_reuse(128, |ctx| {
        let scratch = ctx.create_migration_prepared_buffer(desc(projection, 96))?;
        let ticket = ctx.readback_buffer(&scratch, 0, 4)?;
        drop(scratch);
        let roles = [desc(projection, 64), desc(color, 48)];
        assert_eq!(ctx.training_migration_capacity(&roles)?, 112);
        let submission = ctx.submit()?;
        ctx.wait(submission, None)?;
        ctx.map_readback(&ticket)?;
        assert_eq!(ctx.migration_prepared_buffer_capacity(&roles[0]), 96);
        ctx.set_resource_budget(Some(111));
        let before = ctx.resource_accounting().allocated_bytes;
        assert_eq!(
            ctx.prepare_training_buffers(&roles).unwrap_err().code(),
            ErrorCode::AllocationFailed
        );
        assert_eq!(ctx.resource_accounting().allocated_bytes, before);
        ctx.set_resource_budget(Some(112));
        ctx.prepare_training_buffers(&roles)?;
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 112);
        let before = ctx.resource_accounting().allocated_bytes;
        let projection = ctx.create_migration_prepared_buffer(roles[0].clone())?;
        let color = ctx.create_migration_prepared_buffer(roles[1].clone())?;
        assert_eq!(ctx.training_work_buffer_capacity(&projection)?, 64);
        assert_eq!(ctx.training_work_buffer_capacity(&color)?, 48);
        assert_eq!(ctx.resource_accounting().allocated_bytes, before);
        Ok(())
    })
    .unwrap();
}

#[test]
fn migration_capacity_keeps_its_role_and_waits_for_inflight_work() {
    let mut ctx = open_ctx();
    let desc = |size| BufferDesc {
        label: ResourceLabel::parse("spirula:render:buffer:migration").unwrap(),
        size,
        usage: BufferUsage::STORAGE_COPY,
    };
    ctx.with_training_buffer_reuse(128, |ctx| {
        let lease = ctx.create_migration_prepared_buffer(desc(64))?;
        let old_id = lease.id();
        ctx.upload_buffer(&lease, 0, &[7; 4])?;
        let submission = ctx.submit()?;
        drop(lease);
        ctx.inject_next_wait_timeout();
        assert_eq!(
            ctx.wait(submission, None).unwrap_err().code(),
            ErrorCode::SubmitFailed
        );
        assert_eq!(ctx.resource_accounting().active_bytes(), 68);
        ctx.set_resource_budget(Some(68));
        assert!(matches!(ctx.create_migration_prepared_buffer(desc(32)),
            Err(error) if error.code() == ErrorCode::AllocationFailed));
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 0);
        ctx.wait(submission, None)?;
        ctx.set_resource_budget(Some(128));
        drop(ctx.create_training_buffer(desc(32))?);
        let allocated = ctx.resource_accounting().allocated_bytes;
        ctx.prepare_training_buffers(&[desc(32)])?;
        let smaller = ctx.create_migration_prepared_buffer(desc(32))?;
        assert_ne!(smaller.id(), old_id);
        assert_eq!(ctx.training_work_buffer_capacity(&smaller)?, 64);
        let generic = ctx.create_training_buffer(desc(32))?;
        assert_eq!(ctx.training_work_buffer_capacity(&generic)?, 32);
        assert_eq!(ctx.resource_accounting().allocated_bytes, allocated);
        assert!(ctx.readback_buffer(&smaller, 32, 4).is_err());
        let ticket = ctx.readback_buffer(&smaller, 0, 4)?;
        let pending = ctx.submit()?;
        ctx.inject_lost("C15 inflight migration");
        assert_eq!(
            ctx.wait(pending, None).unwrap_err().code(),
            ErrorCode::DeviceLost
        );
        assert_eq!(
            ctx.map_readback(&ticket).unwrap_err().code(),
            ErrorCode::DeviceLost
        );
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        Ok(())
    })
    .unwrap();
}

#[test]
fn training_idle_capacity_is_evicted_before_rejecting_coexistence() {
    let mut ctx = open_ctx();
    let desc = |size| BufferDesc {
        label: ResourceLabel::parse("spirula:gpu:buffer:training-budget").unwrap(),
        size,
        usage: BufferUsage::STORAGE_COPY,
    };
    ctx.set_resource_budget(Some(64));
    ctx.with_training_buffer_reuse(64, |ctx| {
        let old = ctx.create_buffer(desc(24))?;
        drop(ctx.create_training_buffer(desc(32))?);
        let new = ctx.create_buffer(desc(40))?;
        let accounting = ctx.resource_accounting();
        assert_eq!(accounting.active_bytes(), 64);
        assert_eq!(accounting.peak_bytes, 64);
        assert_eq!(accounting.idle_training_bytes, 0);
        let pending = ctx.pending_resource_counts();
        assert!(matches!(
            ctx.create_training_buffer(desc(4)),
            Err(error) if error.code() == ErrorCode::AllocationFailed
        ));
        assert_eq!(ctx.pending_resource_counts(), pending);
        drop((old, new));
        Ok(())
    })
    .unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn stage_timing_without_gpu_timestamps_reports_host_measurements() {
    let mut ctx = open_ctx();
    let work = ctx.work_counters();
    assert!(!ctx.stage_timing_active());
    ctx.start_stage_timing().unwrap();
    ctx.record_host_stage_timing("readback", std::time::Instant::now());
    let report = ctx.finish_stage_timing().unwrap();
    assert!(!report.gpu_timestamps);
    assert_eq!(report.stages["readback"].calls, 1);
    assert_eq!(report.stages["readback"].gpu_ns, None);
    assert_eq!(ctx.work_counters(), work);
    assert!(!ctx.stage_timing_active());
}

#[test]
fn stage_timing_reconciles_transfers_and_live_bytes_on_a_reused_context() {
    let mut ctx = open_ctx();
    let buffer = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:step-accounting").unwrap(),
            size: 16,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();

    for _ in 0..2 {
        let earlier = ctx.work_counters();
        ctx.start_stage_timing().unwrap();
        ctx.upload_buffer(&buffer, 0, &[42; 16]).unwrap();
        let ticket = ctx.readback_buffer(&buffer, 0, 16).unwrap();
        let submission = ctx.submit().unwrap();
        ctx.wait(submission, None).unwrap();
        assert_eq!(ctx.map_readback(&ticket).unwrap(), vec![42; 16]);
        let report = ctx.finish_stage_timing().unwrap();
        let delta = ctx.work_counters().since(earlier);
        assert_eq!(report.work_counts["step_upload_bytes"], delta.upload_bytes);
        assert_eq!(
            report.work_counts["step_readback_bytes"],
            delta.readback_bytes
        );
        assert_eq!(report.work_counts["step_submissions"], delta.submissions);
        assert_eq!(report.work_counts["step_waits"], delta.waits);
        assert_eq!(
            report.work_counts["step_readback_maps"],
            delta.readback_maps
        );
        assert_eq!(report.work_counts["ledger_allocations"], 2);
        assert_eq!(report.work_counts["ledger_releases"], 2);
        assert_eq!(report.work_counts["ledger_allocated_bytes"], 32);
        assert_eq!(report.work_counts["ledger_released_bytes"], 32);
        assert_eq!(report.work_counts["ledger_peak_live_bytes"], 48);
        assert_eq!(report.work_counts["ledger_live_bytes_at_start"], 16);
        assert_eq!(report.work_counts["probe_submissions"], 0);
        for stage in [
            "upload_encode_host",
            "readback_encode_host",
            "queue_submit_host",
            "queue_wait_host",
            "readback_map_host",
        ] {
            assert_eq!(report.stages[stage].calls, 1);
        }
        assert_eq!(report.work_counts["ledger_live_bytes_at_end"], 16);
    }
}

#[test]
fn synthetic_work_counters_track_resource_api_outcomes() {
    let mut ctx = open_ctx();
    let start = ctx.work_counters();
    assert_eq!(start, GpuWorkCounters::default());
    let buffer = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:counters").unwrap(),
            size: 16,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let texture = ctx
        .create_texture_2d(Texture2dDesc {
            label: ResourceLabel::parse("spirula:gpu:texture:counters").unwrap(),
            width: 1,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_SRC_DST,
        })
        .unwrap();
    assert!(ctx.upload_buffer(&buffer, 0, &[0; 20]).is_err());
    assert!(ctx.upload_texture_rgba8(&texture, &[0; 512]).is_err());
    assert_eq!(ctx.work_counters(), start);

    ctx.upload_buffer(&buffer, 4, &[1; 12]).unwrap();
    ctx.upload_texture_rgba8(&texture, &[2; 8]).unwrap();
    let buffer_ticket = ctx.readback_buffer(&buffer, 8, 8).unwrap();
    let texture_ticket = ctx.readback_texture_rgba8(&texture).unwrap();
    assert!(ctx.map_readback(&buffer_ticket).is_err());
    ctx.inject_next_submit_error();
    assert!(ctx.submit().is_err());
    let staged = GpuWorkCounters {
        upload_bytes: 20,
        ..start
    };
    assert_eq!(ctx.work_counters(), staged);

    let submission = ctx.submit().unwrap();
    ctx.inject_next_wait_timeout();
    assert!(ctx.wait(submission, None).is_err());
    assert_eq!(
        ctx.work_counters().since(staged),
        GpuWorkCounters {
            submissions: 1,
            ..start
        }
    );
    ctx.wait(submission, None).unwrap();
    let waited = ctx.work_counters();
    ctx.inject_next_map_deadline();
    assert!(ctx.map_readback(&texture_ticket).is_err());
    assert_eq!(ctx.work_counters(), waited);
    assert_eq!(ctx.map_readback(&buffer_ticket).unwrap(), [1; 8]);
    assert_eq!(ctx.map_readback(&texture_ticket).unwrap(), [2; 8]);
    assert!(ctx.map_readback(&texture_ticket).is_err());
    assert_eq!(
        ctx.work_counters().since(staged),
        GpuWorkCounters {
            readback_bytes: 16,
            submissions: 1,
            waits: 1,
            readback_maps: 2,
            ..start
        }
    );
    assert_eq!(start.since(ctx.work_counters()), start);

    let before_latched_failure = ctx.work_counters();
    ctx.inject_next_post_submit_scope_error(ScopeErrorInject::Validation);
    let empty_submission = ctx.submit().unwrap();
    assert!(ctx.wait(empty_submission, None).is_err());
    assert_eq!(
        ctx.work_counters().since(before_latched_failure),
        GpuWorkCounters {
            submissions: 1,
            ..start
        }
    );
    let before_reopen = ctx.work_counters();
    ctx.reopen_synthetic(
        &CapabilityRequest::diagnose_default(),
        sample_adapter(),
        false,
    )
    .unwrap();
    assert_eq!(ctx.work_counters(), before_reopen);
}

#[test]
fn synthetic_buffer_roundtrip_and_budget_zero() {
    let mut ctx = open_ctx();
    let label = ResourceLabel::parse("spirula:gpu:buffer:probe").unwrap();
    let buf = ctx
        .create_buffer(BufferDesc {
            label,
            size: 16,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let pattern = (0u8..16).collect::<Vec<_>>();
    ctx.upload_buffer(&buf, 0, &pattern).unwrap();
    let sub = ctx.submit().unwrap();
    ctx.wait(sub, Some(Duration::from_secs(1))).unwrap();
    let ticket = ctx.readback_buffer(&buf, 0, 16).unwrap();
    let sub2 = ctx.submit().unwrap();
    ctx.wait(sub2, Some(Duration::from_secs(1))).unwrap();
    let out = ctx.map_readback(&ticket).unwrap();
    assert_eq!(out, pattern);
    drop(buf);
    let acc = ctx.resource_accounting();
    assert_eq!(acc.current_bytes, 0, "all accounted bytes released");
    assert!(acc.peak_bytes >= 16);
    assert_eq!(acc.source, spirula_gpu::RESOURCE_ACCOUNT_SOURCE);
}

#[test]
fn synthetic_texture_non_256_row_pitch_roundtrip() {
    let mut ctx = open_ctx();
    // width=1 → raw row 4 bytes, pitched to 256
    assert_eq!(rgba8_bytes_per_row(1).unwrap(), 256);
    let tex = ctx
        .create_texture_2d(Texture2dDesc {
            label: ResourceLabel::parse("spirula:gpu:texture:probe").unwrap(),
            width: 1,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_SRC_DST,
        })
        .unwrap();
    let pixels = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
    ctx.upload_texture_rgba8(&tex, &pixels).unwrap();
    let sub = ctx.submit().unwrap();
    ctx.wait(sub, None).unwrap();
    let ticket = ctx.readback_texture_rgba8(&tex).unwrap();
    let sub2 = ctx.submit().unwrap();
    ctx.wait(sub2, None).unwrap();
    let out = ctx.map_readback(&ticket).unwrap();
    assert_eq!(out, pixels);
    drop(tex);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_budget_preflight_rejects() {
    let mut ctx = open_ctx();
    ctx.set_resource_budget(Some(8));
    let Err(err) = ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse("spirula:gpu:buffer:big").unwrap(),
        size: 64,
        usage: BufferUsage::COPY_DST,
    }) else {
        panic!("expected budget preflight failure");
    };
    assert_eq!(err.code(), ErrorCode::AllocationFailed);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_illegal_range_and_label() {
    assert!(ResourceLabel::parse("bad").is_err());
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:r").unwrap(),
            size: 8,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let err = ctx.upload_buffer(&buf, 4, &[0u8; 8]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

#[test]
fn synthetic_drop_after_submit_still_waits_then_zeros() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:drop").unwrap(),
            size: 32,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[9u8; 32]).unwrap();
    let sub = ctx.submit().unwrap();
    drop(buf); // destroy pending while in-flight
    ctx.wait(sub, None).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_clone_does_not_double_account() {
    let mut ctx = open_ctx();
    let a = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:share").unwrap(),
            size: 24,
            usage: BufferUsage::COPY_DST,
        })
        .unwrap();
    let before = ctx.resource_accounting().current_bytes;
    let b = a.clone();
    assert_eq!(ctx.resource_accounting().current_bytes, before);
    drop(a);
    assert_eq!(ctx.resource_accounting().current_bytes, before);
    drop(b);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_cross_context_and_reopen_reject() {
    let mut a = open_ctx();
    let mut b = open_ctx();
    let buf = a
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:x").unwrap(),
            size: 4,
            usage: BufferUsage::COPY_DST,
        })
        .unwrap();
    let err = b.upload_buffer(&buf, 0, &[1, 2, 3, 4]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);

    a.reopen_synthetic(
        &CapabilityRequest::diagnose_default(),
        sample_adapter(),
        false,
    )
    .unwrap();
    let err = a.upload_buffer(&buf, 0, &[1, 2, 3, 4]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::DeviceLost);
}

#[test]
fn synthetic_wait_timeout_retains_budget_then_retry_completes() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:timeout").unwrap(),
            size: 16,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[1u8; 16]).unwrap();
    let sub = ctx.submit().unwrap();
    let before = ctx.resource_accounting().current_bytes;
    assert!(
        before > 0,
        "staging+buffer should be accounted after submit"
    );

    ctx.inject_next_wait_timeout();
    let err = ctx.wait(sub, Some(Duration::from_millis(1))).unwrap_err();
    assert_eq!(err.code(), ErrorCode::SubmitFailed);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        before,
        "timeout must not free in-flight staging/resources"
    );

    // Later wait completes and upload staging is reclaimed.
    ctx.wait(sub, None).unwrap();
    drop(buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_wait_timeout_allows_unrelated_drop_then_completes() {
    use std::sync::{Arc, Barrier};
    use std::thread;

    let mut ctx = open_ctx();
    let idle = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:idle-drop").unwrap(),
            size: 32,
            usage: BufferUsage::COPY_DST,
        })
        .unwrap();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:timeout-drop").unwrap(),
            size: 64,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[9u8; 64]).unwrap();
    let sub = ctx.submit().unwrap();
    let before = ctx.resource_accounting().current_bytes;
    assert_eq!(before, 32 + 64 + 64); // idle + device + staging

    let barrier = Arc::new(Barrier::new(2));
    let barrier_drop = Arc::clone(&barrier);
    let dropper = thread::spawn(move || {
        barrier_drop.wait();
        drop(idle);
    });

    ctx.inject_next_wait_timeout();
    // Release dropper as wait enters its unlocked timeout window (yields).
    barrier.wait();
    let err = ctx.wait(sub, None).unwrap_err();
    dropper
        .join()
        .expect("idle drop must not panic via poisoned ledger");
    assert_eq!(err.code(), ErrorCode::SubmitFailed);
    let after = ctx.resource_accounting().current_bytes;
    assert_eq!(
        after,
        before - 32,
        "unrelated idle Drop during unlocked timeout is legal; submission retained"
    );

    ctx.wait(sub, None).unwrap();
    drop(buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_map_deadline_retains_staging_for_retry() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:map-deadline").unwrap(),
            size: 8,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[2u8; 8]).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, None).unwrap();
    let ticket = ctx.readback_buffer(&buf, 0, 8).unwrap();
    let s2 = ctx.submit().unwrap();
    ctx.wait(s2, None).unwrap();
    let before = ctx.resource_accounting().current_bytes;

    ctx.inject_next_map_deadline();
    let err = ctx.map_readback(&ticket).unwrap_err();
    assert_eq!(err.code(), ErrorCode::SubmitFailed);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        before,
        "map deadline must not free staging after GPU-ready"
    );

    // Same ticket retries after deadline; GPU work was already confirmed complete.
    let out = ctx.map_readback(&ticket).unwrap();
    assert_eq!(out, vec![2u8; 8]);
    drop(buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_repeat_cycles_no_budget_leak() {
    let mut ctx = open_ctx();
    ctx.set_resource_budget(Some(1024));
    for _ in 0..8 {
        let buf = ctx
            .create_buffer(BufferDesc {
                label: ResourceLabel::parse("spirula:gpu:buffer:cycle").unwrap(),
                size: 64,
                usage: BufferUsage::COPY_SRC_DST,
            })
            .unwrap();
        ctx.upload_buffer(&buf, 0, &[7u8; 64]).unwrap();
        let s = ctx.submit().unwrap();
        ctx.wait(s, None).unwrap();
        let t = ctx.readback_buffer(&buf, 0, 64).unwrap();
        let s2 = ctx.submit().unwrap();
        ctx.wait(s2, None).unwrap();
        let _ = ctx.map_readback(&t).unwrap();
        drop(buf);
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
    }
}

#[test]
fn synthetic_pending_encode_drop_retains_accounting() {
    // Probe: create64 + upload64 then drop handle before submit must keep 128.
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:pending-drop").unwrap(),
            size: 64,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[1u8; 64]).unwrap();
    let encoded = ctx.resource_accounting().current_bytes;
    assert_eq!(encoded, 128, "buffer+staging accounted after encode");
    drop(buf);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        128,
        "encoded work still retains resource accounting until submit/wait"
    );
    let sub = ctx.submit().unwrap();
    ctx.wait(sub, None).unwrap();
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        0,
        "pending destroy reclaims after wait"
    );
}

#[test]
fn synthetic_pending_texture_encode_drop_retains_accounting() {
    let mut ctx = open_ctx();
    let tex = ctx
        .create_texture_2d(Texture2dDesc {
            label: ResourceLabel::parse("spirula:gpu:texture:pending-drop").unwrap(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_SRC_DST,
        })
        .unwrap();
    // padded staging = 256 for 1x1 rgba8
    let padded = 256u64;
    let device_bytes = padded; // texture accounted as padded
    ctx.upload_texture_rgba8(&tex, &[1, 2, 3, 4]).unwrap();
    let encoded = ctx.resource_accounting().current_bytes;
    assert_eq!(encoded, device_bytes + padded);
    drop(tex);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        encoded,
        "texture pending encode retains accounting"
    );
    let sub = ctx.submit().unwrap();
    ctx.wait(sub, None).unwrap();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_abandon_completed_ticket_releases_staging() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:ticket-drop").unwrap(),
            size: 64,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[3u8; 64]).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, None).unwrap();
    let ticket = ctx.readback_buffer(&buf, 0, 64).unwrap();
    let s2 = ctx.submit().unwrap();
    ctx.wait(s2, None).unwrap();
    drop(ticket); // abandon after GPU-ready, without map
    drop(buf);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        0,
        "abandoned completed ticket must release staging budget"
    );
}

#[test]
fn synthetic_early_map_keeps_ticket_reclaim_path() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:early-map").unwrap(),
            size: 64,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    ctx.upload_buffer(&buf, 0, &[4u8; 64]).unwrap();
    let s = ctx.submit().unwrap();
    ctx.wait(s, None).unwrap();
    let ticket = ctx.readback_buffer(&buf, 0, 64).unwrap();
    let err = ctx.map_readback(&ticket).unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);
    // Ticket still usable after not-ready Err.
    let s2 = ctx.submit().unwrap();
    ctx.wait(s2, None).unwrap();
    let out = ctx.map_readback(&ticket).unwrap();
    assert_eq!(out, vec![4u8; 64]);
    drop(ticket);
    drop(buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_early_map_then_drop_ticket_after_wait_zeros() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:early-map-drop").unwrap(),
            size: 64,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let ticket = ctx.readback_buffer(&buf, 0, 64).unwrap();
    let _ = ctx.map_readback(&ticket).unwrap_err();
    let s = ctx.submit().unwrap();
    ctx.wait(s, None).unwrap();
    drop(ticket);
    drop(buf);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        0,
        "consumed ticket has recovery via Drop after completion"
    );
}

#[test]
fn synthetic_drop_ticket_before_submit_releases_staging() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:pre-submit-ticket").unwrap(),
            size: 32,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let ticket = ctx.readback_buffer(&buf, 0, 32).unwrap();
    assert!(ctx.resource_accounting().current_bytes >= 64);
    drop(ticket);
    assert_eq!(
        ctx.resource_accounting().current_bytes,
        32,
        "pre-submit ticket Drop frees staging only"
    );
    drop(buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_texture_dimension_rejects_before_wgpu() {
    let mut ctx = open_ctx();
    // Synthetic device_limits.max_texture_dimension_2d = 8192.
    let Err(err) = ctx.create_texture_2d(Texture2dDesc {
        label: ResourceLabel::parse("spirula:gpu:texture:oversize").unwrap(),
        width: 1_000_000,
        height: 1,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::COPY_SRC_DST,
    }) else {
        panic!("expected oversize texture to fail");
    };
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert!(err.message().contains("max_texture_dimension_2d"));
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_copy_alignment_rejects_without_reserve() {
    let mut ctx = open_ctx();
    let buf = ctx
        .create_buffer(BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:align").unwrap(),
            size: 16,
            usage: BufferUsage::COPY_SRC_DST,
        })
        .unwrap();
    let before = ctx.resource_accounting().current_bytes;
    let err = ctx.upload_buffer(&buf, 1, &[1, 2, 3, 4]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert!(err.message().contains("COPY_BUFFER_ALIGNMENT"));
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    let err = ctx.upload_buffer(&buf, 0, &[1, 2, 3]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    let err = ctx.readback_buffer(&buf, 1, 4).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    let err = ctx.readback_buffer(&buf, 0, 3).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(ctx.resource_accounting().current_bytes, before);
    drop(buf);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_texture_staging_rejects_over_max_buffer_size() {
    // 1x1 RGBA8 is a valid texture; padded staging is 256 > max_buffer_size 128.
    let mut ctx = open_ctx_with_max_buffer(128);
    assert_eq!(ctx.report().unwrap().device_limits.max_buffer_size, 128);
    let tex = ctx
        .create_texture_2d(Texture2dDesc {
            label: ResourceLabel::parse("spirula:gpu:texture:staging-limit").unwrap(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_SRC_DST,
        })
        .unwrap();
    let before = ctx.resource_accounting().current_bytes;
    let err = ctx.upload_texture_rgba8(&tex, &[1, 2, 3, 4]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert!(err.message().contains("max_buffer_size"));
    assert_eq!(ctx.resource_accounting().current_bytes, before);

    let err = ctx.readback_texture_rgba8(&tex).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(ctx.resource_accounting().current_bytes, before);
    drop(tex);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn synthetic_completed_submissions_are_reaped() {
    let mut ctx = open_ctx();
    for _ in 0..1000 {
        let buf = ctx
            .create_buffer(BufferDesc {
                label: ResourceLabel::parse("spirula:gpu:buffer:reap").unwrap(),
                size: 4,
                usage: BufferUsage::COPY_SRC_DST,
            })
            .unwrap();
        ctx.upload_buffer(&buf, 0, &[1, 2, 3, 4]).unwrap();
        let sub = ctx.submit().unwrap();
        ctx.wait(sub, None).unwrap();
        // Repeat wait: token was reaped → unknown submission.
        let err = ctx.wait(sub, None).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
        drop(buf);
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    assert_eq!(
        ctx.retained_submission_count(),
        0,
        "completed submission metadata must be reaped"
    );
}
