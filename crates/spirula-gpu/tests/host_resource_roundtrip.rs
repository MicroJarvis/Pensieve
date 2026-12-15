//! Host headless buffer + non-256-aligned-width texture round-trip (P2-F03).

use spirula_core::ErrorCode;
use spirula_gpu::{
    BufferDesc, BufferUsage, CapabilityRequest, ContextStatus, GpuContext, LostSource,
    OpenFailureStage, ResourceLabel, Texture2dDesc, TextureFormat, TextureUsage, WGPU_VERSION,
    rgba8_bytes_per_row,
};
use std::time::{Duration, Instant};

#[test]
fn host_buffer_and_texture_roundtrip_or_precise_unavailable() {
    let request = CapabilityRequest::diagnose_default();
    match GpuContext::open(&request) {
        Ok(mut ctx) => {
            let t0 = Instant::now();
            let buf = ctx
                .create_buffer(BufferDesc {
                    label: ResourceLabel::parse("spirula:gpu:buffer:host-rt").unwrap(),
                    size: 64,
                    usage: BufferUsage::COPY_SRC_DST,
                })
                .expect("create buffer");
            let pattern: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
            ctx.upload_buffer(&buf, 0, &pattern).unwrap();
            let sub = ctx.submit().unwrap();
            ctx.wait(sub, Some(Duration::from_secs(5))).unwrap();
            let ticket = ctx.readback_buffer(&buf, 0, 64).unwrap();
            let sub2 = ctx.submit().unwrap();
            ctx.wait(sub2, Some(Duration::from_secs(5))).unwrap();
            let out = ctx.map_readback(&ticket).unwrap();
            assert_eq!(out, pattern);
            let upload_ns = t0.elapsed().as_nanos();

            assert_ne!(rgba8_bytes_per_row(3).unwrap() % 256, 1); // pitch aligned
            assert_eq!(3 * 4, 12);
            assert_eq!(rgba8_bytes_per_row(3).unwrap(), 256);
            let tex = ctx
                .create_texture_2d(Texture2dDesc {
                    label: ResourceLabel::parse("spirula:gpu:texture:host-rt").unwrap(),
                    width: 3,
                    height: 2,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::COPY_SRC_DST,
                })
                .unwrap();
            let pixels: Vec<u8> = (0..24).collect();
            ctx.upload_texture_rgba8(&tex, &pixels).unwrap();
            let s = ctx.submit().unwrap();
            ctx.wait(s, Some(Duration::from_secs(5))).unwrap();
            let ticket = ctx.readback_texture_rgba8(&tex).unwrap();
            let s2 = ctx.submit().unwrap();
            ctx.wait(s2, Some(Duration::from_secs(5))).unwrap();
            let out = ctx.map_readback(&ticket).unwrap();
            assert_eq!(out, pixels);

            let acc = ctx.resource_accounting();
            eprintln!(
                "host_resource wgpu={} backend={:?} accounted current={} peak={} source={} upload_wait_ns≈{}",
                WGPU_VERSION,
                ctx.report().map(|r| r.backend),
                acc.current_bytes,
                acc.peak_bytes,
                acc.source,
                upload_ns
            );
            drop(buf);
            drop(tex);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);

            // Host: illegal 2D size must be typed error (not wgpu panic/exit 101).
            let max_dim = ctx
                .report()
                .expect("live report")
                .device_limits
                .max_texture_dimension_2d;
            let over = max_dim.saturating_add(1).max(1_000_000);
            let Err(err) = ctx.create_texture_2d(Texture2dDesc {
                label: ResourceLabel::parse("spirula:gpu:texture:oversize").unwrap(),
                width: over,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_SRC_DST,
            }) else {
                panic!("expected oversize texture to fail on host");
            };
            assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
            assert!(
                err.message().contains("max_texture_dimension_2d"),
                "msg={}",
                err.message()
            );
            assert_eq!(ctx.resource_accounting().current_bytes, 0);

            // Misaligned copy params → typed error (no wgpu panic).
            let buf2 = ctx
                .create_buffer(BufferDesc {
                    label: ResourceLabel::parse("spirula:gpu:buffer:host-align").unwrap(),
                    size: 16,
                    usage: BufferUsage::COPY_SRC_DST,
                })
                .unwrap();
            let before = ctx.resource_accounting().current_bytes;
            assert_eq!(
                ctx.upload_buffer(&buf2, 1, &[1, 2, 3, 4])
                    .unwrap_err()
                    .code(),
                ErrorCode::ValueOutOfRange
            );
            assert_eq!(
                ctx.upload_buffer(&buf2, 0, &[1, 2, 3]).unwrap_err().code(),
                ErrorCode::ValueOutOfRange
            );
            assert_eq!(
                ctx.readback_buffer(&buf2, 1, 4).unwrap_err().code(),
                ErrorCode::ValueOutOfRange
            );
            assert_eq!(
                ctx.readback_buffer(&buf2, 0, 3).unwrap_err().code(),
                ErrorCode::ValueOutOfRange
            );
            assert_eq!(ctx.resource_accounting().current_bytes, before);
            drop(buf2);

            ctx.close();
        }
        Err(failure) => {
            eprintln!(
                "host_resource_unavailable stage={:?} code={} message={}",
                failure.stage,
                failure.error.code().as_str(),
                failure.error.message()
            );
            assert!(matches!(
                failure.stage,
                OpenFailureStage::EnumerateEmpty
                    | OpenFailureStage::Select
                    | OpenFailureStage::DeviceCreate
            ));
            match failure.stage {
                OpenFailureStage::DeviceCreate => {
                    assert_eq!(failure.error.code().as_str(), "SP-GPU-004");
                }
                _ => assert_eq!(failure.error.code().as_str(), "SP-GPU-001"),
            }
        }
    }
}

#[test]
fn host_texture_staging_respects_max_buffer_size_or_unavailable() {
    let mut req = CapabilityRequest::diagnose_default();
    req.optional_desired_limits.max_buffer_size = Some(128);
    match GpuContext::open(&req) {
        Ok(mut ctx) => {
            assert_eq!(ctx.report().unwrap().device_limits.max_buffer_size, 128);
            let tex = ctx
                .create_texture_2d(Texture2dDesc {
                    label: ResourceLabel::parse("spirula:gpu:texture:staging-limit").unwrap(),
                    width: 1,
                    height: 1,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::COPY_SRC_DST,
                })
                .expect("1x1 texture is valid under max_buffer_size=128");
            let before = ctx.resource_accounting().current_bytes;
            let err = ctx
                .upload_texture_rgba8(&tex, &[1, 2, 3, 4])
                .expect_err("padded staging 256 must not reach wgpu");
            assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
            assert!(err.message().contains("max_buffer_size"));
            assert_eq!(ctx.resource_accounting().current_bytes, before);
            drop(tex);
            ctx.close();
        }
        Err(failure) => {
            eprintln!(
                "host_texture_staging_limit_unavailable stage={:?} {}",
                failure.stage,
                failure.error.message()
            );
        }
    }
}

#[test]
fn host_map_deadline_cancel_unmap_then_retry_or_unavailable() {
    let request = CapabilityRequest::diagnose_default();
    match GpuContext::open(&request) {
        Ok(mut ctx) => {
            let buf = ctx
                .create_buffer(BufferDesc {
                    label: ResourceLabel::parse("spirula:gpu:buffer:map-deadline").unwrap(),
                    size: 4,
                    usage: BufferUsage::COPY_SRC_DST,
                })
                .unwrap();
            ctx.upload_buffer(&buf, 0, &[1, 2, 3, 4]).unwrap();
            let s = ctx.submit().unwrap();
            ctx.wait(s, Some(Duration::from_secs(5))).unwrap();
            let ticket = ctx.readback_buffer(&buf, 0, 4).unwrap();
            let s2 = ctx.submit().unwrap();
            ctx.wait(s2, Some(Duration::from_secs(5))).unwrap();
            let before = ctx.resource_accounting().current_bytes;

            // Inject after map_async: unmap cancel, no callback drain hang.
            ctx.inject_next_map_deadline();
            let err = ctx.map_readback(&ticket).unwrap_err();
            assert_eq!(err.code(), ErrorCode::SubmitFailed);
            assert_eq!(ctx.resource_accounting().current_bytes, before);
            assert!(
                err.message().contains("cancelled") || err.message().contains("timed out"),
                "msg={}",
                err.message()
            );

            let out = ctx.map_readback(&ticket).unwrap();
            assert_eq!(out, [1, 2, 3, 4]);
            drop(ticket);
            drop(buf);
            assert_eq!(ctx.resource_accounting().current_bytes, 0);
            ctx.close();
        }
        Err(failure) => {
            eprintln!(
                "host_map_deadline_unavailable stage={:?} {}",
                failure.stage,
                failure.error.message()
            );
        }
    }
}

#[test]
fn host_training_reuses_transfer_only_after_wait_unmap_or_abandon() {
    let request = CapabilityRequest::diagnose_default();
    let Ok(mut ctx) = GpuContext::open(&request) else {
        assert!(
            std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none(),
            "host GPU required"
        );
        return;
    };
    ctx.with_training_buffer_reuse(256, |ctx| {
        let desc = || BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:training-transfer").unwrap(),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        };
        let buffer = ctx.create_training_buffer(desc())?;
        ctx.upload_buffer(&buffer, 0, &[5; 16])?;
        let first = ctx.readback_buffer(&buffer, 0, 16)?;
        let submission = ctx.submit()?;
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 0);
        ctx.wait(submission, None)?;
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 16);
        ctx.inject_next_map_deadline();
        assert!(ctx.map_readback(&first).is_err());
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 16);
        let second = ctx.readback_buffer(&buffer, 0, 16)?;
        assert_ne!(first.staging_id(), second.staging_id());
        assert_eq!(ctx.resource_accounting().allocated_bytes, 64);
        let submission = ctx.submit()?;
        drop(second);
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 16);
        ctx.wait(submission, None)?;
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 32);
        assert_eq!(ctx.map_readback(&first)?, [5; 16]);
        assert_eq!(ctx.resource_accounting().idle_training_bytes, 48);
        drop(buffer);

        let reused = ctx.create_training_buffer(desc())?;
        let cleared = ctx.readback_buffer(&reused, 0, 16)?;
        let submission = ctx.submit()?;
        ctx.wait(submission, None)?;
        assert_eq!(ctx.map_readback(&cleared)?, [0; 16]);
        ctx.upload_buffer(&reused, 0, &[8; 16])?;
        let ticket = ctx.readback_buffer(&reused, 0, 16)?;
        let submission = ctx.submit()?;
        ctx.wait(submission, None)?;
        assert_eq!(ctx.map_readback(&ticket)?, [8; 16]);
        assert_eq!(ctx.resource_accounting().allocated_bytes, 64);
        Ok(())
    })
    .unwrap();
    assert_eq!(ctx.resource_accounting().active_bytes(), 0);
    assert_eq!(ctx.resource_accounting().idle_training_bytes, 64);
    ctx.trim_training_buffers();
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
}

#[test]
fn host_recycled_lease_clears_once_before_all_references_and_preserves_later_writes() {
    let Ok(mut ctx) = GpuContext::open(&CapabilityRequest::diagnose_default()) else {
        assert!(std::env::var_os("SPIRULA_REQUIRE_RENDER_GPU").is_none());
        return;
    };
    ctx.with_training_buffer_reuse(512, |ctx| {
        let desc = || BufferDesc {
            label: ResourceLabel::parse("spirula:gpu:buffer:reused-input").unwrap(),
            size: 16,
            usage: BufferUsage::STORAGE_COPY,
        };
        let first = ctx.create_training_buffer(desc())?;
        ctx.upload_buffer(&first, 0, &[9; 16])?;
        drop(first);
        assert_eq!(ctx.training_bytes_after_pending_wait(), 0);
        let submission = ctx.submit()?;
        assert_eq!(ctx.training_bytes_after_pending_wait(), 32);
        ctx.wait(submission, None)?;
        for value in [3, 7] {
            let lease = ctx.create_training_buffer(desc())?;
            ctx.start_stage_timing()?;
            let before = ctx.readback_buffer(&lease, 0, 16)?;
            ctx.upload_buffer(&lease, 4, &[value; 4])?;
            let after = ctx.readback_buffer(&lease, 0, 16)?;
            assert_eq!(ctx.training_bytes_after_pending_wait(), 48);
            ctx.inject_next_submit_error();
            assert_eq!(ctx.submit().unwrap_err().code(), ErrorCode::SubmitFailed);
            let submission = ctx.submit()?;
            ctx.wait(submission, None)?;
            assert_eq!(ctx.map_readback(&before)?, [0; 16]);
            let mut expected = [0; 16];
            expected[4..8].fill(value);
            assert_eq!(ctx.map_readback(&after)?, expected);
            let later = ctx.readback_buffer(&lease, 0, 16)?;
            let submission = ctx.submit()?;
            ctx.wait(submission, None)?;
            assert_eq!(ctx.map_readback(&later)?, expected);
            let report = ctx.finish_stage_timing()?;
            assert_eq!(report.work_counts["training_clear_calls"], 1);
            assert_eq!(report.work_counts["training_clear_bytes"], 16);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn host_wait_observes_loss_delivered_during_poll_or_unavailable() {
    let request = CapabilityRequest::diagnose_default();
    match GpuContext::open(&request) {
        Ok(mut ctx) => {
            let buf = ctx
                .create_buffer(BufferDesc {
                    label: ResourceLabel::parse("spirula:gpu:buffer:loss-wait").unwrap(),
                    size: 64,
                    usage: BufferUsage::COPY_SRC_DST,
                })
                .unwrap();
            ctx.upload_buffer(&buf, 0, &[1u8; 64]).unwrap();
            let sub = ctx.submit().unwrap();
            ctx.destroy_host_device_without_poll();
            let result = ctx.wait(sub, None);
            let status = ctx.status();
            let notices = ctx.take_lost_notices();
            eprintln!(
                "host_wait_loss result={:?} status={status:?} notices={}",
                result.as_ref().map_err(|e| e.code().as_str()),
                notices.len()
            );
            assert!(
                result.is_err(),
                "wait must not Ok when its poll delivered device loss"
            );
            assert_eq!(result.unwrap_err().code(), ErrorCode::DeviceLost);
            assert_eq!(status, ContextStatus::Lost);
            assert_eq!(notices.len(), 1);
            assert_eq!(notices[0].source, LostSource::HostCallback);
            drop(buf);
        }
        Err(failure) => {
            eprintln!(
                "host_wait_loss_unavailable stage={:?} {}",
                failure.stage,
                failure.error.message()
            );
        }
    }
}
