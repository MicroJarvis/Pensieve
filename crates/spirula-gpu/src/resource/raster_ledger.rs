//! Numeric evidence only. Every call is made through an existing ledger guard.
use super::*;
use crate::diagnostics::raster_window::{event, member};

impl ResourceLedger {
    pub(super) fn raster_member(&self) -> bool {
        member(
            self.raster_origin,
            self.context_id.get(),
            self.generation.get(),
        )
    }

    pub(super) fn record_locked(&self, phase: u64, ticket: u64) {
        if !self.raster_member() {
            return;
        }
        let seq = u64::from(event(
            510,
            &[
                phase,
                ticket,
                self.raster_origin,
                self.context_id.get(),
                self.generation.get(),
                self.invalidated as u64,
                self.tracker.current_bytes(),
                self.budget_limit.unwrap_or(u64::MAX),
                self.idle_training_bytes,
                self.tracker.peak_bytes(),
                self.pending_commands.len() as u64,
                self.pending_commands.capacity() as u64,
            ],
        ));
        if seq == 0 {
            return;
        }
        event(
            511,
            &[
                seq,
                self.submissions.len() as u64,
                self.buffers.len() as u64,
                self.textures.len() as u64,
                self.stagings.len() as u64,
                self.idle_training.len() as u64,
                self.submissions.capacity() as u64,
                self.buffers.capacity() as u64,
                self.textures.capacity() as u64,
                self.stagings.capacity() as u64,
                self.idle_training.capacity() as u64,
            ],
        );
        for (id, submission) in &self.submissions {
            event(
                512,
                &[
                    seq,
                    *id,
                    submission.completed as u64,
                    submission.scope_failure.is_some() as u64,
                ],
            );
            members(
                seq,
                *id,
                &submission.staging_ids,
                &submission.buffer_ids,
                &submission.texture_ids,
            );
        }
        members(
            seq,
            0,
            &self.pending_staging,
            &self.pending_buffers,
            &self.pending_textures,
        );
        for (id, buffer) in &self.buffers {
            event(
                515,
                &[
                    seq,
                    *id,
                    buffer.accounted,
                    buffer.handle_refs.into(),
                    buffer.pending_hold.into(),
                    buffer.inflight.into(),
                    buffer.destroy_pending as u64,
                    buffer.size,
                    buffer.needs_clear as u64,
                ],
            );
        }
        for (id, texture) in &self.textures {
            event(
                516,
                &[
                    seq,
                    *id,
                    texture.accounted,
                    texture.handle_refs.into(),
                    texture.pending_hold.into(),
                    texture.inflight.into(),
                    texture.destroy_pending as u64,
                ],
            );
        }
        for (id, staging) in &self.stagings {
            let (target, object) = match staging.pending_hold_on {
                Some(PendingHoldTarget::Buffer(id)) => (1, id),
                Some(PendingHoldTarget::Texture(id)) => (2, id),
                None => (0, 0),
            };
            event(
                517,
                &[
                    seq,
                    *id,
                    staging.accounted,
                    matches!(staging.kind, StagingKind::Readback { .. }) as u64,
                    staging.mapped_ready as u64,
                    staging.abandon_when_complete as u64,
                    staging.reusable as u64,
                    target,
                    object,
                ],
            );
        }
        for (slot, idle) in self.idle_training.iter().enumerate() {
            event(518, &[seq, slot as u64, idle.capacity]);
        }
        event(519, &[seq]);
    }
}

fn members(seq: u64, ticket: u64, staging: &Vec<u64>, buffers: &Vec<u64>, textures: &Vec<u64>) {
    event(
        513,
        &[
            seq,
            ticket,
            staging.len() as u64,
            buffers.len() as u64,
            textures.len() as u64,
            staging.capacity() as u64,
            buffers.capacity() as u64,
            textures.capacity() as u64,
        ],
    );
    for (kind, ids) in [staging, buffers, textures].into_iter().enumerate() {
        for id in ids {
            event(514, &[seq, ticket, kind as u64, *id]);
        }
    }
}

#[cfg(test)]
#[path = "../../../../tools/c16-02/capacity.rs"]
mod capacity;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AdapterCapabilities, AdapterClass, AdapterIdentity, AdapterLimits, BackendKind,
        CapabilityRequest, FeatureBits, FieldAvailability,
    };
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

    use super::capacity::measure;

    #[test]
    fn physical_capacity_contract() {
        use crate::{CapabilityId, LostNotice};
        measure::<[u8; 32]>("live", 512);
        measure::<u8>("pool", 65536);
        measure::<u64>("event", 16);
        measure::<u64>("probes", 12);
        measure::<u64>("scalar", 32);
        let mut slots = Vec::<std::mem::MaybeUninit<PendingGpuCommand>>::new();
        let mut peak = 0;
        for _ in 0..32 {
            let old = slots.capacity();
            slots.try_reserve(1).unwrap();
            slots.push(std::mem::MaybeUninit::uninit());
            if old != slots.capacity() {
                peak = peak.max(old.checked_add(slots.capacity()).unwrap());
            }
        }
        measure::<PendingGpuCommand>("pressure_slots", peak);
        // Arc's two counts followed by the sole AtomicU8 of TokenState.
        measure::<[usize; 3]>("token_inner", 1);
        measure::<u8>("streams", 262144);
        measure::<u64>("hash_input", 32);
        let diagnostic =
            "submission wait timed out (caller deadline; in-flight staging retained)".to_owned();
        measure::<u8>("diagnostic_input", diagnostic.capacity());
        let fault = "RefCell already borrowed".to_owned();
        measure::<u8>("nested_text", fault.capacity());
        measure::<u8>("hook", 1024);
        measure::<u8>("run_strings", "status-first".len());
        let request = CapabilityRequest::diagnose_default();
        measure::<CapabilityRequest>("capability", 1);
        measure::<CapabilityId>("required", request.required_features.capacity());
        measure::<CapabilityId>("features", request.optional_features.capacity());
        let adapter = sample_adapter();
        measure::<AdapterCapabilities>("adapter", 1);
        let candidates = [adapter];
        let eligible: Vec<_> = candidates
            .iter()
            .filter(|candidate| crate::is_eligible(candidate, &request))
            .collect();
        measure::<&AdapterCapabilities>("eligible", eligible.capacity());
        let mut ctx = open_ctx();
        assert!(!ctx.backend_is_host());
        measure::<crate::PipelineKey>(
            "pipeline_entries",
            ctx.pipeline_cache_stats().entries as usize,
        );
        let id = &ctx.report().unwrap().adapter.identity;
        measure::<u8>("name", id.name.capacity());
        measure::<u8>("driver", id.driver.capacity());
        measure::<u8>("driver_info", id.driver_info.capacity());
        measure::<GpuContext>("context", 1);
        measure::<Mutex<ResourceLedger>>("ledger", 1);
        measure::<Mutex<crate::pipeline::PipelineCache>>("cache", 1);
        measure::<usize>("arc_headers", 2);
        measure::<usize>("handle_headers", 2);
        measure::<BufferInner>("buffer_inner", 1);
        measure::<ReadbackTicketInner>("ticket_inner", 1);
        measure::<ResourceAccountingSnapshot>("account", 1);
        measure::<SubmissionHandle>("handles", 1);
        measure::<DomainError>("error", 1);
        // The core API exposes a slice. Reproduce insert_context's exact
        // Vec::new / push sequence, including the five-field budget error.
        let mut pairs = Vec::new();
        for key in [
            ContextKey::Field,
            ContextKey::Expected,
            ContextKey::Actual,
            ContextKey::Command,
            ContextKey::Resource,
        ] {
            let old = pairs.capacity();
            pairs.push((key, String::new()));
            if old != pairs.capacity() {
                assert!(old + pairs.capacity() <= 12);
            }
        }
        measure::<(ContextKey, String)>("error_pairs", pairs.capacity());
        measure::<u8>("hash_ctrl", 4 + 16 + 7);
        let parts: Vec<_> = "spirula:gpu:buffer:short-owner".split(':').collect();
        measure::<&str>("label_parts", parts.capacity());
        let label = ResourceLabel::parse("spirula:gpu:buffer:short-owner").unwrap();
        measure::<u8>("label", label.0.capacity());
        ctx.set_resource_budget(Some(48));
        let buffer = ctx
            .create_buffer(BufferDesc {
                label,
                size: 16,
                usage: BufferUsage::COPY_SRC_DST,
            })
            .unwrap();
        ctx.upload_buffer(&buffer, 0, &[118; 16]).unwrap();
        let ticket = ctx.readback_buffer(&buffer, 0, 16).unwrap();
        let ledger = ctx.ledger_arc();
        {
            let lock = ledger.lock().unwrap();
            measure::<PendingGpuCommand>("commands", lock.pending_commands.capacity());
            measure::<IdleTrainingBuffer>("idle", lock.idle_training.capacity());
            for ids in [
                &lock.pending_staging,
                &lock.pending_buffers,
                &lock.pending_textures,
            ] {
                measure::<u64>("pending_ids", ids.capacity());
            }
            for entry in lock
                .buffers
                .values()
                .filter_map(|b| b.gpu.as_ref())
                .chain(lock.stagings.values().filter_map(|st| st.gpu.as_ref()))
            {
                let GpuBuffer::Synthetic(bytes) = entry else {
                    panic!("unexpected backend")
                };
                measure::<u8>("synthetic_bytes", bytes.capacity());
            }
        }
        let rejected = ctx
            .create_buffer(BufferDesc {
                label: ResourceLabel::parse("spirula:gpu:buffer:short-owner").unwrap(),
                size: 16,
                usage: BufferUsage::COPY_SRC_DST,
            })
            .err()
            .expect("live staging budget");
        assert_eq!(rejected.context().len(), pairs.len());
        assert!(
            rejected
                .context()
                .iter()
                .zip(&pairs)
                .all(|(a, b)| a.0 == b.0)
        );
        measure::<u8>(
            "error_value",
            rejected
                .context()
                .iter()
                .map(|(_, s)| s.capacity())
                .max()
                .unwrap(),
        );
        let first = ctx.submit().unwrap();
        let second = ctx.submit().unwrap();
        {
            let lock = ledger.lock().unwrap();
            // With this pinned std hashbrown implementation the first allocation
            // for these entries has four buckets. No deletion before this probe.
            let buckets = |usable| match usable {
                0 => 0,
                3 => 4,
                _ => panic!("unsealed map capacity {usable}"),
            };
            measure::<(u64, SubmissionEntry)>("submissions", buckets(lock.submissions.capacity()));
            measure::<(u64, BufferEntry)>("buffers", buckets(lock.buffers.capacity()));
            measure::<(u64, TextureEntry)>("textures", buckets(lock.textures.capacity()));
            measure::<(u64, StagingEntry)>("stagings", buckets(lock.stagings.capacity()));
            for submit in lock.submissions.values() {
                for ids in [&submit.staging_ids, &submit.buffer_ids, &submit.texture_ids] {
                    measure::<u64>("submitted_ids", ids.capacity());
                    let reclaim: Vec<u64> = ids.clone().into_iter().filter(|_| false).collect();
                    measure::<u64>("reclaim", reclaim.capacity());
                }
            }
        }
        ctx.inject_next_wait_timeout();
        let error = ctx.wait(first, Some(Duration::ZERO)).unwrap_err();
        measure::<u8>("error_message", error.message().len());
        for (_, value) in error.context() {
            measure::<u8>("error_value", value.capacity());
        }
        ctx.wait(first, Some(Duration::ZERO)).unwrap();
        ctx.wait(second, Some(Duration::ZERO)).unwrap();
        let mapped = ctx.map_readback(&ticket).unwrap();
        measure::<u8>("synthetic_bytes", mapped.capacity());
        drop(buffer);
        ctx.inject_lost("synthetic owner deadline");
        let notices = ctx.take_lost_notices();
        measure::<LostNotice>("notices", notices.capacity());
        measure::<u8>("reason", notices[0].reason.capacity());
        let events = ctx.poll_diagnostics(0);
        for event in &events {
            measure::<u8>(
                "diag_label",
                event.label.as_ref().map_or(0, String::capacity),
            );
            measure::<u8>("diag_code", event.code.as_ref().map_or(0, String::capacity));
            measure::<u8>("diag_message", event.message.capacity());
        }
    }

    #[test]
    fn rejects_foreign_ledger_and_restored_swap() {
        use crate::diagnostics::with_raster_window;
        let _serial = crate::diagnostics::raster_window::TEST_STORE
            .lock()
            .unwrap();
        let mut ctx = open_ctx();
        let mut words = vec![0u64; 62976];
        words[..4].copy_from_slice(&[0x33565352, 3, 1, 62976]);
        words[16] = 1;
        words[17] = 97;
        let (result, _, flags) = with_raster_window(&mut ctx, &mut words, |ctx, mark| {
            mark(1);
            let other = open_ctx();
            ctx.resource_accounting();
            other.resource_accounting();
            let replacement = Arc::new(Mutex::new(ResourceLedger::new(ctx.id(), ctx.generation())));
            let original = std::mem::replace(&mut ctx.resource_ledger, replacement);
            ctx.resource_accounting();
            ctx.resource_ledger = original;
            ctx.resource_accounting();
            Ok(())
        })
        .unwrap();
        result.unwrap();
        assert_eq!(flags, 2);
        let ids: Vec<_> = words[32784..59920]
            .chunks_exact(16)
            .filter(|r| r[3] as u16 == 510)
            .map(|r| (r[6], r[7], r[8]))
            .collect();
        assert_eq!(ids, [(words[4], ctx.id().get(), 1); 2]);
        assert_eq!(event(510, &[99]), 0);
        println!("foreign_refused=1 same_identity_swap_refused=1 revoked=1");
    }

    #[test]
    fn reentry_refuses_before_driver() {
        use crate::diagnostics::with_raster_window;
        let _serial = crate::diagnostics::raster_window::TEST_STORE
            .lock()
            .unwrap();
        fn input() -> Vec<u64> {
            let mut words = vec![0; 62976];
            words[..4].copy_from_slice(&[0x33565352, 3, 1, 62976]);
            words[16] = 1;
            words[17] = 97;
            words
        }
        let mut ctx = open_ctx();
        let mut outer = input();
        let (result, _, flags) = with_raster_window(&mut ctx, &mut outer, |ctx, mark| {
            mark(1);
            let mut nested = input();
            let before = nested[15];
            let result = with_raster_window(ctx, &mut nested, |_, _| panic!("nested driver"));
            assert!(matches!(result, Err(2)));
            assert_eq!(nested[15], before);
            Ok(())
        })
        .unwrap();
        result.unwrap();
        assert_eq!(flags, 0);
        assert_eq!(outer[4], outer[15]);
        assert_ne!(outer[15], 0);
        assert_eq!(event(90, &[]), 0);
        println!("reentry=refused revoked=1 original_tail={}", outer[15]);
    }

    #[test]
    fn false_empty_and_wrong_generation() {
        let mut ctx = open_ctx();
        ctx.set_resource_budget(Some(48));
        let ticket = ctx.submit().unwrap();
        let original = ctx.ledger_arc();
        let before = original
            .lock()
            .unwrap()
            .submissions
            .keys()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(before, [ticket.id()]);
        let wrong = [ticket.id() + 1];
        assert_eq!(before.len(), wrong.len());
        assert_ne!(before, wrong);
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lock = original.lock().unwrap();
            panic!("synthetic lock poison");
        }));
        assert!(failure.is_err());
        let actual_wait = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.wait(ticket, Some(Duration::ZERO));
        }));
        assert!(actual_wait.is_err());
        drop(actual_wait);
        ctx.inject_lost("poisoned original ledger");
        assert_eq!(ctx.status(), ContextStatus::Lost);
        assert_eq!(ctx.retained_submission_count(), 0);
        assert_eq!(ctx.resource_accounting().budget_limit, None);
        assert!(!ctx.raster_window_idle());
        {
            let ledger = original.lock().err().unwrap().into_inner();
            assert!(!ledger.invalidated);
            assert!(ledger.submissions.contains_key(&ticket.id()));
            println!(
                "poison lock=failed public=0 retained={} invalidated={} ticket={}",
                ledger.submissions.len(),
                ledger.invalidated,
                ticket.id()
            );
        }
        // Only in this isolated negative control, after checking the poison lie.
        original.clear_poison();
        ctx.close();
        assert!(original.lock().unwrap().invalidated);
        assert!(original.lock().unwrap().submissions.is_empty());
        let mut ctx = open_ctx();
        let old = ctx.submit().unwrap();
        let old_ledger = ctx.ledger_arc();
        ctx.inject_lost("invalidate");
        assert!(old_ledger.lock().unwrap().invalidated);
        assert!(old_ledger.lock().unwrap().submissions.is_empty());
        ctx.reopen_synthetic(
            &CapabilityRequest::diagnose_default(),
            sample_adapter(),
            false,
        )
        .unwrap();
        let live = ctx.submit().unwrap();
        assert!(!Arc::ptr_eq(&old_ledger, &ctx.ledger_arc()));
        let stale = SubmissionHandle {
            id: live.id(),
            ..old
        };
        assert!(ctx.wait(stale, Some(Duration::ZERO)).is_err());
        assert!(
            ctx.ledger_arc()
                .lock()
                .unwrap()
                .submissions
                .contains_key(&live.id())
        );
        ctx.wait(live, Some(Duration::ZERO)).unwrap();
        println!("stale={stale:?} live={live:?} wrong_set={wrong:?} isolated=1");
        ctx.inject_next_submit_error();
        assert!(ctx.submit().is_err());
        assert!(ctx.raster_window_idle());
        println!(
            "pre_submit_failure no_ticket=1 ledger={} command={} staging={} buffer={} texture={} submission={} diagnostic={}",
            size_of::<ResourceLedger>(),
            size_of::<PendingGpuCommand>(),
            size_of::<StagingEntry>(),
            size_of::<BufferEntry>(),
            size_of::<TextureEntry>(),
            size_of::<SubmissionEntry>(),
            size_of::<crate::GpuDiagnosticEvent>()
        );
    }
}
