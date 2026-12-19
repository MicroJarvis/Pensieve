//! Bounded synthetic CPU verification. Run under tools/c16-02/launch.py.
use super::*;
use crate::{
    ColorSpace, CpuTrainingForward, RenderPrimitive, RenderThresholds, TrainingForwardOptions,
};
use spirula_core::{
    CameraPose, CancelReason, GaussianSplat, OpenCvDistortion, PinholeCamera, Quat, SplatSet, Vec3,
};
use spirula_gpu::{CapabilityRequest, diagnostics::with_raster_window};
use std::cell::{Cell, RefCell};
#[path = "../../../../tools/c16-02/capacity.rs"]
mod capacity;
mod transport;
use transport::{checkpoint, emit, report, witness};

const WORDS: usize = 62976;
const START: usize = 16 + 8 * 4096;
thread_local! {
    static STREAM_FAILURE: Cell<Option<(&'static str, std::io::ErrorKind)>> = const { Cell::new(None) };
    static HANDOFF: Cell<bool> = const { Cell::new(false) };
    static ROWS: RefCell<[[u8; 128]; 8]> = const { RefCell::new([[0; 128]; 8]) };
    static EXPORT: RefCell<[[u8; 128]; 8]> = const { RefCell::new([[0; 128]; 8]) };
}
struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        STREAM_FAILURE.set(None);
        HANDOFF.set(false);
        ROWS.with(|v| v.borrow_mut().fill([0; 128]));
        EXPORT.with(|v| v.borrow_mut().fill([0; 128]));
    }
}
fn request(width: u32, height: u32, n: usize) -> RenderRequest {
    let camera = PinholeCamera::try_new(
        width,
        height,
        16.0,
        16.0,
        f64::from(width) * 0.5,
        f64::from(height) * 0.5,
        OpenCvDistortion::try_new(0.0, 0.0, 0.0, 0.0).unwrap(),
        CameraPose::identity(),
    )
    .unwrap();
    let splats: Vec<_> = (0..n)
        .map(|i| {
            GaussianSplat::try_new(
                Vec3::new(0.0, 0.0, -2.0 - i as f64 * 0.001),
                Quat::identity(),
                Vec3::repeat(0.0),
                -3.0,
                Vec3::repeat(0.1),
            )
            .unwrap()
        })
        .collect();
    if n == 1 {
        capacity::measure::<GaussianSplat>("splat", splats.capacity());
    }
    RenderRequest::try_new(
        camera,
        SplatSet::try_from_splats(splats).unwrap(),
        RenderPrimitive::Gaussian3d,
        ColorSpace::LinearRgb,
        0,
        RenderThresholds::default(),
    )
    .unwrap()
}

#[test]
fn short_cpu_admission() {
    let request = request(1, 1, 1);
    let mut options = TrainingForwardOptions::default();
    options.composite.tile.tile_size = 1;
    let state = CpuTrainingForward::run(&request, options).unwrap();
    use capacity::measure;
    measure::<sha2::Sha256>("hash_state", 1);
    measure::<RenderRequest>("caller", 1);
    measure::<TrainingForwardState>("state", 1);
    measure::<TrainingForwardOptions>("forward_options", 1);
    measure::<GpuRasterVjpOptions>("cancel_frame", 1);
    measure::<CancelToken>("cancel", 1);
    measure::<PixelGradient>("gradient", 1);
    measure::<u32>("visible", state.visible_to_full.capacity());
    measure::<u32>("inverse", state.full_to_visible.capacity());
    let bins = state.bins.as_ref().unwrap();
    measure::<Option<crate::ProjectedTileSplat>>("projected", bins.projected.capacity());
    measure::<crate::TileCoverage>("coverage", bins.coverage.capacity());
    measure::<u32>("offsets", bins.inclusive_offsets.capacity());
    measure::<crate::TilePair>("pairs", bins.pairs.capacity());
    let sorted = state.sorted.as_ref().unwrap();
    measure::<crate::SortedTilePair>("sorted", sorted.pairs.capacity());
    measure::<crate::TileRange>("ranges", sorted.tile_ranges.capacity());
    measure::<crate::PixelCoverage>("pixels", sorted.pixels.capacity());
    measure::<crate::CompositePixel>("image", state.image.pixels.capacity());
    let colors = collect_scene_sh0_colors(&request).unwrap();
    measure::<[f64; 3]>("colors", colors.capacity());
    let seen = vec![false; sorted.pairs.len()];
    measure::<bool>("seen", seen.capacity());
    measure::<crate::TileBins>("saved_bins", 1);
    measure::<crate::SortedRaster>("saved_sort", 1);
    measure::<crate::CompositeImage>("saved_image", 1);
    measure::<crate::ProjectedTileSplat>("projection_temp", 1);
    measure::<OwnerWait>("owner_wait", 1);
    measure::<FirstFailure>("first_failure", 1);
    measure::<Result<(), DomainError>>("result", 1);
    measure::<u64>("export", WORDS);
    measure::<[u8; 128]>("rows", 8);
    measure::<[u8; 128]>("export_rows", 8);
    measure::<u8>("mutex", size_of_val(&OUTPUT) - WORDS * 8);
    measure::<usize>("cursors", 7);
    measure::<&str>("static_payload", 1);
    measure::<String>("dynamic_payload", 1);
    measure::<std::io::Error>("transport_error", 1);
    transport::check_storage();
    let pairs = &state.bins.as_ref().unwrap().pairs;
    assert_eq!(pairs.len(), 1);
    let mut ctx = synthetic();
    let bounds = raster_byte_bounds(1, 1, 1, 1).unwrap();
    measure::<u8>("host_gate", usize::try_from(bounds.host_peak).unwrap());
    assert_eq!(
        (
            bounds.input,
            bounds.output,
            bounds.host_peak,
            bounds.gpu_peak
        ),
        (184, 128, 42767, 4720)
    );
    println!(
        "request={} forward={} gradient={} pair_size={} pair_cap={} context={} error={} input={} output={} host={} gpu={}",
        size_of_val(&request),
        size_of_val(&state),
        size_of::<PixelGradient>(),
        size_of_val(&pairs[0]),
        pairs.capacity(),
        size_of::<GpuContext>(),
        size_of::<DomainError>(),
        bounds.input,
        bounds.output,
        bounds.host_peak,
        bounds.gpu_peak
    );
    let counters = ctx.work_counters();
    for visits in 0..=2 {
        for host in 42766..=42768 {
            let config = GpuRasterVjpOptions {
                max_host_bytes: host,
                max_gpu_bytes: 4719,
                max_candidate_visits: visits,
            };
            let failure =
                GpuRasterVjp::run(&mut ctx, &request, &state, &[PixelGradient::ZERO], config)
                    .unwrap_err();
            let field = if visits == 0 {
                "candidate_visits"
            } else if host < 42767 {
                "host_bytes"
            } else {
                "gpu_context"
            };
            assert_eq!(failure.context_value(ContextKey::Field), Some(field));
            assert_eq!(
                failure.code(),
                if field == "gpu_context" {
                    ErrorCode::UnimplementedOption
                } else {
                    ErrorCode::ValueOutOfRange
                }
            );
            println!(
                "visits={visits} host={host} first={field} code={:?}",
                failure.code()
            );
        }
    }
    let cancel = CancelToken::new();
    cancel.request(CancelReason::User);
    let canceled = GpuRasterVjp::run_cancellable(
        &mut ctx,
        &request,
        &state,
        &[PixelGradient::ZERO],
        GpuRasterVjpOptions {
            max_host_bytes: 0,
            max_gpu_bytes: 0,
            max_candidate_visits: 0,
        },
        &cancel,
    )
    .unwrap_err();
    assert_eq!(canceled.code(), ErrorCode::Canceled);
    assert_eq!(ctx.work_counters(), counters);
    let mut account = ctx.resource_accounting();
    for operation in 4719..=4721 {
        for context in 4719..=4721 {
            account.budget_limit = Some(context);
            let result = check_gpu_budget(bounds.gpu_peak, 0, bounds.gpu_peak, operation, &account);
            assert_eq!(result.is_ok(), operation >= 4720 && context >= 4720);
            if let Err(error) = &result {
                assert_eq!(error.code(), ErrorCode::AllocationFailed);
                assert_eq!(error.context_value(ContextKey::Field), Some("gpu_bytes"));
            }
            println!(
                "operation={operation} context={context} pass={}",
                result.is_ok()
            );
        }
    }
    account.current_bytes = 32;
    account.idle_training_bytes = 16;
    for limit in 4735..=4737 {
        account.budget_limit = Some(limit);
        assert_eq!(
            check_gpu_budget(4720, 16, 4720, limit, &account).is_ok(),
            limit >= 4736
        );
        println!("retained=16 active=16 limit={limit} pass={}", limit >= 4736);
    }
    println!(
        "cancel_first=1 work_delta={:?}",
        ctx.work_counters().since(counters)
    );
}

// Claimed by the one lib-test driver before the verification scope starts.
static OUTPUT: std::sync::Mutex<[u64; WORDS]> = std::sync::Mutex::new([0; WORDS]);
fn dictionary(out: &mut [u64]) {
    out.fill(0);
    out[..4].copy_from_slice(&[0x33565352, 3, 2, WORDS as u64]);
    for (i, src) in [WGSL, GpuProjectionVjp::DEVICE_WGSL]
        .into_iter()
        .enumerate()
    {
        let base = 16 + 4096 * i;
        assert!(src.len() <= 4095 * 8);
        out[base] = src.len() as u64;
        for (j, b) in src.bytes().enumerate() {
            out[base + 1 + j / 8] |= u64::from(b) << ((j % 8) * 8);
        }
    }
}

// Exercise the actual G scope and original wait/reap paths with the CPU backend.
fn synthetic() -> GpuContext {
    use spirula_gpu::{
        AdapterCapabilities, AdapterClass, AdapterIdentity, AdapterLimits, BackendKind,
        FeatureBits, FieldAvailability,
    };
    fn adapter() -> AdapterCapabilities {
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
                max_compute_workgroup_storage_size: 16_384,
            },
        }
    }

    GpuContext::open_synthetic(&CapabilityRequest::diagnose_default(), adapter(), false).unwrap()
}

// A submission's owner fixes the deadline immediately before its first wait.
// The same handle and absolute deadline survive all retries and handoffs.
struct OwnerWait {
    ticket: spirula_gpu::SubmissionHandle,
    start: Instant,
    deadline: Instant,
}
impl OwnerWait {
    fn begin(
        ctx: &mut GpuContext,
        ticket: spirula_gpu::SubmissionHandle,
        budget: Duration,
    ) -> (Self, Result<(), DomainError>) {
        let start = Instant::now();
        let deadline = start.checked_add(budget).expect("bounded fixture deadline");
        let result = ctx.wait(ticket, Some(budget));
        transport::call(ticket.id(), start, deadline, start, &result);
        (
            Self {
                ticket,
                start,
                deadline,
            },
            result,
        )
    }
    fn retry(&self, ctx: &mut GpuContext) -> Result<(), DomainError> {
        let now = Instant::now();
        let left = self.deadline.saturating_duration_since(now);
        let result = ctx.wait(self.ticket, Some(left));
        transport::call(self.ticket.id(), self.start, self.deadline, now, &result);
        let elapsed = now.duration_since(self.start);
        let budget = self.deadline.duration_since(self.start);
        assert_eq!(left, budget.saturating_sub(elapsed));
        transport::retry(self.ticket.id(), budget, elapsed, left);
        // Losing a stream cannot unwind the owner while the ticket is live.
        report(format_args!(
            "retry id={} budget={} elapsed={} sent={}",
            self.ticket.id(),
            budget.as_nanos(),
            elapsed.as_nanos(),
            left.as_nanos()
        ));
        result
    }
}

fn rehearse(ctx: &mut GpuContext, mark: &mut dyn FnMut(u32)) -> Result<(), DomainError> {
    mark(1);
    ctx.set_resource_budget(Some(48));
    let first = ctx.submit()?;
    let second = ctx.submit()?;
    assert_ne!(first, second);
    ctx.inject_next_wait_timeout();
    let (a, first_result) = OwnerWait::begin(ctx, first, Duration::ZERO);
    assert_eq!(first_result.unwrap_err().code(), ErrorCode::SubmitFailed);
    assert_eq!(ctx.retained_submission_count(), 2);
    ctx.inject_next_wait_timeout();
    let (b, second_result) = OwnerWait::begin(ctx, second, Duration::from_secs(30));
    assert_eq!(second_result.unwrap_err().code(), ErrorCode::SubmitFailed);
    assert_eq!(ctx.retained_submission_count(), 2);
    ctx.inject_next_wait_timeout();
    assert_eq!(a.retry(ctx).unwrap_err().code(), ErrorCode::SubmitFailed);
    assert_eq!(ctx.retained_submission_count(), 2);
    a.retry(ctx)?;
    assert_eq!(ctx.retained_submission_count(), 1);
    b.retry(ctx)?;
    assert_eq!(ctx.resource_accounting().budget_limit, Some(48));
    assert_eq!(ctx.retained_submission_count(), 0);
    Ok(())
}

// Merge the seven independently bounded runs without a sort buffer.
fn records(words: &[u64]) -> impl Iterator<Item = &[u64]> {
    const LIMITS: [usize; 7] = [128, 128, 320, 160, 320, 512, 128];
    const TAIL: usize = 62480;
    assert_eq!(words[15], words[4]);
    assert_ne!(words[4], 0);
    assert_eq!(words[5], words[8..15].iter().sum::<u64>());
    assert!(words[16..START].iter().all(|&w| w == 0));
    assert_eq!(words[TAIL + 1..TAIL + 5], words[4..8]);
    assert!(words[TAIL] <= 256);
    let mut cursor = [0usize; 7];
    let mut end = [0usize; 7];
    let mut base = START;
    for (class, limit) in LIMITS.into_iter().enumerate() {
        let count = words[8 + class] as usize;
        assert!(count <= limit);
        cursor[class] = base;
        end[class] = base + count * 16;
        base += limit * 16;
        assert!(words[end[class]..base].iter().all(|&w| w == 0));
    }
    assert_eq!(base, 59920);
    let mut key = 0;
    (1..=words[5]).map(move |seq| {
        let class = (0..7)
            .find(|&i| cursor[i] < end[i] && words[cursor[i]] == seq)
            .unwrap();
        let row = &words[cursor[class]..cursor[class] + 16];
        cursor[class] += 16;
        assert_eq!(row[1], words[4]);
        assert_eq!(row[2] >> 32, seq);
        assert_eq!(row[3] & 0xffff0000, 0);
        let kind = row[3] as u16;
        assert_eq!(usize::from(kind / 100), class);
        let len = (row[3] >> 32) as usize;
        assert!(len.is_multiple_of(8) && len <= 96);
        assert!(row[4 + len / 8..].iter().all(|&w| w == 0));
        if matches!(kind, 404 | 410) {
            let offset = base + key * 8;
            assert_eq!(words[offset..offset + 2], [words[4], seq]);
            assert_eq!(words[offset + 2..offset + 4], words[START + 4..START + 6]);
            assert_eq!(words[offset + 6..offset + 8], [0, 0]);
            assert_eq!(words[offset + 4..offset + 6], [row[4], u64::from(kind)]);
            key += 1;
        }
        if seq == words[5] {
            assert_eq!(key as u64, words[TAIL]);
        }
        row
    })
}

fn events(words: &[u64]) -> impl Iterator<Item = &[u64]> {
    assert_eq!(words[6], 0);
    assert_eq!(words[7], 0);
    assert!(words[61968..62480].iter().all(|&v| v == 0));
    records(words)
}

// Use the fallible fixture sink even when both output descriptors fail.
macro_rules! record_line {
    ($($arg:tt)*) => { report(format_args!($($arg)*)) }
}

fn command_capacity<const N: usize>() {
    // MaybeUninit requests the actual element layout without a GPU object.
    #[repr(align(8))]
    struct Slot<const BYTES: usize> {
        _bytes: [u8; BYTES],
    }
    let mut slots = Vec::<std::mem::MaybeUninit<Slot<N>>>::new();
    assert_eq!(size_of::<Slot<N>>(), N);
    assert_eq!(align_of::<Slot<N>>(), 8);
    let mut peak = 0;
    for count in 1..=32 {
        let old = slots.capacity();
        slots.try_reserve(1).unwrap();
        slots.push(std::mem::MaybeUninit::uninit());
        let new = slots.capacity();
        if old != new {
            peak = peak.max(old + new);
            record_line!(
                "reserve count={count} old={old} new={new} overlap={} bytes={}",
                old + new,
                (old + new) * N
            );
        }
    }
    assert_eq!(N, 40, "unsealed command layout");
    assert!(peak <= 48);
    assert!(peak.checked_mul(N).is_some_and(|bytes| bytes <= 1920));
}

fn audit_layout(words: &[u64]) {
    let pick = |kind: u16| events(words).find(|row| row[3] as u16 == kind).unwrap();
    let abi = &pick(3)[4..8];
    assert_eq!(abi[..2], abi[2..]);
    assert_eq!(abi[1], 8);
    let ctrl = &pick(4)[4..7];
    let tail = &pick(5)[4..7];
    assert_eq!(tail[1..], [WORDS as u64; 2]);
    let fixed = ctrl.iter().sum::<u64>()
        + size_of::<Cell<Option<(&'static str, std::io::ErrorKind)>>>() as u64
        + size_of::<Cell<bool>>() as u64
        + 2 * (size_of::<RefCell<[[u8; 128]; 8]>>() - 1024) as u64;
    record_line!(
        "abi={abi:?} control={ctrl:?} fixed={fixed} stack_sample={} words={:?}",
        transport::stack_sample(tail[0]),
        &tail[1..]
    );
    assert!(fixed <= 16384);
    for row in events(words).filter(|row| row[3] as u16 == 304) {
        let [len, old, new, dual] = row[4..8] else {
            unreachable!()
        };
        assert!(len <= new && len <= 32 && dual <= 512);
        assert_eq!(dual, if new == old { new } else { old + new });
    }
}

// Keep the first transport failure in a fixed slot independent of either
// stream. Business errors remain owned by the caller until reclamation.
#[derive(Default)]
struct FirstFailure(Option<(&'static str, std::io::ErrorKind)>);
impl FirstFailure {
    fn observe(&mut self, phase: &'static str, result: std::io::Result<()>) {
        if let Err(error) = result {
            let first = *self.0.get_or_insert((phase, error.kind()));
            if STREAM_FAILURE.get().is_none() {
                STREAM_FAILURE.set(Some(first));
            }
        }
    }
}

fn cpu_buffer(ctx: &mut GpuContext) -> Result<BufferHandle, DomainError> {
    ctx.create_buffer(BufferDesc {
        label: ResourceLabel::parse("spirula:gpu:buffer:short-owner").unwrap(),
        size: 16,
        usage: BufferUsage::COPY_SRC_DST,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recovery {
    Ready,
    LateError,
    Expired,
}

fn exercise_owner(ctx: &mut GpuContext, case: Recovery) -> Result<(), DomainError> {
    use spirula_gpu::{ContextStatus, ScopeErrorInject};
    let mut failure = FirstFailure::default();
    ctx.set_resource_budget(Some(48));
    let owner = std::thread::current().id();
    let generation = ctx.generation();
    let encoding = Instant::now();
    let buffer = cpu_buffer(ctx)?;
    ctx.upload_buffer(&buffer, 0, &[0x76; 16])?;
    let ticket = ctx.readback_buffer(&buffer, 0, 16)?;
    if case == Recovery::LateError {
        ctx.inject_next_post_submit_scope_error(ScopeErrorInject::Validation);
    }
    let batch = ctx.submit()?;
    let encode_ns = encoding.elapsed().as_nanos();
    let before = ctx.work_counters();
    let limit = if case == Recovery::Expired {
        Duration::ZERO
    } else {
        Duration::from_secs(30)
    };
    ctx.inject_next_wait_timeout();
    let (wait, first_result) = OwnerWait::begin(ctx, batch, limit);
    let returned = first_result.unwrap_err();
    assert_eq!(returned.context_value(ContextKey::Command), Some("wait"));
    assert_eq!(returned.code(), ErrorCode::SubmitFailed);
    // Keep the original handles, budget and errors live across both barriers.
    let mut lock_ns = 0;
    let mut accounting_calls = 0;
    let mut frozen = |ctx: &mut GpuContext| {
        assert_eq!(owner, std::thread::current().id());
        assert_eq!(
            (ctx.id(), ctx.generation()),
            (batch.context_id(), batch.generation())
        );
        assert_eq!(ctx.retained_submission_count(), 1);
        let start = Instant::now();
        let account = ctx.resource_accounting();
        lock_ns += start.elapsed().as_nanos();
        accounting_calls += 1;
        assert_eq!(
            (
                account.current_bytes,
                account.budget_limit,
                account.idle_training_bytes
            ),
            (48, Some(48), 0)
        );
        assert_eq!(ctx.work_counters(), before);
        assert_eq!(ctx.pending_resource_counts().commands, 0);
    };
    frozen(ctx);
    // Capacity and map negative controls never encode a successor.
    let early = match cpu_buffer(ctx) {
        Err(error) => error,
        Ok(_) => panic!("in-flight budget was available for reuse"),
    };
    assert_eq!(early.code(), ErrorCode::AllocationFailed);
    let premature = ctx.map_readback(&ticket).unwrap_err();
    assert_eq!(premature.code(), ErrorCode::InvalidArgument);
    frozen(ctx);
    transport::pressure();
    failure.observe("stderr", emit(true, format_args!(
        "HOLD case={case:?} batch={batch:?} buffer={} staging={} original_late={} returned={returned:?} retained=1 budget=48 prelease={early:?} premature={premature:?}",
        buffer.id(),
        ticket.staging_id(),
        case == Recovery::LateError
    )));
    // A formatting borrow can fail during reentry. Preserve the original wait
    // and its handle outside the catch. Never perform cleanup in a panic hook.
    let mut caught = None;
    if transport::natural() && case == Recovery::Ready {
        caught = std::panic::catch_unwind(|| {
            ROWS.with(|rows| {
                let _export = rows.borrow();
                let _nested = rows.borrow_mut();
            });
        })
        .err();
        let payload = caught
            .as_ref()
            .unwrap()
            .downcast_ref::<String>()
            .expect("formatted borrow panic");
        assert_eq!(payload, "RefCell already borrowed");
        assert_eq!((size_of_val(payload), align_of_val(payload)), (24, 8));
        assert!(payload.capacity() <= 128);
        failure.observe("reentry", Err(std::io::ErrorKind::InvalidData.into()));
    }
    failure.observe(
        "held",
        transport::checkpoint_before("held", Some(wait.deadline)),
    );
    frozen(ctx);
    ctx.inject_next_wait_timeout();
    let cleanup = wait.retry(ctx).unwrap_err();
    assert_eq!(cleanup.context_value(ContextKey::Command), Some("wait"));
    frozen(ctx);
    failure.observe(
        "stderr",
        emit(
            true,
            format_args!(
                "HANDOFF case={case:?} batch={batch:?} cleanup={cleanup:?} retained=1 budget=48"
            ),
        ),
    );
    failure.observe(
        "handoff",
        transport::checkpoint_before("handoff", Some(wait.deadline)),
    );
    transport::held(
        [
            batch.context_id().get(),
            batch.generation().get(),
            batch.id(),
            buffer.id(),
            ticket.staging_id(),
            u64::from(case == Recovery::LateError),
        ],
        failure.0,
    );
    if let Some((phase, kind)) = failure.0 {
        report(format_args!(
            "first_failure={phase}/{kind:?} case={case:?} retained=1 budget=48"
        ));
    }
    frozen(ctx);
    transport::cause(batch.id(), &returned, &cleanup);
    if case == Recovery::Expired {
        // A synthetic generation-loss notification exercises the invalidation
        // branch. It is never used on an unknown real submission.
        ctx.inject_lost("synthetic owner deadline");
        assert_eq!(ctx.status(), ContextStatus::Lost);
        assert_eq!(wait.retry(ctx).unwrap_err().code(), ErrorCode::DeviceLost);
        assert!(ctx.map_readback(&ticket).is_err());
        assert!(cpu_buffer(ctx).is_err());
        assert_eq!(ctx.resource_accounting().current_bytes, 0);
        assert_eq!(ctx.resource_accounting().budget_limit, Some(48));
        transport::expired_replies();
        witness(format_args!(
            "invalidated={} old={} readback={} owner={owner:?} status={:?}",
            batch.id(),
            buffer.id(),
            ticket.staging_id(),
            ctx.status()
        ));
        witness(format_args!(
            "cost batch={} encode_ns={encode_ns} accounting_calls={accounting_calls} accounting_ns={lock_ns} allocated={} peak={}",
            batch.id(),
            ctx.resource_accounting().allocated_bytes,
            ctx.resource_accounting().peak_bytes
        ));
        witness(format_args!(
            "retire={case:?} basis=lost batch={batch:?} old_rejected=1 transport={:?}",
            STREAM_FAILURE.get()
        ));
        record_line!("retire={case:?} basis=lost generation={generation:?} old_rejected=1");
        return Ok(());
    }
    let terminal = wait.retry(ctx);
    assert_eq!(ctx.retained_submission_count(), 0);
    assert_eq!(ctx.generation(), generation);
    if case == Recovery::LateError {
        let latched = terminal.unwrap_err();
        transport::late(&latched);
        witness(format_args!(
            "latched batch={} code={:?} command={:?} returned={:?} cleanup={:?}",
            batch.id(),
            latched.code(),
            latched.context_value(ContextKey::Command),
            returned.context_value(ContextKey::Command),
            cleanup.context_value(ContextKey::Command)
        ));
        assert_eq!(latched.code(), ErrorCode::SubmitFailed);
        assert_eq!(latched.context_value(ContextKey::Command), Some("submit"));
        assert!(ctx.map_readback(&ticket).is_err());
        failure.observe("late", emit(true,format_args!(
            "LATE batch={batch:?} original={latched:?} returned={returned:?} cleanup={cleanup:?} retained=0"
        )));
    } else {
        terminal?;
        let ready = ctx.resource_accounting().current_bytes;
        assert_eq!(ready, 32);
        ctx.inject_next_map_deadline();
        let map_start = Instant::now();
        let map_error = ctx.map_readback(&ticket).unwrap_err();
        assert_eq!(map_error.code(), ErrorCode::SubmitFailed);
        assert_eq!(map_error.context_value(ContextKey::Command), Some("map"));
        assert_eq!(ctx.work_counters().readback_maps, 0);
        assert_eq!(ctx.resource_accounting().current_bytes, ready);
        assert_eq!(ctx.retained_submission_count(), 0);
        assert_eq!(ctx.map_readback(&ticket)?, [0x76; 16]);
        assert_eq!(ctx.work_counters().readback_maps, 1);
        assert!(ctx.map_readback(&ticket).is_err());
        record_line!(
            "map_ticket={} phase_ns={} error={map_error:?} retained_bytes={ready} maps=1",
            ticket.staging_id(),
            transport::mapped(map_start.elapsed())
        );
    }
    let old = buffer.id();
    let readback = ticket.staging_id();
    drop(ticket);
    drop(buffer);
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    let next = cpu_buffer(ctx)?;
    assert_ne!(old, next.id());
    let leased = ctx.resource_accounting();
    assert_eq!((leased.current_bytes, leased.budget_limit), (16, Some(48)));
    witness(format_args!(
        "cost batch={} encode_ns={encode_ns} accounting_calls={accounting_calls} accounting_ns={lock_ns} allocated={} peak={}",
        batch.id(),
        leased.allocated_bytes,
        leased.peak_bytes
    ));
    let nested = caught.is_some();
    if let Some(payload) = caught {
        let capacity = payload.downcast_ref::<String>().unwrap().capacity();
        drop(payload);
        witness(format_args!(
            "nested_payload=String size=24 align=8 capacity={capacity} value=RefCell_already_borrowed drops=1"
        ));
    }
    witness(format_args!(
        "retire={case:?} batch={batch:?} old={old} new={} returned={:?} cleanup={:?} transport={:?} nested={nested} retained=0",
        next.id(),
        returned.code(),
        cleanup.code(),
        STREAM_FAILURE.get()
    ));
    assert_eq!(ctx.work_counters().submissions, before.submissions);
    record_line!(
        "retire={case:?} basis=reaped old={old} new={} generation={generation:?} bytes_before_new=0",
        next.id()
    );
    let new_id = next.id();
    drop(next);
    let released = ctx.resource_accounting();
    assert_eq!(
        (released.current_bytes, released.budget_limit),
        (0, Some(48))
    );
    witness(format_args!(
        "released={} old={old} readback={readback} new={new_id} live={} budget=48 maps={} owner={owner:?}",
        batch.id(),
        released.current_bytes,
        ctx.work_counters().readback_maps
    ));
    Ok(())
}

fn owner_cases(ctx: &mut GpuContext, mark: &mut dyn FnMut(u32)) -> Result<(), DomainError> {
    mark(1);
    exercise_owner(ctx, Recovery::Ready)?;
    mark(2);
    exercise_owner(ctx, Recovery::LateError)
}

fn pressure_rows() {
    ROWS.with(|rows| {
        EXPORT.with(|export| {
            let mut rows = rows.borrow_mut();
            let mut exported = export.borrow_mut();
            for (i, row) in rows.iter_mut().enumerate() {
                row.fill(i as u8 + 1);
            }
            exported.copy_from_slice(&*rows);
            assert!(!std::ptr::eq(&*rows, &*exported));
            assert_eq!(*exported, *rows);
            assert!(exported.get(8).is_none());
            record_line!(
                "X pressure original={} export={} last={}",
                size_of_val(&*rows),
                size_of_val(&*exported),
                exported[7][127]
            );
            let _ = checkpoint("peak");
            std::hint::black_box((&*rows, &*exported));
        })
    });
}

// The ninth distinct submission exceeds the observer table even if older
// tickets have been reaped. No more than one ticket is in flight here.
fn distinct_tickets(ctx: &mut GpuContext, count: usize) -> Result<(), DomainError> {
    ctx.set_resource_budget(Some(48));
    for _ in 0..count {
        let ticket = ctx.submit()?;
        let (_, result) = OwnerWait::begin(ctx, ticket, Duration::ZERO);
        result?;
        assert_eq!(ctx.resource_accounting().budget_limit, Some(48));
        assert_eq!(ctx.retained_submission_count(), 0);
    }
    Ok(())
}
fn ticket_boundaries(words: &mut [u64], enabled: bool) {
    for count in [8, 9] {
        let mut ctx = synthetic();
        dictionary(words);
        if enabled {
            type Driver = fn(&mut GpuContext, &mut dyn FnMut(u32)) -> Result<(), DomainError>;
            let driver: Driver = if count == 8 {
                |ctx: &mut GpuContext, mark: &mut dyn FnMut(u32)| {
                    mark(1);
                    distinct_tickets(ctx, 8)
                }
            } else {
                |ctx: &mut GpuContext, mark: &mut dyn FnMut(u32)| {
                    mark(1);
                    distinct_tickets(ctx, 9)
                }
            };
            let (result, _, flags) = with_raster_window(&mut ctx, words, driver).unwrap();
            result.unwrap();
            assert_eq!(flags, if count == 8 { 0 } else { 4 });
            assert_eq!(words[7] != 0, count == 9);
            assert_eq!(words[15], words[4]);
            assert_eq!(records(words).filter(|row| row[3] as u16 == 410).count(), 8);
        } else {
            distinct_tickets(&mut ctx, count).unwrap();
        }
        record_line!(
            "tickets={count} enabled={enabled} flags={} first_drop={} retained=0",
            words[6],
            words[7]
        );
    }
}
fn cpu_control() {
    let mut ctx = synthetic();
    rehearse(&mut ctx, &mut |_| {}).unwrap();
    command_capacity::<40>();
    drop(ctx);
    let mut ctx = synthetic();
    owner_cases(&mut ctx, &mut |_| {}).unwrap();
    exercise_owner(&mut ctx, Recovery::Expired).unwrap();
    pressure_rows();
}

fn stress_cpu(words: &mut [u64]) {
    let mut ctx = synthetic();
    dictionary(words);
    let (result, n, flags) = with_raster_window(&mut ctx, words, owner_cases).unwrap();
    result.unwrap();
    assert_eq!((n, flags), (WORDS, 0));
    audit_layout(words);
    for row in events(words) {
        transport::proof(words, row);
        record_line!("owner_event={row:?}");
    }
    assert_eq!(ctx.resource_accounting().current_bytes, 0);
    dictionary(words);
    let (result, n, flags) = with_raster_window(&mut ctx, words, |ctx, mark| {
        mark(1);
        exercise_owner(ctx, Recovery::Expired)
    })
    .unwrap();
    result.unwrap();
    assert_eq!(n, WORDS);
    assert_ne!(flags & 8, 0);
    record_line!(
        "lost_flags={flags} tail={} retained={} bytes={}",
        words[15],
        ctx.retained_submission_count(),
        ctx.resource_accounting().current_bytes
    );
    for row in records(words) {
        transport::proof(words, row);
        record_line!("lost_event={row:?}");
    }
    assert_eq!(ctx.retained_submission_count(), 0);
    let mut ctx = synthetic();
    dictionary(words);
    let (result, _, flags) = with_raster_window(&mut ctx, words, |_, mark| {
        for i in 1..=9 {
            mark(i);
        }
        Err(error(
            ErrorCode::InvalidArgument,
            "fixture",
            "preserve original",
        ))
    })
    .unwrap();
    assert_eq!(result.unwrap_err().message(), "preserve original");
    assert_eq!(flags, 4);
    assert_eq!(words[7], 12);
    assert_eq!(words[15], words[4]);
    record_line!(
        "attempt_overflow flags={flags} first_drop={} tail={}",
        words[7],
        words[15]
    );
    // A full dictionary is accepted. Mutating any padding or crossing the end
    // is checked before entry by cpu_window and valid().
    dictionary(words);
    words[2] = 8;
    for chunk in words[16..START].as_chunks_mut::<4096>().0 {
        chunk[0] = 32760;
        chunk[1..].fill(u64::MAX);
    }
    let (result, _, flags) = with_raster_window(&mut ctx, words, |_, mark| {
        for i in 1..=8 {
            mark(i);
        }
        pressure_rows();
        Ok(())
    })
    .unwrap();
    result.unwrap();
    assert_eq!(flags, 0);
    audit_layout(words);
    assert_eq!(events(words).filter(|e| e[3] as u16 == 1).count(), 8);
    assert!(words[16..START].iter().all(|x| *x == 0));
    record_line!(
        "pressure_done tail={} flags={flags} output_lock={} error_size={} handle_size={} ticket_size={}",
        words[15],
        size_of_val(&OUTPUT),
        size_of::<DomainError>(),
        size_of::<BufferHandle>(),
        size_of::<spirula_gpu::ReadbackTicket>()
    );
}

fn cpu_window(words: &mut [u64]) {
    let mut ctx = synthetic();
    // Malformed header, residual tail and dictionary excess must all refuse before run.
    for (idx, bad) in [
        (1, 2),
        (2, 9),
        (3, WORDS as u64 + 1),
        (16, 32761),
        (WORDS - 1, 1),
    ] {
        let old = std::mem::replace(&mut words[idx], bad);
        assert!(matches!(
            with_raster_window(&mut ctx, words, |_, _| panic!("unexpected entry")),
            Err(1)
        ));
        words[idx] = old;
    }
    let (result, n, flags) = with_raster_window(&mut ctx, words, rehearse).unwrap();
    result.unwrap();
    assert_eq!((n, flags), (WORDS, 0));
    audit_layout(words);
    let command = events(words).find(|r| r[3] as u16 == 3).unwrap()[4];
    assert_eq!(command, 40, "unsealed command ABI");
    command_capacity::<40>();
    let mut waits = events(words).filter(|e| e[3] as u16 == 410);
    let a = waits.next().unwrap();
    let b = waits.next().unwrap();
    assert_ne!(a[4], b[4]);
    assert_eq!(a[7], a[8]);
    assert_eq!(b[8] - b[7], 30_000_000_000);
    for original in [a, b] {
        assert_eq!(original[9], original[7]);
        assert_eq!(original[10], original[11]);
        assert_eq!(original[12], 0);
    }
    for original in [a, a, b] {
        let retry = waits.next().unwrap();
        assert_eq!(retry[4..9], original[4..9]);
        assert_eq!(retry[11], original[8].saturating_sub(retry[9]));
        if original[7] == original[8] {
            assert_eq!(retry[10], 0);
        }
        assert_eq!(retry[12], 1);
    }
    assert!(waits.next().is_none());
    for row in events(words) {
        transport::proof(words, row);
        record_line!("cpu_event={row:?}");
    }
}

#[test]
#[ignore = "requires the serial CPU evidence driver"]
fn window() {
    let mode = match std::env::var("C16_MODE").as_deref() {
        Ok("layout") => "layout",
        Ok("control") => "control",
        _ => panic!("invalid fixture mode"),
    };
    let _guard = Guard;
    transport::start(mode);
    let mut storage = OUTPUT.try_lock().expect("exclusive driver");
    let words = &mut storage[..];
    dictionary(words);
    record_line!(
        "layout word={} align={} ctx={} rows={} vec={} cap={} payload={}",
        size_of::<u64>(),
        align_of::<u64>(),
        size_of::<GpuContext>(),
        size_of::<[[u8; 128]; 8]>(),
        size_of::<Vec<u64>>(),
        words.len(),
        2 * (WORDS * 8 + 1024)
    );
    {
        HANDOFF.set(true);
        let enabled = mode == "layout";
        ticket_boundaries(words, enabled);
        dictionary(words);
        if enabled {
            cpu_window(words);
            stress_cpu(words);
        } else {
            cpu_control();
        }
        dictionary(words);
        let mut ctx = synthetic();
        ctx.set_resource_budget(Some(48));
        assert_eq!(ctx.resource_accounting().budget_limit, Some(48));
        assert_eq!(ctx.retained_submission_count(), 0);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let fail = |_: &mut GpuContext, mark: &mut dyn FnMut(u32)| -> Result<(), DomainError> {
                mark(1);
                let _ = checkpoint("unwind");
                panic!("CPU-only unwind after empty ledger");
            };
            if enabled {
                let _ = with_raster_window(&mut ctx, words, fail);
            } else {
                let _ = fail(&mut ctx, &mut |_| {});
            }
        }));
        let payload = unwind.expect_err("expected real unwind");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"CPU-only unwind after empty ledger")
        );
        assert_eq!((size_of::<&str>(), align_of::<&str>()), (16, 8));
        drop(payload);
        assert_eq!(ctx.resource_accounting().budget_limit, Some(48));
        witness(format_args!(
            "unwind payload=static_str drop=1 empty=1 original_tail={}",
            words[15]
        ));
        if let Some((phase, kind)) = STREAM_FAILURE.get() {
            assert_eq!(ctx.retained_submission_count(), 0);
            record_line!("evidence_rejected={phase}/{kind:?} scope_revoked=1");
        }
        if !enabled {
            assert_eq!(ctx.retained_submission_count(), 0);
            record_line!("control_unwind=1 retained=0");
            transport::finish(0);
            return;
        }
        assert_eq!(ctx.retained_submission_count(), 0);
        // A panic must revoke the scope and leave the caller's original input intact.
        assert_eq!(words[15], 0);
        let (result, _, flags) = with_raster_window(&mut ctx, words, |_, mark| {
            mark(1);
            Ok(())
        })
        .unwrap();
        result.unwrap();
        assert_eq!(flags, 0);
        assert_eq!(words[15], words[4]);
        let fresh = words[15];
        assert!(matches!(
            with_raster_window(&mut ctx, words, |_, _| panic!("old tail accepted")),
            Err(1)
        ));
        assert_eq!(words[15], fresh);
        record_line!("unwind_revoked=1 fresh_tail={}", words[15]);
        transport::finish(words[15]);
    }
}
