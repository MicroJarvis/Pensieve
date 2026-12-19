//! Bounded, synchronous metadata for the public raster verification run.
use crate::context::GpuContext;
use crate::resource::{PendingGpuCommand, SubmissionHandle};
use spirula_core::DomainError;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const WORDS: usize = 62976;
const DICT: usize = 4096;
const EVENTS: usize = 16 + 8 * DICT;
const LIMITS: [u64; 7] = [128, 128, 320, 160, 320, 512, 128];
const KEYS: usize = EVENTS + 1696 * 16;
const LOSS: usize = KEYS + 256 * 8;
const TAIL: usize = LOSS + 32 * 16;
const _: () = assert!(TAIL + 31 * 16 == WORDS);

// Word zero of each reserved loss row is its first refused sequence.
fn refuse(class: usize, seq: u64) {
    flag(4);
    if load(7) == 0 {
        put(7, seq);
    }
    let row = LOSS + class.min(31) * 16;
    if load(row) == 0 {
        put(row, seq);
        put(row + 1, load(4));
    }
    put(row + 2, load(row + 2).saturating_add(1));
}

fn associate(kind: u16, seq: u64, identity: (u64, u64), ticket: u64) {
    let n = load(TAIL);
    if n >= 256 {
        refuse(7, seq);
        return;
    }
    let base = KEYS + n as usize * 8;
    for (i, word) in [load(4), seq, identity.0, identity.1, ticket, kind.into()]
        .into_iter()
        .enumerate()
    {
        put(base + i, word);
    }
    put(TAIL, n + 1);
}

// One bounded store for this single-owner diagnostic. The low bit of the
// existing sequence allocator reserves it before the driver runs. Concurrent
// admission fails immediately. No mutex or device operation during recording.
static NEXT: AtomicU64 = AtomicU64::new(2);
static WORD_STORE: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];

struct StoreLease;
impl Drop for StoreLease {
    fn drop(&mut self) {
        for word in &WORD_STORE {
            word.store(0, Ordering::Relaxed);
        }
        NEXT.fetch_add(1, Ordering::Release);
    }
}

fn load(index: usize) -> u64 {
    WORD_STORE[index].load(Ordering::Relaxed)
}
fn put(index: usize, value: u64) {
    WORD_STORE[index].store(value, Ordering::Relaxed);
}
fn flag(mask: u64) {
    put(6, load(6) | mask);
}
thread_local! {
    static CURRENT: RefCell<Option<Window>> = const { RefCell::new(None) };
    static BUSY: Cell<bool> = const { Cell::new(false) };
}
struct Window {
    attempt: u32,
    axes: [u32; 7],
    epoch: Instant,
    waits: [Option<FirstWait>; 8],
    anchor: usize,
    stack_span: usize,
    identity: (u64, u64),
    origin: u64,
}
#[derive(Clone, Copy)]
struct FirstWait {
    ticket: SubmissionHandle,
    start: Instant,
    deadline: Instant,
    last_remaining: Duration,
}
pub(crate) fn active() -> bool {
    BUSY.try_with(Cell::get).unwrap_or(false)
}
pub(crate) fn member(origin: u64, ctx: u64, generation: u64) -> bool {
    if !active() {
        return false;
    }
    CURRENT.with(|slot| {
        let current = slot.borrow();
        let Some(window) = current.as_ref() else {
            return false;
        };
        let valid = origin != 0 && window.origin == origin && window.identity == (ctx, generation);
        if !valid {
            flag(2);
        }
        valid
    })
}
fn nanos(t: Duration) -> u64 {
    u64::try_from(t.as_nanos()).unwrap_or(u64::MAX)
}
// Observation never supplies a timeout to the queue. Record the actual caller
// budget and the independently calculated remainder at observer entry.
pub(crate) fn begin_wait(ctx: &GpuContext, ticket: SubmissionHandle, requested: Option<Duration>) {
    if !active() {
        return;
    }
    let now = Instant::now();
    CURRENT.with(|slot| {
        let mut current = slot.borrow_mut();
        let Some(w) = current.as_mut() else {
            return;
        };
        if (ctx.id().get(), ctx.generation().get()) != w.identity
            || ticket.context_id() != ctx.id()
            || ticket.generation() != ctx.generation()
        {
            flag(2);
            return;
        }
        let previous = w
            .waits
            .iter()
            .flatten()
            .find(|f| f.ticket == ticket)
            .copied();
        let first = match previous {
            Some(f) => f,
            None => {
                let Some(deadline) = requested.and_then(|limit| now.checked_add(limit)) else {
                    flag(1);
                    return;
                };
                let Some(free) = w.waits.iter_mut().find(|f| f.is_none()) else {
                    refuse(4, load(5) + 1);
                    return;
                };
                let f = FirstWait {
                    ticket,
                    start: now,
                    deadline,
                    last_remaining: deadline.duration_since(now),
                };
                *free = Some(f);
                f
            }
        };
        let remaining = first.deadline.saturating_duration_since(now);
        // An expired ticket must have a zero budget. A positive retry also
        // cannot exceed the remainder at the end of the preceding call.
        // The caller samples before entering this function, so preserve
        // the observation delta separately for owner-side reconciliation.
        if previous.is_some()
            && requested.is_none_or(|limit| {
                limit > first.last_remaining || (remaining.is_zero() && !limit.is_zero())
            })
        {
            flag(1);
        }
        w.record(
            410,
            &[
                ticket.id(),
                w.identity.0,
                w.identity.1,
                nanos(first.start.duration_since(w.epoch)),
                nanos(first.deadline.duration_since(w.epoch)),
                nanos(now.duration_since(w.epoch)),
                requested.map_or(u64::MAX, nanos),
                nanos(remaining),
                previous.is_some() as u64,
            ],
        );
    })
}
pub(crate) fn end_wait(ticket: SubmissionHandle, ok: bool) {
    if !active() {
        return;
    }
    CURRENT.with(|slot| {
        let mut current = slot.borrow_mut();
        let Some(w) = current.as_mut() else { return };
        if (ticket.context_id().get(), ticket.generation().get()) != w.identity {
            flag(2);
            return;
        }
        if let Some(f) = w.waits.iter_mut().flatten().find(|f| f.ticket == ticket) {
            let now = Instant::now();
            let remaining = f.deadline.saturating_duration_since(now);
            f.last_remaining = remaining;
            w.record(
                411,
                &[
                    ticket.id(),
                    ok as u64,
                    nanos(now.duration_since(w.epoch)),
                    nanos(remaining),
                ],
            );
        }
    });
}
struct Revoke;
impl Drop for Revoke {
    fn drop(&mut self) {
        CURRENT.with(|slot| slot.borrow_mut().take());
        BUSY.set(false);
    }
}
fn valid(input: &[u64]) -> bool {
    if input.len() != WORDS
        || input[0] != 0x33565352
        || input[1] != 3
        || !(1..=8).contains(&input[2])
        || input[3] != WORDS as u64
        || input[4..16].iter().chain(&input[EVENTS..]).any(|&v| v != 0)
    {
        return false;
    }
    for (i, chunk) in input[16..EVENTS].as_chunks::<DICT>().0.iter().enumerate() {
        if i >= input[2] as usize {
            if chunk.iter().any(|&x| x != 0) {
                return false;
            }
            continue;
        }
        let Ok(n) = usize::try_from(chunk[0]) else {
            return false;
        };
        if n == 0 || n > (DICT - 1) * 8 || chunk[1 + n.div_ceil(8)..].iter().any(|&x| x != 0) {
            return false;
        }
        if n % 8 != 0 && chunk[n.div_ceil(8)] >> (8 * (n % 8)) != 0 {
            return false;
        }
    }
    true
}
impl Window {
    fn record(&mut self, kind: u16, data: &[u64]) -> u32 {
        let marker = 0u8;
        let offset = self.anchor.abs_diff(std::ptr::from_ref(&marker).addr());
        self.stack_span = self.stack_span.max(offset);
        self.write_record(kind, data, data.len().saturating_mul(8))
    }

    // Preflight the entire row. A continuation never borrows the next class.
    fn write_record(&mut self, kind: u16, data: &[u64], bytes: usize) -> u32 {
        let class = usize::from(kind / 100);
        let seq = load(5) + 1;
        let slots = bytes.div_ceil(96).max(1);
        if class >= LIMITS.len()
            || bytes > 192
            || bytes.div_ceil(8) != data.len()
            || load(8 + class) + slots as u64 > LIMITS[class]
        {
            refuse(if class < LIMITS.len() { class } else { 31 }, seq);
            return 0;
        }
        if let Some(axis) = match kind {
            1 => Some(0),
            401 | 408 => Some(1),
            201..=206 => Some(2),
            101 => Some(3),
            501 => Some(4),
            402 | 405 => Some(5),
            601 => Some(6),
            _ => None,
        } {
            self.axes[axis] = self.axes[axis].saturating_add(1);
            if self.axes[axis] > [8, 8, 32, 16, 64, 32, 16][axis] {
                refuse(class, seq);
                return 0;
            }
        }
        let first = LIMITS[..class].iter().sum::<u64>() + load(8 + class);
        for part in 0..slots {
            let base = EVENTS + (first as usize + part) * 16;
            let len = (bytes - part * 96).min(96);
            put(base, seq + part as u64);
            put(base + 1, load(4));
            put(base + 2, u64::from(self.attempt) | (seq << 32));
            put(
                base + 3,
                u64::from(kind) | (part as u64) << 16 | (len as u64) << 32,
            );
            for i in 0..len.div_ceil(8) {
                let used = (len - i * 8).min(8);
                put(
                    base + 4 + i,
                    data[part * 12 + i] & (u64::MAX >> (64 - used * 8)),
                );
            }
        }
        if matches!(kind, 404 | 410) && !data.is_empty() {
            associate(kind, seq, self.identity, data[0]);
        }
        put(8 + class, load(8 + class) + slots as u64);
        put(5, seq + slots as u64 - 1);
        seq as u32
    }
}
pub(crate) fn event(kind: u16, data: &[u64]) -> u32 {
    CURRENT
        .try_with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map_or(0, |w| w.record(kind, data))
        })
        .unwrap_or(0)
}
// Slot zero of the 32-slot tail is the header at the beginning of the store.
// The key count occupies the first word of the remaining terminal region.
fn tail_slot(slot: usize, words: &[u64]) -> bool {
    if !(1..32).contains(&slot) || words.len() > 15 {
        refuse(8, load(5) + 1);
        return false;
    }
    let base = TAIL + (slot - 1) * 16 + 1;
    if load(base) != 0 || words.first().is_none_or(|word| *word == 0) {
        refuse(8, load(5) + 1);
        return false;
    }
    for (index, value) in words.iter().enumerate() {
        put(base + index, *value);
    }
    true
}

/// Run a single-owner raster verification scope. V3 uses little-endian u64 words.
/// The driver supplies eight fixed dictionary slots. Only metadata is returned.
/// Outer failure means the driver was never called. Inner errors are preserved.
#[allow(clippy::type_complexity)]
pub fn with_raster_window(
    ctx: &mut GpuContext,
    out: &mut [u64],
    run: fn(&mut GpuContext, &mut dyn FnMut(u32)) -> Result<(), DomainError>,
) -> Result<(Result<(), DomainError>, usize, u32), u32> {
    if !cfg!(target_endian = "little") || !valid(out) {
        return Err(1);
    }
    if BUSY.get() {
        return Err(2);
    }
    let raw = NEXT
        .try_update(Ordering::Acquire, Ordering::Relaxed, |v| {
            if v & 1 != 0 || v > u64::MAX - 2 {
                None
            } else {
                Some(v + 1)
            }
        })
        .map_err(|_| 2u32)?;
    let _lease = StoreLease;
    let id = raw / 2;
    let origin = ctx.raster_origin(id).ok_or(2u32)?;
    let original = Arc::downgrade(&ctx.resource_ledger);
    let identity = (ctx.id(), ctx.generation());
    for (i, &word) in out.iter().enumerate() {
        put(i, word);
    }
    put(4, id);
    let _revoke = Revoke;
    BUSY.set(true);
    CURRENT.with(|slot| {
        *slot.borrow_mut() = Some(Window {
            attempt: 0,
            axes: [0; 7],
            epoch: Instant::now(),
            waits: [None; 8],
            anchor: std::ptr::from_ref(&identity).addr(),
            stack_span: 0,
            identity: (ctx.id().get(), ctx.generation().get()),
            origin,
        })
    });
    event(
        2,
        &[
            ctx.id().get(),
            ctx.generation().get(),
            size_of::<Window>() as u64,
            align_of::<Window>() as u64,
            WORDS as u64,
        ],
    );
    // The locked arm64 baseline command layout is 40/8. No added fields.
    event(
        3,
        &[
            40,
            8,
            size_of::<PendingGpuCommand>() as u64,
            align_of::<PendingGpuCommand>() as u64,
        ],
    );
    event(
        4,
        &[
            size_of::<RefCell<Option<Window>>>() as u64,
            size_of::<std::sync::Weak<std::sync::Mutex<crate::resource::ResourceLedger>>>() as u64,
            size_of::<Cell<bool>>() as u64,
        ],
    );
    let result = run(ctx, &mut |attempt| {
        CURRENT.with(|slot| {
            if let Some(w) = slot.borrow_mut().as_mut() {
                if w.attempt.checked_add(1) != Some(attempt) {
                    flag(2);
                }
                w.attempt = attempt;
                w.record(1, &[]);
            }
        })
    });
    let mut window = CURRENT
        .with(|slot| slot.borrow_mut().take())
        .expect("scope guard");
    if identity != (ctx.id(), ctx.generation())
        || !original.ptr_eq(&Arc::downgrade(&ctx.resource_ledger))
    {
        flag(2);
    }
    if !ctx.raster_window_idle() || window.attempt == 0 {
        flag(8);
    }
    window.record(
        5,
        &[
            window.stack_span as u64,
            WORD_STORE.len() as u64,
            out.len() as u64,
        ],
    );
    // The tail commits only after the last record. Unwind never publishes it.
    if tail_slot(1, &[id, load(5), load(6), load(7), result.is_ok() as u64]) {
        put(15, id);
    }
    for (i, word) in out.iter_mut().enumerate() {
        *word = if (16..EVENTS).contains(&i) {
            0
        } else {
            load(i)
        };
    }
    Ok((result, WORDS, load(6) as u32))
}

// Isolate private tests of the one process-wide store under parallel libtest.
#[cfg(test)]
pub(crate) static TEST_STORE: std::sync::Mutex<()> = std::sync::Mutex::new(());

// Exercise the same fixed writer without a backend, including exhaustion of
// every class. Keep this private to the GPU crate's CPU test binary.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_store_boundaries() {
        let _serial = TEST_STORE.lock().unwrap();
        assert!(
            size_of::<Window>() <= 1024
                && size_of::<RefCell<Option<Window>>>() + size_of::<Cell<bool>>() <= 1024
        );
        assert_eq!(size_of_val(&WORD_STORE), 62976 * 8);
        println!(
            "object=window size={} align={} slots=1",
            size_of::<Window>(),
            align_of::<Window>()
        );
        println!(
            "object=store size={} align={} slots={}",
            size_of::<AtomicU64>(),
            align_of::<AtomicU64>(),
            WORD_STORE.len()
        );
        println!(
            "object=tls size=1 align=1 slots={}",
            size_of::<RefCell<Option<Window>>>() + size_of::<Cell<bool>>()
        );
        let raw = NEXT
            .try_update(Ordering::Acquire, Ordering::Relaxed, |x| {
                if x & 1 == 0 && x <= u64::MAX - 2 {
                    Some(x + 1)
                } else {
                    None
                }
            })
            .unwrap();
        let _lease = StoreLease;
        let marker = 0_u8;
        let mut w = Window {
            attempt: 1,
            axes: [0; 7],
            epoch: Instant::now(),
            waits: [None; 8],
            anchor: std::ptr::from_ref(&marker).addr(),
            stack_span: 0,
            identity: (1, 1),
            origin: 1,
        };
        put(4, raw / 2);
        let last = EVENTS + 1696 * 16;
        put(last, 0xabcd);
        put(WORDS - 1, 0xef01);
        let mut count = 0;
        for (class, cap) in LIMITS.into_iter().enumerate() {
            let kind = class as u16 * 100 + 90;
            for _ in 0..cap {
                count += 1;
                assert_eq!(w.record(kind, &[count; 12]) as u64, count);
            }
            assert_eq!(load(8 + class), cap);
            assert_eq!(w.record(kind, &[0; 12]), 0);
            assert_eq!(load(5), count);
            assert_eq!(load(7), 129);
            assert_eq!(load(6), 4);
            println!(
                "class={class} cap={cap} accepted={count} excess=refused first_drop={}",
                load(7)
            );
        }
        assert_eq!(load(last - 1), 1696);
        assert_eq!((load(last), load(WORDS - 1)), (0xabcd, 0xef01));
        assert_eq!(w.record(700, &[]), 0);
        put(8, 0);
        assert_eq!(w.record(90, &[0; 25]), 0);
        for (class, limit) in LIMITS.into_iter().enumerate() {
            let loss = LOSS + class * 16;
            assert_eq!(load(loss + 1), raw / 2);
            assert!(load(loss + 2) >= 1);
            println!("loss class={class} limit={limit} seq={}", load(loss));
        }
        put(5, 0);
        for bytes in [96, 97, 192] {
            let first = load(5);
            let seq = w.write_record(90, &[u64::MAX; 24][..usize::div_ceil(bytes, 8)], bytes);
            assert_eq!(seq as u64, first + 1);
            let mut decoded = 0;
            for i in first..load(5) {
                let base = EVENTS + i as usize * 16;
                assert_eq!(load(base + 2) >> 32, seq as u64);
                decoded += load(base + 3) >> 32;
                if bytes == 97 && i == first + 1 {
                    assert_eq!(load(base + 4), 255);
                }
            }
            assert_eq!(decoded, bytes as u64);
            println!("continuation bytes={bytes} slots={}", load(5) - first);
        }
        put(8, 127);
        assert_eq!(w.write_record(90, &[1; 13], 97), 0);
        assert_eq!(load(8), 127);
        for ticket in 1..=257 {
            associate(404, ticket, (1, 2), ticket);
        }
        assert_eq!(load(TAIL), 256);
        assert_eq!(load(KEYS + 255 * 8 + 4), 256);
        assert_eq!(load(LOSS + 7 * 16), 257);
        assert_eq!(load(WORDS - 1), 0xef01);
        println!(
            "keys={} first_refusal={} late=refused",
            load(TAIL),
            load(LOSS + 7 * 16)
        );
        assert_eq!(load(7), 129);
        assert_eq!(last + 63 * 16 + 256 * 8, WORDS);
        put(WORDS - 1, 0);
        for slot in 1..32 {
            assert!(tail_slot(slot, &[slot as u64; 15]));
        }
        assert_eq!(load(WORDS - 1), 31);
        assert!(!tail_slot(32, &[32]));
        assert!(!tail_slot(1, &[999]));
        assert_eq!(load(TAIL + 1), 1);
        assert_eq!(load(7), 129);
        assert_eq!(event(90, &[]), 0);
        println!("tail_slots=31 header=1 late_write=refused old_tail=preserved");
    }
}
