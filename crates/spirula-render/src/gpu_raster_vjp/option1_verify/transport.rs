//! CPU fixture only. A blocked diagnostic never owns the submission deadline.
use super::*;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, Write};

#[derive(Clone, Copy, Default)]
struct Delivery {
    offered: u64,
    written: u64,
    first_gap: Option<u64>,
}

// Separate from the original ABI probes. reserves.tsv charges all three
// banks even when one side of the fixture does not use a bank.
struct Evidence {
    source: [u8; 32],
    segment: Sha256,
    descriptors: [[u8; 128]; 3],
    keys: usize,
    streams: [Sha256; 2],
    gaps: [[u64; 3]; 2],
    causes: [[u64; 3]; 3],
    late: bool,
}
const _: () = assert!(size_of::<RefCell<Evidence>>() <= 4096);
const _: () =
    assert!(size_of::<RefCell<[[u64; 6]; 14]>>() + size_of::<Cell<Instant>>() + 32 <= 1024);
const _: () = assert!(size_of::<RefCell<[[u64; 10]; 8]>>() <= 1024);
// Separate, pre-reserved evidence for both control and layout. The original
// owner journal and the private layout ledger retain their existing sizes.
#[derive(Default)]
struct Segments {
    stderr: [[u64; 4]; 7],
    sent: usize,
    pressure: [u64; 3],
    cases: [[u64; 6]; 3],
    first: [Option<(&'static str, io::ErrorKind)>; 3],
    map_ns: u64,
    samples: [u64; 3],
    count: usize,
}
#[derive(Default)]
struct Order {
    // send, last attempt, timeout observation, attempt count
    points: [[u64; 4]; 8],
    settled: u64,
}
const _: () = assert!(size_of::<RefCell<Segments>>() <= 4096);
const _: () = assert!(size_of::<RefCell<Order>>() <= 1024);
const _: () = assert!(size_of::<RefCell<Option<File>>>() + size_of::<Sha256>() <= 1024);
thread_local! {
    static SEGMENTS: RefCell<Segments> = RefCell::new(Segments::default());
    static ORDER: RefCell<Order> = RefCell::new(Order::default());
    static EXTRA: RefCell<Option<File>> = const { RefCell::new(None) };
    static EVIDENCE: RefCell<Evidence> = RefCell::new(Evidence {
        source: [0;32], segment: Sha256::new(), descriptors: [[0;128];3], keys: 0,
        streams: Default::default(), gaps: [[0;3];2], causes: [[0;3];3], late: false,
    });
    static EPOCH: Instant = Instant::now();
    static CALLS: RefCell<[[u64;6];14]> = const { RefCell::new([[0;6];14]) };
    static FIFO: RefCell<[[u64;10];8]> = const { RefCell::new([[0;10];8]) };

    static PROOF: RefCell<Option<File>> = const { RefCell::new(None) };
    static PROOF_COUNT: Cell<usize> = const { Cell::new(0) };
    static RETRIES: Cell<[[u64;4];9]> = const { Cell::new([[0;4];9]) };
    static RETRY_COUNT: Cell<usize> = const { Cell::new(0) };
    static ACK: Cell<[u8;8]> = const { Cell::new([0;8]) };
    static ACK_COUNT: Cell<usize> = const { Cell::new(0) };
    static PRESSURE: Cell<[usize;3]> = const { Cell::new([0;3]) };
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static DELIVERY: Cell<[Delivery; 2]> = Cell::new([Delivery::default(); 2]);
    static FAULT: Cell<&'static str> = const { Cell::new("normal") };
    static JOURNAL: RefCell<Option<File>> = const { RefCell::new(None) };
    static BROKEN: RefCell<Option<File>> = const { RefCell::new(None) };
    static ATTEMPTS: Cell<u8> = const { Cell::new(0) };
    static LATCH: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn start(mode: &str) {
    let requested = std::env::var("C16_FAULT").unwrap();
    let fault = [
        "normal",
        "eof",
        "stop",
        "bad",
        "late",
        "last",
        "out",
        "err",
        "both",
        "congest",
        "short",
        "limit",
        "full",
        "full16",
        "intr",
        "early",
        "leak",
        "tail-first",
        "status-first",
        "natural",
        "proof-fail",
        "first-fail",
    ]
    .into_iter()
    .find(|name| *name == requested)
    .unwrap();
    FAULT.set(fault);
    let run: u32 = std::env::var("C16_RUN").unwrap().parse().unwrap();
    let mut identity = [0; 64];
    let mut context = File::open("source.id").unwrap();
    assert_eq!(context.metadata().unwrap().len(), 64);
    context.read_exact(&mut identity).unwrap();
    let owner = std::thread::current().id();
    let pid = std::process::id();
    let mut hash = Sha256::new();
    hash.update(identity);
    write!(hash, "/{run}/{pid}/{owner:?}").unwrap();
    EVIDENCE.with_borrow_mut(|ev| ev.source = hash.finalize().into());
    EPOCH.with(|_| ());
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open("owner.state")
        .unwrap();
    // Force the full witness reservation before any context or ticket.
    file.write_all(&[0; 16384]).unwrap();
    file.sync_all().unwrap();
    file.rewind().unwrap();
    JOURNAL.with(|slot| *slot.borrow_mut() = Some(file));
    if fault != "early" {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open("owner.extra")
            .unwrap();
        file.write_all(&[0; 16384]).unwrap();
        file.sync_all().unwrap();
        file.rewind().unwrap();
        EXTRA.with_borrow_mut(|slot| *slot = Some(file));
        SEGMENTS.with(|_| ());
        ORDER.with(|_| ());
    }
    if mode == "layout" && fault != "early" {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open("owner.proof")
            .unwrap();
        for _ in 0..8 {
            file.write_all(&[0; 16384]).unwrap();
        }
        file.sync_all().unwrap();
        file.rewind().unwrap();
        PROOF.with(|slot| *slot.borrow_mut() = Some(file));
    }
    if matches!(fault, "out" | "err" | "both") {
        BROKEN.with(|slot| {
            *slot.borrow_mut() = Some(OpenOptions::new().write(true).open("/dev/fd/3").unwrap())
        });
    }
    witness(format_args!(
        "start run={run} mode={mode} fault={fault} pid={} owner={:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    EVIDENCE.with_borrow(|ev| {
        witness(format_args!(
            "source={:02x?} state_cap=16384 proof_cap={}",
            ev.source,
            if mode == "layout" && fault != "early" {
                131072
            } else {
                0
            }
        ))
    });
    if fault == "early" {
        witness(format_args!("early no_owner=1"));
        close_journal();
        std::process::exit(73);
    }
}

// Only after returning from with_raster_window, outside all resource guards.
pub(super) fn proof(words: &[u64], row: &[u64]) {
    let n = PROOF_COUNT.get();
    let (index, base, count, first_key, keys) = match n {
        0..93 => (0, 0, 93, 0, 7),
        93..463 => (1, 93, 370, 7, 8),
        463..636 => (2, 463, 173, 15, 4),
        _ => panic!("proof ceiling"),
    };
    assert_eq!(row.len(), 16);
    let mut data = [0; 128];
    for (dst, word) in data.chunks_exact_mut(8).zip(row) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    PROOF.with_borrow_mut(|slot| {
        let file = slot.as_mut().unwrap();
        EVIDENCE.with_borrow_mut(|ev| {
            if n == base {
                assert_eq!(words[62480] as usize, keys);
                assert_eq!(ev.keys, first_key);
                let header = &mut ev.descriptors[index];
                header[..32].copy_from_slice(&ev.source);
                for (dst, value) in header[32..96].chunks_exact_mut(8).zip([
                    index as u64,
                    row[1],
                    words[START + 4],
                    words[START + 5],
                    base as u64 * 128,
                    count as u64,
                    first_key as u64,
                    keys as u64,
                ]) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                ev.segment.update(&header[..96]);
                file.seek(io::SeekFrom::Start(81536 + first_key as u64 * 64))
                    .unwrap();
                for word in &words[59920..59920 + keys * 8] {
                    let bytes = word.to_le_bytes();
                    file.write_all(&bytes).unwrap();
                    ev.segment.update(bytes);
                }
                ev.keys += keys;
                file.seek(io::SeekFrom::Start(base as u64 * 128)).unwrap();
            }
            file.write_all(&data).unwrap();
            ev.segment.update(data);
            if n + 1 == base + count {
                let digest = ev.segment.finalize_reset();
                ev.descriptors[index][96..].copy_from_slice(&digest);
                witness(format_args!(
                    "segment={index} count={count} keys={keys} sha={digest:x}"
                ));
            }
        });
    });
    PROOF_COUNT.set(n + 1);
}

fn stamp(t: Instant) -> u64 {
    EPOCH.with(|epoch| u64::try_from(t.duration_since(*epoch).as_nanos()).unwrap())
}

pub(super) fn call(
    id: u64,
    start: Instant,
    end: Instant,
    now: Instant,
    result: &Result<(), DomainError>,
) {
    if id < 18 {
        return; // Capacity probes precede the five owner tickets.
    }
    let returned = Instant::now();
    let code = match result {
        Ok(()) => 0,
        Err(e) if e.code() == ErrorCode::DeviceLost => 3,
        Err(e) if e.context_value(ContextKey::Command) == Some("submit") => 2,
        Err(_) => 1,
    };
    CALLS.with_borrow_mut(|calls| {
        let index = calls.iter().position(|row| row[0] == 0).unwrap();
        calls[index] = [
            id,
            stamp(start),
            stamp(end),
            stamp(now),
            stamp(returned),
            code,
        ];
    });
}

pub(super) fn cause(id: u64, returned: &DomainError, cleanup: &DomainError) {
    let wait = |error: &DomainError| {
        u64::from(
            error.code() == ErrorCode::SubmitFailed
                && error.context_value(ContextKey::Command) == Some("wait"),
        )
    };
    EVIDENCE
        .with_borrow_mut(|ev| ev.causes[id as usize - 20] = [id, wait(returned), wait(cleanup)]);
}

pub(super) fn late(error: &DomainError) {
    EVIDENCE.with_borrow_mut(|ev| {
        ev.late = error.code() == ErrorCode::SubmitFailed
            && error.context_value(ContextKey::Command) == Some("submit")
    });
}

pub(super) fn retry(ticket: u64, budget: Duration, elapsed: Duration, sent: Duration) {
    let mut rows = RETRIES.get();
    let n = RETRY_COUNT.get();
    rows[n] = [
        ticket,
        budget.as_nanos() as u64,
        elapsed.as_nanos() as u64,
        sent.as_nanos() as u64,
    ];
    RETRIES.set(rows);
    RETRY_COUNT.set(n + 1);
}

fn ack(code: u8) {
    let mut rows = ACK.get();
    let n = ACK_COUNT.get();
    rows[n] = code;
    ACK.set(rows);
    ACK_COUNT.set(n + 1);
}

pub(super) fn witness(args: std::fmt::Arguments<'_>) {
    JOURNAL.with(|slot| {
        let mut file = slot.borrow_mut();
        let Some(file) = file.as_mut() else {
            return;
        };
        let mut bytes = [0; 1024];
        let mut row = io::Cursor::new(&mut bytes[..]);
        writeln!(row, "{args}").expect("bounded witness");
        let count = row.position() as usize;
        assert!(file.stream_position().unwrap() + count as u64 <= 16384);
        file.write_all(&bytes[..count])
            .expect("mandatory owner witness");
    });
}

fn remember(phase: &'static str, error: &io::Error) {
    if STREAM_FAILURE.get().is_none() {
        STREAM_FAILURE.set(Some((phase, error.kind())));
    }
}

pub(super) fn emit(stderr: bool, args: std::fmt::Arguments<'_>) -> io::Result<()> {
    let mut bytes = [0; 4096];
    let mut row = io::Cursor::new(&mut bytes[..]);
    writeln!(row, "{args}")?;
    let len = row.position() as usize;
    let data = &bytes[..len];
    let fault = FAULT.get();
    let cut = ARMED.get()
        && (fault == "both" || (stderr && fault == "err") || (!stderr && fault == "out"));
    let mut stats = DELIVERY.get();
    let item = &mut stats[usize::from(stderr)];
    let start = item.offered;
    item.offered += len as u64;
    let result = if cut {
        BROKEN.with(|slot| slot.borrow_mut().as_mut().unwrap().write(data))
    } else if stderr {
        io::stderr().lock().write(data)
    } else {
        io::stdout().lock().write(data)
    };
    let sent = result.as_ref().copied().unwrap_or(0);
    EVIDENCE.with_borrow_mut(|ev| {
        let index = usize::from(stderr);
        ev.streams[index].update(&data[..sent]);
        if sent != len && item.first_gap.is_none() {
            ev.gaps[index] = [start, len as u64, sent as u64];
        }
    });
    if stderr && HANDOFF.get() {
        SEGMENTS.with_borrow_mut(|ev| {
            ev.stderr[ev.sent] = [
                start,
                len as u64,
                sent as u64,
                result
                    .as_ref()
                    .err()
                    .and_then(io::Error::raw_os_error)
                    .unwrap_or(0) as u64,
            ];
            ev.sent += 1;
        });
    }
    item.written += sent as u64;
    if sent != len {
        item.first_gap.get_or_insert(start + sent as u64);
    }
    DELIVERY.set(stats);
    result?;
    if sent != len {
        return Err(io::ErrorKind::WriteZero.into());
    }
    Ok(())
}

pub(super) fn report(args: std::fmt::Arguments<'_>) {
    if let Err(error) = emit(false, args) {
        remember("stdout", &error);
    }
}

pub(super) fn natural() -> bool {
    FAULT.get() == "natural"
}

// The expired case only sends while holding the ticket. Consume the two
// answers after invalidation. A missing answer can never postpone retirement.
pub(super) fn checkpoint(label: &'static str) -> io::Result<()> {
    checkpoint_before(label, None)
}

pub(super) fn checkpoint_before(
    label: &'static str,
    owner_deadline: Option<Instant>,
) -> io::Result<()> {
    let attempt = ATTEMPTS.get() + 1;
    ATTEMPTS.set(attempt);
    ORDER
        .with_borrow_mut(|order| order.points[usize::from(attempt - 1)][0] = stamp(Instant::now()));
    let send = emit(
        false,
        format_args!("checkpoint={label} owner={:?}", std::thread::current().id()),
    );
    if let Err(ref error) = send {
        remember(label, error);
    }
    FIFO.with_borrow_mut(|fifo| {
        let row = &mut fifo[usize::from(attempt - 1)];
        row[..4].copy_from_slice(&[
            u64::from(attempt),
            DELIVERY.get()[0].written,
            u64::from(send.is_ok()),
            u64::from(matches!(attempt, 5 | 6)),
        ]);
    });
    send?;
    if !HANDOFF.get() || matches!(attempt, 5 | 6) || LATCH.get() {
        return Ok(());
    }
    reply(attempt, label, owner_deadline)
}

fn reply(point: u8, label: &'static str, owner_deadline: Option<Instant>) -> io::Result<()> {
    let begin = Instant::now();
    let limit = begin.checked_add(Duration::from_millis(100)).unwrap();
    let deadline = owner_deadline.map_or(limit, |value| value.min(limit));
    let record = |code: u8| {
        let read = ACK_COUNT.get() as u64 + 1;
        let origin = if matches!(code, 1 | 3) { read } else { 0 };
        FIFO.with_borrow_mut(|fifo| {
            fifo[usize::from(point - 1)][4..].copy_from_slice(&[
                read,
                origin,
                u64::from(code),
                stamp(begin),
                stamp(deadline),
                stamp(Instant::now()),
            ]);
        });
        self::ack(code);
    };
    let mut ack = [0u8];
    let error = loop {
        let sample = Instant::now();
        ORDER.with_borrow_mut(|order| {
            let row = &mut order.points[usize::from(point - 1)];
            if sample >= deadline {
                row[2] = stamp(sample);
            } else {
                row[1] = stamp(sample);
                row[3] = row[3].checked_add(1).unwrap();
            }
        });
        if sample >= deadline {
            break io::Error::from(io::ErrorKind::TimedOut);
        }
        match io::stdin().read(&mut ack) {
            Ok(1) if ack[0] == b'+' => {
                record(1);
                return Ok(());
            }
            Ok(0) => break io::Error::from(io::ErrorKind::UnexpectedEof),
            Ok(_) => break io::Error::from(io::ErrorKind::InvalidData),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                std::thread::yield_now()
            }
            Err(error) => break error,
        }
    };
    record(match error.kind() {
        io::ErrorKind::UnexpectedEof => 2,
        io::ErrorKind::InvalidData => 3,
        io::ErrorKind::TimedOut => 4,
        _ => 5,
    });
    remember(label, &error);
    LATCH.set(true);
    Err(error)
}

pub(super) fn expired_replies() {
    ORDER.with_borrow_mut(|order| order.settled = stamp(Instant::now()));
    if HANDOFF.get()
        && !LATCH.get()
        && STREAM_FAILURE.get().is_none()
        && reply(5, "held", None).is_ok()
    {
        let _ = reply(6, "handoff", None);
    }
}

pub(super) fn pressure() {
    ARMED.set(true);
    if FAULT.get() != "congest" {
        return;
    }
    let block = [b'x'; 8192];
    let mut counts = PRESSURE.get();
    counts[0] += 128 * block.len();
    for _ in 0..128 {
        match io::stderr().write(&block) {
            Ok(n) if n > 0 => {
                counts[1] += n;
                if n == block.len() {
                    continue;
                }
            }
            Err(error) => remember("congest", &error),
            _ => remember("congest", &io::ErrorKind::WriteZero.into()),
        }
        if counts[2] == 0 {
            counts[2] = counts[1] + 1;
        }
        break;
    }
    SEGMENTS.with_borrow_mut(|ev| {
        ev.pressure[counts[0] / 1048576 - 1] = (counts[1] - PRESSURE.get()[1]) as u64;
    });
    PRESSURE.set(counts);
}

pub(super) fn held(fields: [u64; 6], first: Option<(&'static str, io::ErrorKind)>) {
    SEGMENTS.with_borrow_mut(|ev| {
        let index = fields[2] as usize - 20;
        ev.cases[index] = fields;
        ev.first[index] = first;
    });
}

pub(super) fn mapped(elapsed: Duration) -> u64 {
    let ns = u64::try_from(elapsed.as_nanos()).unwrap();
    SEGMENTS.with_borrow_mut(|ev| ev.map_ns = ns);
    ns
}

pub(super) fn stack_sample(sample: u64) -> u64 {
    if HANDOFF.get() {
        SEGMENTS.with_borrow_mut(|ev| {
            ev.samples[ev.count] = sample;
            ev.count += 1;
        });
    }
    sample
}

fn supplement() {
    let mut bytes = [0u8; 16384];
    let mut row = io::Cursor::new(&mut bytes[80..]);
    SEGMENTS.with_borrow(|ev| {
        assert_eq!(ev.sent, 7);
        writeln!(row, "cases={:?}", ev.cases).unwrap();
        for first in ev.first {
            writeln!(row, "first={first:?}").unwrap();
        }
        writeln!(row, "stderr={:?}", ev.stderr).unwrap();
        writeln!(row, "pressure={:?}", ev.pressure).unwrap();
        writeln!(row, "map={}", ev.map_ns).unwrap();
        writeln!(row, "stack={:?}", ev.samples).unwrap();
    });
    ORDER.with_borrow(|order| {
        writeln!(row, "points={:?}", order.points).unwrap();
        writeln!(row, "settled={}", order.settled).unwrap();
    });
    writeln!(row, "end=7/3/8").unwrap();
    let end = 80 + row.position() as usize;
    bytes[..8].copy_from_slice(b"OWNER004");
    bytes[8..16].copy_from_slice(&(end as u64).to_le_bytes());
    EVIDENCE.with_borrow(|ev| bytes[16..48].copy_from_slice(&ev.source));
    let mut hash = Sha256::new();
    hash.update(&bytes[..48]);
    hash.update(&bytes[80..end]);
    bytes[48..80].copy_from_slice(&hash.finalize());
    EXTRA.with_borrow_mut(|slot| {
        let mut file = slot.take().unwrap();
        file.write_all(&bytes).unwrap();
        file.sync_all().unwrap();
    });
}

pub(super) fn finish(fresh: u64) {
    supplement();
    PROOF.with(|slot| {
        if let Some(file) = slot.borrow_mut().take() {
            // Final record binds this ledger to the number of retries and
            // the owner tail. The negative control uses a real read-only FD.
            let mut file = file;
            if FAULT.get() == "proof-fail" {
                file = File::open("owner.proof").unwrap();
            }
            let mut tail = [0u8; 128];
            tail[..8].copy_from_slice(&(PROOF_COUNT.get() as u64).to_le_bytes());
            tail[8..16].copy_from_slice(&(RETRY_COUNT.get() as u64).to_le_bytes());
            if let Err(err) = file.write_all(&tail) {
                remember("proof", &err);
                witness(format_args!("proof_failed={:?}", err.raw_os_error()));
                return;
            }
            assert_eq!(PROOF_COUNT.get(), 636);
            file.seek(io::SeekFrom::Start(82752)).unwrap();
            EVIDENCE.with_borrow(|ev| {
                assert_eq!(ev.keys, 19);
                let mut hash = Sha256::new();
                hash.update(tail);
                for descriptor in ev.descriptors {
                    hash.update(descriptor);
                    file.write_all(&descriptor).unwrap();
                }
                let digest = hash.finalize();
                let mut trailer = [0; 128];
                trailer[..32].copy_from_slice(&ev.source);
                trailer[32..64].copy_from_slice(&digest);
                file.write_all(&trailer).unwrap();
                witness(format_args!("commitment={digest:x} length=83264"));
            });
            file.set_len(83264).unwrap();
            file.sync_all().unwrap();
        }
    });
    witness(format_args!(
        "proof={} retries={} ack={:?} owner={:?}",
        PROOF_COUNT.get(),
        RETRY_COUNT.get(),
        ACK.get(),
        std::thread::current().id()
    ));
    CALLS.with_borrow(|calls| {
        for [id, start, deadline, begin, end, result] in calls {
            witness(format_args!("call={id} start={start} deadline={deadline} begin={begin} end={end} result={result}"));
        }
    });
    FIFO.with_borrow(|fifo| {
        for row in fifo {
            witness(format_args!("fifo={row:?}"));
        }
    });
    EVIDENCE.with_borrow(|ev| {
        for i in 0..2 {
            let digest = ev.streams[i].clone().finalize();
            witness(format_args!(
                "delivery={i} gap={:?} sha={digest:x}",
                ev.gaps[i]
            ));
        }
        witness(format_args!("causes={:?} submit={}", ev.causes, ev.late));
    });
    for [id, budget, elapsed, sent] in RETRIES.get() {
        witness(format_args!(
            "retry id={id} budget={budget} elapsed={elapsed} sent={sent}"
        ));
    }
    let [offered, written, gap] = PRESSURE.get();
    witness(format_args!(
        "congestion={offered} written={written} first_gap={:?}",
        gap.checked_sub(1)
    ));
    if FAULT.get() == "limit" {
        let block = [b'x'; 8192];
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut sent = 0;
        while sent <= 16 * 1024 * 1024 && Instant::now() < deadline {
            match io::stderr().write(&block) {
                Ok(0) => break,
                Ok(n) => sent += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => std::thread::yield_now(),
                Err(err) => {
                    remember("limit", &err);
                    break;
                }
            }
        }
        witness(format_args!("pressure_bytes={sent}"));
    }
    for (stream, item) in DELIVERY.get().into_iter().enumerate() {
        witness(format_args!(
            "fixture_stream={stream} offered={} written={} first_gap={:?}",
            item.offered, item.written, item.first_gap
        ));
    }
    let (original, returned, cleanup, late) = EVIDENCE.with_borrow(|ev| {
        let first = ev.causes.iter().all(|row| row[1] == 1);
        let second = ev.causes.iter().all(|row| row[2] == 1);
        (
            if first { "timeout" } else { "unknown" },
            if first { "wait" } else { "unknown" },
            if second { "wait" } else { "unknown" },
            if ev.late { "submit" } else { "unknown" },
        )
    });
    witness(format_args!(
        "end checkpoints={} transport={:?} original={original} returned={returned} cleanup={cleanup} late={late} retained=0 dropped=1 fresh={fresh}",
        ATTEMPTS.get(),
        STREAM_FAILURE.get()
    ));
    close_journal();
}

fn close_journal() {
    JOURNAL.with(|slot| {
        let mut file = slot.borrow_mut().take().unwrap();
        let size = file.stream_position().unwrap();
        file.set_len(size).unwrap();
        file.sync_all().unwrap();
    });
}

pub(super) fn check_storage() {
    use super::capacity::measure;
    let tls = size_of::<RefCell<Option<File>>>()
        + size_of::<Cell<usize>>() * 3
        + size_of::<Cell<[[u64; 4]; 9]>>()
        + size_of::<Cell<[u8; 8]>>()
        + size_of::<Cell<[usize; 3]>>()
        + size_of::<Cell<bool>>() * 2
        + size_of::<Cell<[Delivery; 2]>>()
        + size_of::<Cell<&str>>()
        + 2 * size_of::<RefCell<Option<File>>>()
        + size_of::<Cell<u8>>()
        + size_of::<Cell<Option<(&str, io::ErrorKind)>>>()
        + size_of::<Cell<bool>>()
        + 2 * (size_of::<RefCell<[[u8; 128]; 8]>>() - 1024);
    measure::<u8>("transport", tls);
    measure::<u8>("prewrite", 16384);
    measure::<u8>("witness", 1024);
    measure::<u8>("emit", 4096);
    measure::<u8>("pressure", 8192);
}
