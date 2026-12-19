//! CPU fixture only. A blocked diagnostic never owns the submission deadline.
use super::*;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, Write};

#[derive(Clone, Copy, Default)]
struct Delivery {
    offered: u64,
    written: u64,
    first_gap: Option<u64>,
}

thread_local! {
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
        "intr",
        "early",
        "leak",
        "tail-first",
        "status-first",
        "natural",
        "proof-fail",
    ]
    .into_iter()
    .find(|name| *name == requested)
    .unwrap();
    FAULT.set(fault);
    let run: u32 = std::env::var("C16_RUN").unwrap().parse().unwrap();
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
    if fault == "early" {
        witness(format_args!("early no_owner=1"));
        close_journal();
        std::process::exit(73);
    }
}

// Only after returning from with_raster_window, outside all resource guards.
pub(super) fn proof(row: &[u64]) {
    assert_eq!(row.len(), 16);
    assert!(PROOF_COUNT.get() < 1024);
    let mut data = [0u8; 128];
    for (dst, word) in data.chunks_exact_mut(8).zip(row) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    PROOF.with(|slot| {
        slot.borrow_mut()
            .as_mut()
            .unwrap()
            .write_all(&data)
            .expect("independent ledger write")
    });
    PROOF_COUNT.set(PROOF_COUNT.get() + 1);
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
    let send = emit(
        false,
        format_args!("checkpoint={label} owner={:?}", std::thread::current().id()),
    );
    if let Err(ref error) = send {
        remember(label, error);
    }
    send?;
    if !HANDOFF.get() || matches!(attempt, 5 | 6) || LATCH.get() {
        return Ok(());
    }
    reply(label, owner_deadline)
}

fn reply(label: &'static str, owner_deadline: Option<Instant>) -> io::Result<()> {
    let limit = Instant::now() + Duration::from_millis(100);
    let deadline = owner_deadline.map_or(limit, |value| value.min(limit));
    let mut ack = [0u8];
    let error = loop {
        if Instant::now() >= deadline {
            break io::Error::from(io::ErrorKind::TimedOut);
        }
        match io::stdin().read(&mut ack) {
            Ok(1) if ack[0] == b'+' => {
                self::ack(1);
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
    self::ack(match error.kind() {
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
    if HANDOFF.get()
        && !LATCH.get()
        && STREAM_FAILURE.get().is_none()
        && reply("held", None).is_ok()
    {
        let _ = reply("handoff", None);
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
    PRESSURE.set(counts);
}

pub(super) fn finish(fresh: u64) {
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
            file.set_len(((PROOF_COUNT.get() + 1) * 128) as u64)
                .unwrap();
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
    witness(format_args!(
        "end checkpoints={} transport={:?} original=timeout returned=wait cleanup=wait late=submit retained=0 dropped=1 fresh={fresh}",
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
