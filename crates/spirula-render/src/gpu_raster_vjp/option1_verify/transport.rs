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
            Ok(1) if ack[0] == b'+' => return Ok(()),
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
    for _ in 0..128 {
        if let Err(error) = io::stderr().write_all(&block) {
            remember("congest", &error);
            return;
        }
    }
}

pub(super) fn finish(fresh: u64) {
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
    let tls = size_of::<Cell<bool>>() * 2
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
