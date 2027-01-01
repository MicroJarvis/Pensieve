//! Real Metal, one process owner. The last ASCII token has no trailing whitespace.
use super::*;
use pensieve_brush::BrushPly;
use pensieve_core::Cancellation;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Budget, Gpu, Source};
use pensieve_io::ply::{DecodeError, PlyBatch};
use pensieve_io::sog::{self, SogVersion, SogWriteOptions};
use pensieve_scene::StablePointId;
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

const OLD: AssetId = AssetId(11);
const NEW: AssetId = AssetId(12);
const N: usize = BATCH_ROWS * 5 + 1;
const LIMIT: u64 = 32 << 20;
const WAIT: Duration = Duration::from_secs(15);

#[test]
fn point_budget_failures_are_gpu_budget_diagnostics() {
    let error = LoadError::from(AssetError::PointBudget(pensieve_gpu::BudgetError::Points {
        used: 90,
        requested: 20,
        limit: 100,
    }));
    assert!(matches!(
        error,
        LoadError::Budget {
            resource: "GPU",
            detail: pensieve_gpu::OverBudget {
                requested: 20,
                available: 10,
                limit: 100,
            }
        }
    ));
}

fn fixture(n: usize) -> String {
    let mut s = format!("ply\nformat ascii 1.0\nelement vertex {n}\n");
    for field in
        "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
            .split_whitespace()
    {
        s.push_str(&format!("property float {field}\n"));
    }
    s.push_str("end_header");
    for i in 0..n {
        s.push_str(&format!("\n{i} 2 3 1 0 0 0 -1 -2 -3 -4 5 6 7"));
    }
    s
}

fn sog_upload_batches_preserve_4097_rows_for_both_versions(gpu: &Gpu) {
    let root = tempfile::tempdir().unwrap();
    let n = BATCH_ROWS + 1;
    let mut transforms = Vec::with_capacity(n * 10);
    let mut sh = Vec::with_capacity(n * 3);
    let mut opacity = Vec::with_capacity(n);
    for i in 0..n {
        transforms.extend_from_slice(&[i as f32, 2., 3., 1., 0., 0., 0., -1., -2., -3.]);
        sh.extend_from_slice(&[0.1, 0.2, 0.3]);
        opacity.push(-0.5);
    }
    let model = PackedGaussians::from_parts(n, 1, transforms, sh, opacity).unwrap();
    for (offset, version) in [(101, SogVersion::V2), (102, SogVersion::V3)] {
        let path = root.path().join(format!("rows-{version:?}.sog"));
        sog::write(
            &path,
            &model,
            SogWriteOptions { version },
            &Cancellation::default(),
        )
        .unwrap();
        let id = AssetId(offset);
        let job = Load::start_sog(gpu.asset_store(), id, path, Duration::ZERO).unwrap();
        let loaded = wait(&job).unwrap();
        assert_eq!(loaded.asset, id);
        let points = gpu.asset_store().get(id).unwrap();
        assert_eq!(points.points().last_issued(), n as u64);
        for (index, expected) in [
            (0, 0.),
            (BATCH_ROWS - 1, (BATCH_ROWS - 1) as f32),
            (BATCH_ROWS, BATCH_ROWS as f32),
        ] {
            let row = points.points().parameters().point(index).unwrap();
            assert!((row.position[0] - expected).abs() < 0.25);
            assert_eq!(row.sh[0], [0.1, 0.2, 0.3]);
        }
        gpu.release_asset(id).unwrap();
        drop(points);
        assert!(gpu.asset_store().get(id).is_none());
    }
}

fn wait(job: &Load) -> Result<PointVersion, LoadError> {
    let start = Instant::now();
    loop {
        let p = job.progress();
        if let Some(result) = &p.result {
            eprintln!("terminal {p:?}");
            assert!(!job.cancel());
            return result.clone();
        }
        assert!(start.elapsed() < WAIT, "stuck {p:?}");
        thread::sleep(Duration::from_millis(1));
    }
}

fn balance(gpu: &Gpu) -> [(u64, u64); 2] {
    let store = gpu.asset_store();
    [store.cpu_ledger(), gpu.ledger()].map(|l| {
        let s = l.snapshot();
        (s.reserved, s.active)
    })
}

fn start(gpu: &Gpu, path: &Path, id: AssetId) -> Load {
    Load::start(gpu.asset_store(), id, path.into(), BrushPly, Duration::ZERO).unwrap()
}

fn intact(gpu: &Gpu, baseline: [(u64, u64); 2]) {
    assert_eq!(balance(gpu), baseline);
    assert!(matches!(
        gpu.asset_status(NEW),
        Err(AssetError::Missing(NEW))
    ));
    assert!(gpu.asset_store().get(NEW).is_none());
    if baseline[0].1 != 0 {
        let old = gpu.asset_store().get(OLD).unwrap();
        assert_eq!(
            old.points().parameters().point(1).unwrap().position,
            &[1., 2., 3.]
        );
        assert_eq!(gpu.asset_status(OLD).unwrap().bytes, 112);
    }
}

fn reopen(gpu: &mut Gpu, path: &Path, baseline: [(u64, u64); 2]) {
    intact(gpu, baseline);
    let v = wait(&start(gpu, path, NEW)).unwrap();
    let host = gpu.asset_store().get(NEW).unwrap();
    let points = host.points();
    assert_eq!(points.last_issued(), N as u64);
    for i in 0..N {
        assert_eq!(
            points.point_at(v, i).unwrap().id,
            StablePointId(i as u64 + 1)
        );
        let row = points.parameters().point(i).unwrap();
        assert_eq!(row.position[0], i as f32);
        assert_eq!(row.sh, &[[5., 6., 7.]]);
    }
    let status = gpu.asset_status(NEW).unwrap();
    assert_eq!((status.bytes, status.pending), (56 * N as u64, 0));
    gpu.release_asset(NEW).unwrap();
    assert!(balance(gpu)[0].1 > baseline[0].1); // a reader still pins CPU data
    drop(host);
    intact(gpu, baseline);
    eprintln!("reopen verified rows={N} CPU/GPU baseline={baseline:?}");
}

// Stall exactly one worker, with bounded waits even if a regression skips a callback.
struct Gate {
    entered: mpsc::Sender<()>,
    resume: Mutex<mpsc::Receiver<()>>,
    once: AtomicBool,
}

impl Gate {
    fn new() -> (Self, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (entered, rx) = mpsc::channel();
        let (go, resume) = mpsc::channel();
        (
            Self {
                entered,
                resume: Mutex::new(resume),
                once: AtomicBool::new(false),
            },
            rx,
            go,
        )
    }
    fn stop(&self) {
        if !self.once.swap(true, Ordering::SeqCst) {
            self.entered.send(()).unwrap();
            self.resume.lock().unwrap().recv_timeout(WAIT).unwrap();
        }
    }
}

impl PlyDecoder for Gate {
    fn decode(&self, batch: PlyBatch<'_>) -> Result<PackedGaussians, DecodeError> {
        assert!(rayon::current_thread_index().is_some());
        eprintln!(
            "active Rayon decoder worker={:?}",
            rayon::current_thread_index()
        );
        self.stop();
        BrushPly.decode(batch)
    }
}

#[test]
fn cancellation_failures_and_publication_on_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let mut gpu = Gpu::register_with_budgets(handles, Budget::Custom(LIMIT), LIMIT).unwrap();
    let store = gpu.asset_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same file.ply");
    let data = fixture(N);
    fs::write(&path, &data).unwrap();
    let empty = [(0, 0); 2];
    sog_upload_batches_preserve_4097_rows_for_both_versions(&gpu);

    for (resource, ledger) in [
        ("CPU", store.cpu_ledger().clone()),
        ("GPU", gpu.ledger().clone()),
    ] {
        let hold = ledger.reserve(LIMIT - 1).unwrap();
        let before = balance(&gpu);
        let creates = gpu.ledger().snapshot().create_calls;
        let job = start(&gpu, &path, NEW);
        let error = wait(&job).unwrap_err();
        let text = error.to_string();
        eprintln!("{text}");
        assert!(text.contains(resource) && text.contains("1 available") && text.contains("raise"));
        assert_eq!(job.progress().converted, 0);
        assert!(job.progress().bytes < 1024);
        assert_eq!(gpu.ledger().snapshot().create_calls, creates);
        intact(&gpu, before);
        drop(hold);
        reopen(&mut gpu, &path, empty);
    }

    // A cancelled outstanding submission on an otherwise empty ledger.
    let (gate, rx, go) = Gate::new();
    let job = Load::spawn(
        store.clone(),
        NEW,
        path.clone(),
        BrushPly,
        Duration::ZERO,
        move |event| {
            if event == Event::Submitted {
                gate.stop();
            }
            Ok(())
        },
    )
    .unwrap();
    rx.recv_timeout(WAIT).unwrap();
    assert!(job.progress().in_flight && job.cancel());
    let charged = balance(&gpu);
    assert!(charged[0].0 > 0 && charged[1].0 > 0 && charged[1].1 > 0);
    eprintln!("cancel after submit CPU/GPU={charged:?}");
    go.send(()).unwrap();
    assert_eq!(wait(&job), Err(LoadError::Cancelled));
    reopen(&mut gpu, &path, empty);

    let old = dir.path().join("existing.ply");
    fs::write(&old, fixture(2)).unwrap();
    wait(&start(&gpu, &old, OLD)).unwrap();
    let cpu = store.cpu_ledger().reserve(77).unwrap();
    let device = gpu.ledger().reserve(99).unwrap();
    let baseline = balance(&gpu);
    let prior = store.get(OLD).unwrap();
    assert!(matches!(
        wait(&start(&gpu, &path, OLD)),
        Err(LoadError::Upload(_))
    ));
    assert!(Arc::ptr_eq(&prior, &store.get(OLD).unwrap()));

    // Both an actual pending Tokio timer and an active Rayon callback.
    let job = Load::start(
        store.clone(),
        NEW,
        path.clone(),
        BrushPly,
        Duration::from_secs(60),
    )
    .unwrap();
    let began = Instant::now();
    while job.progress().points == 0 {
        assert!(began.elapsed() < WAIT);
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(job.progress().stage, Stage::Reading);
    eprintln!("cancel slow read {:?}", job.progress());
    assert!(job.cancel() && !job.cancel());
    assert_eq!(wait(&job), Err(LoadError::Cancelled));
    reopen(&mut gpu, &path, baseline);
    let (gate, rx, go) = Gate::new();
    let job = Load::start(store.clone(), NEW, path.clone(), gate, Duration::ZERO).unwrap();
    rx.recv_timeout(WAIT).unwrap();
    assert_eq!(job.progress().stage, Stage::Converting);
    eprintln!("cancel conversion {:?}", job.progress());
    assert!(job.cancel());
    go.send(()).unwrap();
    assert_eq!(wait(&job), Err(LoadError::Cancelled));
    reopen(&mut gpu, &path, baseline);

    // Force a full queue while the first actual GPU submission is outstanding.
    for fail in [false, true] {
        let (gate, rx, go) = Gate::new();
        let (tx, full) = mpsc::channel();
        let job = Load::spawn(
            store.clone(),
            NEW,
            path.clone(),
            BrushPly,
            Duration::ZERO,
            move |event| {
                if event == Event::Full {
                    tx.send(()).unwrap();
                }
                if event == Event::Submitted {
                    gate.stop();
                    if fail {
                        return Err(LoadError::Upload("injected after submission".into()));
                    }
                }
                Ok(())
            },
        )
        .unwrap();
        rx.recv_timeout(WAIT).unwrap();
        full.recv_timeout(WAIT).unwrap();
        let p = job.progress();
        assert!(p.in_flight && p.backpressure > 0 && p.converted <= (QUEUE + 2) * BATCH_ROWS);
        eprintln!("backpressure fail={fail} {p:?}");
        assert!(store.get(NEW).is_none());
        if !fail {
            assert!(job.cancel());
        }
        go.send(()).unwrap();
        let err = wait(&job).unwrap_err();
        if fail {
            assert!(matches!(err, LoadError::Upload(_)));
        } else {
            assert_eq!(err, LoadError::Cancelled);
        }
        reopen(&mut gpu, &path, baseline);
    }

    // Truncate under a real read. Then damage the last row after several valid batches.
    let target = path.clone();
    let job = Load::spawn(
        store.clone(),
        NEW,
        path.clone(),
        BrushPly,
        Duration::ZERO,
        move |event| {
            if event == Event::Read {
                fs::File::create(&target)?;
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(matches!(wait(&job), Err(LoadError::Read(_))));
    fs::write(&path, &data).unwrap();
    reopen(&mut gpu, &path, baseline);
    fs::write(&path, format!("{}NaN", &data[..data.len() - 1])).unwrap();
    let job = start(&gpu, &path, NEW);
    assert!(matches!(wait(&job), Err(LoadError::Ply(_))));
    assert!(job.progress().uploaded > 0);
    fs::write(&path, &data).unwrap();
    reopen(&mut gpu, &path, baseline);

    // Deterministic cancel at the last boundary plus live races with the commit.
    for round in 0..4 {
        let (gate, rx, go) = Gate::new();
        let job = Load::spawn(
            store.clone(),
            NEW,
            path.clone(),
            BrushPly,
            Duration::ZERO,
            move |e| {
                if e == Event::Publish {
                    gate.stop();
                }
                Ok(())
            },
        )
        .unwrap();
        rx.recv_timeout(WAIT).unwrap();
        assert_eq!(job.progress().uploaded, N);
        assert!(store.get(NEW).is_none());
        if round == 0 {
            assert!(job.cancel());
        }
        go.send(()).unwrap();
        if round == 3 {
            let start = Instant::now();
            while store.get(NEW).is_none() {
                assert!(start.elapsed() < WAIT);
                thread::yield_now();
            }
        }
        let won = round == 0 || job.cancel();
        eprintln!("publication race round={round} cancellation_won={won}");
        let result = wait(&job);
        assert_eq!(won, result == Err(LoadError::Cancelled));
        assert_eq!(store.get(NEW).is_some(), !won);
        if !won {
            result.unwrap();
            gpu.release_asset(NEW).unwrap();
        }
        reopen(&mut gpu, &path, baseline);
    }
    assert!(Arc::ptr_eq(&prior, &store.get(OLD).unwrap()));
    // A second writer can win the ID between admission and publication.
    let (gate, rx, go) = Gate::new();
    let slow = Load::spawn(
        store.clone(),
        NEW,
        path.clone(),
        BrushPly,
        Duration::ZERO,
        move |event| {
            if event == Event::Publish {
                gate.stop();
            }
            Ok(())
        },
    )
    .unwrap();
    rx.recv_timeout(WAIT).unwrap();
    wait(&start(&gpu, &old, NEW)).unwrap();
    let winner = store.get(NEW).unwrap();
    go.send(()).unwrap();
    assert!(matches!(wait(&slow), Err(LoadError::Upload(_))));
    assert!(Arc::ptr_eq(&winner, &store.get(NEW).unwrap()));
    assert_eq!(winner.points().last_issued(), 2);
    drop(winner);
    gpu.release_asset(NEW).unwrap();
    reopen(&mut gpu, &path, baseline);
    drop((prior, cpu, device));
    gpu.release_asset(OLD).unwrap();
    intact(&gpu, empty);
    eprintln!(
        "PASS publication, cancellation, faults, budgets, final CPU/GPU={:?}",
        balance(&gpu)
    );
}
