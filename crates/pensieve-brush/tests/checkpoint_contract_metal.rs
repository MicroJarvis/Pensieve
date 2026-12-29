//! One process, one Existing import. Project-authored synthetic-128 data only.
#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    dataset::{Dataset, Prefetch},
};
use pensieve_brush::{BrushLoader, BrushViewer, StepBoundary};
use pensieve_engine::{
    PackedGaussians, StepReport,
    checkpoint::*,
    retrain::{Plane, Schedule},
};
use pensieve_gpu::{Gpu, Source};
use pensieve_io::dataset::View;
use pollster::block_on;

#[path = "checkpoint_contract_metal/controls.rs"]
mod controls;
#[path = "checkpoint_contract_metal/fixture.rs"]
mod fixture;
#[path = "checkpoint_contract_metal/trace.rs"]
mod trace;
use fixture::{Fixture, model};
use trace::{Bytes, blocks};

const STEPS: u32 = 8;
const START: Cursor = Cursor {
    seed: 128,
    position: 0,
};

fn queue(f: &Fixture, cursor: Cursor) -> Prefetch {
    f.data.prefetch(cursor, 2, Box::new(BrushLoader)).unwrap()
}

fn ledger(gpu: &Gpu) {
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let g = gpu.ledger().snapshot();
    let totals = [h.active, h.reserved, g.active, g.reserved];
    println!(
        "RELEASE host_active={} host_reserved={} gpu_active={} gpu_reserved={}",
        totals[0], totals[1], totals[2], totals[3]
    );
    assert_eq!(totals, [0; 4]);
}

fn exercise(mut gate: StepBoundary<'_>, run: char, first: &mut Option<Snapshot>) -> Vec<Bytes> {
    let mut records = Vec::new();
    let path = gate.contract().path;
    println!("RUN {run} {:?}", gate.contract());
    assert_eq!(gate.flush(), Err(Rejection::NotReady));
    controls::barrier(&gate, first.as_ref(), Rejection::NotReady);
    let mut previous = model().transforms().to_vec();
    for step in 1..=STEPS {
        let id = gate.begin_step().unwrap();
        controls::barrier(&gate, first.as_ref(), Rejection::InStep);
        assert_eq!(gate.begin_step(), Err(Rejection::InStep));
        assert_eq!(gate.flush(), Err(Rejection::InStep));
        let (report, input) = gate.audited_step().unwrap();
        assert_eq!(input.len(), if path == Path::Photo { 4 } else { 7 });
        assert_eq!(report.step, step);
        assert!(report.loss.is_finite() && report.visible > 0);
        assert_eq!(report.sample, id);
        assert_eq!(
            report.rates,
            gate.contract().schedule.rates(step - 1).unwrap()
        );
        controls::barrier(&gate, first.as_ref(), Rejection::Unflushed);
        gate.flush().unwrap();
        let s = gate.capture().unwrap();
        gate.preflight(&s).unwrap();
        assert_eq!(s.manifest.step, step);
        assert_ne!(s.model.transforms(), previous);
        previous = s.model.transforms().to_vec();
        for plane in s.adam.first.iter().chain(&s.adam.second) {
            assert!(plane.values.iter().any(|&v| v != 0.));
        }
        if first.is_none() {
            *first = Some(s.clone());
        }
        if step == 1 && run == 'A' {
            controls::matrix(&gate, &s);
        }
        if step > 1 {
            gate.preflight(first.as_ref().unwrap()).unwrap();
        }
        #[cfg(feature = "internal-training")]
        if path == Path::Internal {
            assert_eq!(s.model.len(), if step < 4 { 4 } else { 5 });
            assert_eq!(gate.refinement().is_some(), step >= 4);
            if step == 4 {
                let r = gate.refinement().unwrap();
                let event = r.event();
                assert_eq!(event.splits.len(), 1);
                r.after().verify_parameters(&s.model).unwrap();
                assert_eq!(s.manifest.ids, r.after().ids);
                println!(
                    "REFINE {run} step={step} n={}->{} ids={:?}->{:?} split={:?} order={:?}",
                    r.before().ids.len(),
                    r.after().ids.len(),
                    r.before().ids,
                    r.after().ids,
                    event.splits,
                    event.order
                );
                controls::matrix(&gate, &s);
            }
        }
        println!(
            "STEP {run} {path:?} {step} sample={} ids={:?} loss={:08x} rates={:?} visible={} cursor={}",
            id.0,
            s.manifest.ids,
            report.loss.to_bits(),
            report.rates,
            report.visible,
            s.manifest.cursor
        );
        records.push(trace::record(&s, report, input));
    }
    assert_eq!(gate.begin_step(), Err(Rejection::Step));
    records
}

fn run(
    gpu: &Gpu,
    brush: &BrushViewer,
    f: &Fixture,
    path: Path,
    run: char,
    first: &mut Option<Snapshot>,
) -> Vec<Bytes> {
    let initial = TrainingConfig::default().rates;
    let schedule = Schedule {
        initial,
        steps: STEPS,
        position_end: if path == Path::Photo {
            initial.position
        } else {
            1e-6
        },
    };
    if path == Path::Photo {
        let mut trainer = brush.photo_trainer(f.binding.run, model().into()).unwrap();
        let gate = trainer
            .step_boundary(gpu, f.binding.clone(), &f.views, schedule)
            .unwrap();
        return exercise(gate, run, first);
    }
    let mut trainer = brush.fixed_trainer(model(), schedule).unwrap();
    let initial = trainer.checkpoint().unwrap();
    assert!(initial.adam.is_none());
    assert!(
        initial
            .statistics
            .iter()
            .flat_map(|p| &p.values)
            .all(|&x| x == 0.)
    );
    let mut ahead = queue(f, START);
    ahead.next().unwrap().unwrap();
    assert!(matches!(
        trainer.step_boundary(gpu, f.binding.clone(), &mut ahead),
        Err(Rejection::OutOfSync)
    ));
    ahead.cancel().unwrap();
    assert_eq!(trainer.completed(), 0);
    if let Some(snapshot) = first.as_ref() {
        controls::drift(gpu, f, &mut trainer, snapshot);
    }
    let mut feed = queue(f, START);
    #[cfg(feature = "internal-training")]
    let records = exercise(
        trainer
            .synthetic_split_boundary(gpu, f.binding.clone(), &mut feed, 4)
            .unwrap(),
        run,
        first,
    );
    #[cfg(not(feature = "internal-training"))]
    let records = {
        use pensieve_application::retrain::{Destination, RunStore};
        use pensieve_core::{AssetId, TrainingRunId};
        let root = tempfile::tempdir().unwrap();
        let store = RunStore::open(root.path(), gpu, brush).unwrap();
        let mut source = store
            .create(
                Destination {
                    run: TrainingRunId(f.binding.run),
                    asset: AssetId(f.binding.asset),
                    schedule,
                },
                model(),
            )
            .unwrap();
        let result = exercise(
            source.step_boundary(f.binding.dataset, &mut feed).unwrap(),
            run,
            first,
        );
        assert_eq!(source.trainer().completed(), STEPS);
        let saved = source.save().unwrap();
        let resumed = store.restore(TrainingRunId(f.binding.run), STEPS).unwrap();
        assert_eq!(resumed.checkpoint_sha256().unwrap(), saved);
        if run == 'B' {
            controls::branch(gpu, f, &source, first.as_ref().unwrap());
        }
        result
    };
    let cursor = feed.cursor();
    assert_eq!(cursor.position, u64::from(STEPS));
    let mut restored = queue(f, cursor);
    for _ in 0..6 {
        let left = feed.next().unwrap().unwrap();
        let right = restored.next().unwrap().unwrap();
        assert_eq!(left.id, right.id);
        assert_eq!(left.batch.camera(), right.batch.camera());
        assert_eq!(left.batch.rgba(), right.batch.rgba());
    }
    println!("BARRIER {run} rejected=NotReady,InStep,Unflushed,OutOfSync ready={STEPS} rebuilt=6");
    records
}

#[test]
fn checkpoint_contract_metal() {
    controls::schema();
    let gpu = Gpu::register(
        block_on(
            block_on(Source::request(wgpu::Backends::METAL))
                .unwrap()
                .open(),
        )
        .unwrap(),
    )
    .unwrap();
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE {}", info.name);
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let f = fixture::fixture(32);
    let fixed = if cfg!(feature = "internal-training") {
        Path::Internal
    } else {
        Path::Fixed
    };
    for path in [fixed, Path::Photo] {
        let mut first = None;
        let a = run(&gpu, &brush, &f, path, 'A', &mut first);
        ledger(&gpu);
        let b = run(&gpu, &brush, &f, path, 'B', &mut first);
        ledger(&gpu);
        trace::compare(&format!("{path:?}"), &a, &b);
    }

    // Additional diagnosis on the weight-free path only. One raster tile
    // removes cross-workgroup accumulation, retaining the same update.
    #[cfg(not(feature = "internal-training"))]
    {
        let f = fixture::fixture(16);
        let mut first = None;
        let a = run(&gpu, &brush, &f, Path::Photo, 'C', &mut first);
        let b = run(&gpu, &brush, &f, Path::Photo, 'D', &mut first);
        trace::compare("SingleTile", &a, &b);
        assert!(a == b, "one-tile control differs");
    }

    ledger(&gpu);
}
