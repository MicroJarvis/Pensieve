//! The parent never registers a GPU. Each child gets just a cut file in
//! its own directory. Only the parent has access to the reference trace.
#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    dataset::{Dataset, Prefetch, context::Inputs},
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
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    process::{self, Command},
};
use tempfile::TempDir;
#[path = "refine_sampler_metal/controls.rs"]
mod controls;
#[path = "../../pensieve-brush/tests/checkpoint_contract_metal/fixture.rs"]
mod fixture;
#[path = "refine_sampler_metal/probe.rs"]
mod probe;
#[path = "../../pensieve-brush/tests/checkpoint_contract_metal/trace.rs"]
mod trace;
use fixture::model;
use trace::Bytes;
const START: Cursor = Cursor {
    seed: 128,
    position: 0,
};
const STEPS: u32 = 8;

fn train(
    mut gate: StepBoundary<'_>,
    inputs: Inputs<'_>,
    mut probe: Option<probe::Probe>,
    cut: u32,
) {
    if cut != 0 {
        let bytes = fs::read("cut").unwrap();
        inputs.restore(&mut gate, &bytes, 5).unwrap();
        assert_eq!(gate.last_report().unwrap().step, cut);
        assert_eq!(inputs.capture(&gate).unwrap(), bytes);
        println!(
            "RESTORE178 cut={cut} length={} sha={:x}",
            bytes.len(),
            Sha256::digest(&bytes)
        );
        if cut == 4 && gate.contract().seed.is_some() {
            controls::reject(inputs, &mut gate, &bytes);
        }
    }
    let mut run = vec![];
    for step in cut + 1..=STEPS {
        let sample = gate.begin_step().unwrap();
        if let Some(p) = &mut probe {
            p.advance(step as usize, sample.0, gate.contract());
        }
        let (report, backward) = gate.audited_step().unwrap();
        assert_eq!((report.step, report.sample), (step, sample));
        assert!(report.visible > 0 && report.loss.is_finite());
        gate.flush().unwrap();
        let state = gate.capture().unwrap();
        let bytes = inputs.capture(&gate).unwrap();
        assert_eq!(state.manifest.cursor, step as u64);
        let mut record = trace::record(&state, report, backward);
        if gate.contract().seed.is_some() {
            record.insert("Draws".into(), probe::draws(gate.contract(), step, &bytes));
        }
        #[cfg(feature = "internal-training")]
        if gate.contract().split_step.is_some() {
            assert_eq!(gate.refinement().is_some(), step >= 4);
            if let Some(event) = gate.refinement().map(|r| r.event()) {
                assert_eq!((event.splits.len(), event.deleted.len()), (1, 0));
                assert_eq!(event.splits[0].child.id, 5);
                println!(
                    "EVENT178 step={step} split={:?} deleted={} order={:?}",
                    event.splits,
                    event.deleted.len(),
                    event.order
                );
                record.insert("Event".into(), format!("{event:?}").into_bytes());
            }
        }
        println!(
            "STEP178 step={step} sample={} cursor={} rows={} sha={:x}",
            sample.0,
            state.manifest.cursor,
            state.model.len(),
            Sha256::digest(&bytes)
        );
        fs::write(format!("s{step}"), bytes).unwrap();
        run.push(record);
    }
    assert_eq!(gate.begin_step(), Err(Rejection::Step));
    fs::write("trace", serde_json::to_vec(&run).unwrap()).unwrap();
}

fn child(kind: &str, cut: u32) {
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
    println!(
        "PROCESS178 pid={} kind={kind} cut={cut} device={}",
        process::id(),
        info.name
    );
    let f = fixture::fixture(if kind == "tile" { 16 } else { 32 });
    #[cfg(feature = "internal-training")]
    if kind == "prune" {
        // A separate terminal #129 control on the delivered trigger view.
        // Deletions must never be installed in the v1 split-only lease.
        let sample = u64::from_le_bytes(fs::read("cut").unwrap().try_into().unwrap());
        let mut stream = f
            .data
            .prefetch(
                Cursor {
                    position: 3,
                    ..START
                },
                3,
                Box::new(BrushLoader),
            )
            .unwrap();
        let view = stream.next().unwrap().unwrap();
        assert_eq!(sample, view.id.0);
        let device = pensieve_brush::full_step::SyntheticDevice::attach(&gpu).unwrap();
        let r = device
            .refine(
                pensieve_scene::AssetId(178),
                pensieve_engine::TrainingSample(sample),
                view.batch.as_ref(),
                &[2, 1, 3, 0],
            )
            .unwrap();
        let e = r.event();
        assert_eq!((e.deleted.len(), e.splits.len()), (1, 1));
        let ids = [
            e.deleted[0].source.id,
            e.splits[0].parent.id,
            e.splits[0].child.id,
        ];
        println!("PRUNE178 sample={sample} deleted_parent_child={ids:?}");
        fs::write("trace", serde_json::to_vec(&ids).unwrap()).unwrap();
        drop(stream);
        return ledger(&gpu);
    }
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let initial = TrainingConfig::default().rates;
    let schedule = Schedule {
        initial,
        position_end: if kind == "fixed" {
            1e-6
        } else {
            initial.position
        },
        steps: STEPS,
    };
    if kind == "fixed" {
        let (probe, stream) = if cut == 0 {
            let (p, q) = probe::Probe::start(&f.data);
            (Some(p), q)
        } else {
            (
                None,
                f.data.prefetch(START, 2, Box::new(BrushLoader)).unwrap(),
            )
        };
        let mut trainer = brush.fixed_trainer(model(), schedule).unwrap();
        let gate = trainer
            .owned_step_boundary(
                &gpu,
                f.binding,
                Box::new(stream),
                cfg!(feature = "internal-training").then_some(4),
            )
            .unwrap();
        train(gate, Inputs::Shuffled(&f.data), probe, cut);
    } else {
        let mut trainer = brush.photo_trainer(f.binding.run, model().into()).unwrap();
        let gate = trainer
            .step_boundary(&gpu, f.binding, &f.views, schedule)
            .unwrap();
        train(gate, Inputs::Photo(&f.views), None, cut);
    }
    ledger(&gpu);
}

fn ledger(gpu: &Gpu) {
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let g = gpu.ledger().snapshot();
    let totals = [h.active, h.reserved, g.active, g.reserved];
    println!("RELEASE178 host_gpu={totals:?}");
    assert_eq!(totals, [0; 4]);
}

fn launch(kind: &str, cut: u32, input: Option<&[u8]>) -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    if let Some(bytes) = input {
        fs::write(dir.path().join("cut"), bytes).unwrap();
    }
    let child = Command::new(env::current_exe().unwrap())
        .args(["--exact", "cold_metal", "--nocapture", "--test-threads=1"])
        .stdout(process::Stdio::piped())
        .stderr(process::Stdio::piped())
        .current_dir(dir.path())
        .env("PENSIEVE_178_CHILD", kind)
        .env("PENSIEVE_178_CUT", cut.to_string())
        .spawn()
        .unwrap();
    assert_ne!(process::id(), child.id());
    println!(
        "SPAWN178 parent={} child={} kind={kind} cut={cut}",
        process::id(),
        child.id()
    );
    let result = child.wait_with_output().unwrap();
    eprint!("{}", String::from_utf8_lossy(&result.stderr));
    for line in String::from_utf8_lossy(&result.stdout).lines() {
        println!("CHILD {line}");
    }
    assert!(result.status.success());
    dir
}

#[test]
fn cold_metal() {
    if let Ok(kind) = env::var("PENSIEVE_178_CHILD") {
        child(
            &kind,
            env::var("PENSIEVE_178_CUT").unwrap().parse().unwrap(),
        );
        return;
    }
    let read = |d: &TempDir| -> Vec<Bytes> {
        serde_json::from_slice(&fs::read(d.path().join("trace")).unwrap()).unwrap()
    };
    for (kind, cuts) in [("fixed", &[1, 3, 4, 5][..]), ("tile", &[3][..])] {
        let reference = launch(kind, 0, None);
        let expected = read(&reference);
        assert_eq!(expected.len(), STEPS as usize);
        #[cfg(feature = "internal-training")]
        let prune = |sample: &[u8]| {
            fs::read(launch("prune", 3, Some(sample)).path().join("trace")).unwrap()
        };
        #[cfg(feature = "internal-training")]
        let baseline = (kind == "fixed").then(|| prune(&expected[3]["Sample"]));
        for &cut in cuts {
            let saved = |d: &TempDir, step| fs::read(d.path().join(format!("s{step}"))).unwrap();
            let resumed = launch(kind, cut, Some(&saved(&reference, cut)));
            let actual = read(&resumed);
            let suffix = &expected[cut as usize..];
            assert_eq!(actual.len(), suffix.len());
            trace::compare(&format!("Cold{kind}+{cut}"), suffix, &actual);
            assert_eq!(actual, suffix);
            for step in cut + 1..=STEPS {
                assert_eq!(saved(&reference, step), saved(&resumed, step));
            }
            #[cfg(feature = "internal-training")]
            if let Some(ids) = &baseline
                && cut < 4
            {
                assert_eq!(&prune(&actual[3 - cut as usize]["Sample"]), ids);
            }
            println!(
                "MATCH178 kind={kind} cut={cut} steps={} samples={:?} byte_exact=true",
                actual.len(),
                actual
                    .iter()
                    .map(|r| u64::from_le_bytes(r["Sample"][..].try_into().unwrap()))
                    .collect::<Vec<_>>()
            );
        }
    }
}
