//! Each child has its own device, trainer and working directory. Only the
//! parent sees both runs. The sole input file for a restart is the v1 PCTX.
#![cfg(target_os = "macos")]

use pensieve_application::{
    TrainingConfig,
    dataset::{Dataset, context::Inputs},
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
use std::{
    env, fs,
    process::{self, Command},
};
use tempfile::TempDir;

#[path = "checkpoint_contract_metal/fixture.rs"]
mod fixture;
#[path = "params_optimizer_metal/reject.rs"]
mod reject;
#[path = "checkpoint_contract_metal/trace.rs"]
mod trace;
use trace::Bytes;

const STEPS: u32 = 8;

fn model(degree: usize) -> PackedGaussians {
    let base = fixture::model();
    if degree == 1 {
        return base;
    }
    let k = (degree + 1).pow(2);
    let mut sh = Vec::new();
    for row in 0..base.len() {
        sh.extend([0.45, -0.2, 0.3]);
        sh.extend((3..3 * k).map(|i| (1 + row * k * 3 + i) as f32 * 0.0001));
    }
    PackedGaussians::from_parts(
        base.len(),
        k,
        base.transforms().to_vec(),
        sh,
        vec![-1.25, 0.25, 1.75, -0.5],
    )
    .unwrap()
}

fn ledger(gpu: &Gpu) -> [u64; 4] {
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let g = gpu.ledger().snapshot();
    [h.active, h.reserved, g.active, g.reserved]
}

fn observe(gate: &StepBoundary<'_>, step: u32, input: Vec<Plane>) -> Bytes {
    let s = gate.capture().unwrap();
    let m = &s.manifest;
    let report = gate.last_report().unwrap();
    let c = gate.contract();
    let progress = c.optimizer_progress(&s).unwrap();
    assert_eq!(
        (progress.step, progress.updates, report.step),
        (step, step, step)
    );
    assert_eq!(progress.applied, report.rates);
    assert_eq!(progress.applied, c.schedule.rates(step - 1).unwrap());
    assert_eq!(progress.next, c.schedule.rates(step).ok());
    assert_eq!(progress.next.is_none(), step == STEPS);
    if let Some(next) = progress.next {
        assert_eq!(next.position < report.rates.position, c.path != Path::Photo);
    }
    assert_eq!(m.dtype, Dtype::F32);
    let split = c.split_step.is_some_and(|t| step >= t);
    assert_eq!(
        m.ids,
        if split {
            vec![5, 1, 2, 3, 4]
        } else {
            vec![1, 2, 3, 4]
        }
    );
    assert_eq!(m.split_parent.is_some(), split);
    let n = m.ids.len();
    let k = (c.degree as usize + 1).pow(2);
    assert_eq!((s.model.len(), s.model.sh_count()), (n, k));
    let shapes = [vec![n, 10], vec![n, k, 3], vec![n]];
    let mut layout = Vec::new();
    let mut plane = |name: &str, shape: &[usize], values: &[f32]| {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        assert!(values.iter().all(|v| v.is_finite()));
        let nz = values.iter().filter(|&&v| v != 0.).count();
        if name.starts_with("Mean") || name.starts_with("Variance") {
            assert!(nz > 0, "missing momentum {name} at {step}");
        }
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        let row = format!("{name} f32 {dims} {} {nz}", std::mem::size_of_val(values));
        println!("TENSOR177 {step} {row}");
        layout.push(row);
    };
    plane("Transform", &shapes[0], s.model.transforms());
    plane("Sh", &shapes[1], s.model.sh());
    plane("Opacity", &shapes[2], s.model.opacity_logits());
    for (i, name) in ["Transform", "Sh", "Opacity"].into_iter().enumerate() {
        let a = &s.adam.first[i];
        let b = &s.adam.second[i];
        a.check(&shapes[i]).unwrap();
        let reduced = [n, 1, 1];
        b.check(if i == 1 { &reduced } else { &shapes[i] }).unwrap();
        plane(&format!("Mean{name}"), &a.shape, &a.values);
        plane(&format!("Variance{name}"), &b.shape, &b.values);
    }
    if let Some(stats) = &s.statistics {
        for (name, p) in ["Weight", "Visibility", "Radius"].into_iter().zip(stats) {
            p.check(&[n]).unwrap();
            plane(name, &p.shape, &p.values);
        }
    }
    if !input.is_empty() {
        let rows = n - usize::from(c.split_step == Some(step));
        assert_eq!(input.len(), if c.path == Path::Photo { 4 } else { 7 });
        for (i, p) in input.iter().enumerate() {
            let expected = match i {
                0 => vec![rows, 10],
                1 => vec![rows, k, 3],
                3 => vec![rows, 1, 1],
                _ => vec![rows],
            };
            p.check(&expected).unwrap();
            plane(&format!("Backward{i}"), &p.shape, &p.values);
        }
    }
    let mut record = trace::record(&s, report, input);
    let rates = |r: pensieve_engine::LearningRates| r.named().into_iter().map(|(_, x)| x.to_bits());
    record.insert(
        "NextRates".into(),
        progress
            .next
            .into_iter()
            .flat_map(rates)
            .flat_map(u64::to_le_bytes)
            .collect(),
    );
    record.insert(
        "ScheduleProgress".into(),
        progress.step.to_le_bytes().to_vec(),
    );
    for row in layout {
        record.insert(
            format!("Layout{}", row.split_whitespace().next().unwrap()),
            row.into_bytes(),
        );
    }
    println!(
        "STATE177 step={step} updates={} sample={} loss={:08x} ids={:?} parent={:?} rates={:?} next={:?}",
        m.adam_count,
        report.sample.0,
        report.loss.to_bits(),
        m.ids,
        m.split_parent,
        rates(report.rates).collect::<Vec<_>>(),
        progress
            .next
            .into_iter()
            .flat_map(rates)
            .collect::<Vec<_>>()
    );
    record
}

fn train(gpu: &Gpu, mut gate: StepBoundary<'_>, inputs: Inputs<'_>) {
    let mut records = Vec::new();
    let cut = if std::path::Path::new("cut").exists() {
        let bytes = fs::read("cut").unwrap();
        inputs.restore(&mut gate, &bytes, 3).unwrap();
        let cut = gate.last_report().unwrap().step;
        assert_eq!(inputs.capture(&gate).unwrap(), bytes);
        records.push(observe(&gate, cut, vec![]));
        if gate.contract().path != Path::Photo && cut == 4 {
            reject::matrix(gpu, &mut gate, inputs, &bytes);
        }
        if cut == STEPS {
            reject::signed_zero(&mut gate, inputs, &bytes);
        }
        cut
    } else {
        0
    };
    for step in cut + 1..=STEPS {
        let sample = gate.begin_step().unwrap();
        let (report, input) = gate.audited_step().unwrap();
        assert_eq!(report.sample, sample);
        assert!(report.visible > 0 && report.loss.is_finite());
        gate.flush().unwrap();
        assert_eq!(gate.last_report().unwrap(), report);
        assert!(!input.is_empty());
        records.push(observe(&gate, step, input));
        fs::write(format!("s{step}"), inputs.capture(&gate).unwrap()).unwrap();
    }
    assert_eq!(gate.begin_step(), Err(Rejection::Step));
    fs::write("trace", serde_json::to_vec(&records).unwrap()).unwrap();
}

fn child(kind: &str) {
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
        "PROCESS177 pid={} kind={kind} device={}",
        process::id(),
        info.name
    );
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let fixed = kind == "fixed";
    let mut f = fixture::fixture(if fixed { 32 } else { 16 });
    f.binding.lineage = Some(Lineage {
        source_run: 123,
        source_step: 9,
        record: [0x37; 32],
    });
    let initial = TrainingConfig::default().rates;
    let schedule = Schedule {
        initial,
        position_end: if fixed { 1e-6 } else { initial.position },
        steps: STEPS,
    };
    if fixed {
        let mut trainer = brush.fixed_trainer(model(1), schedule).unwrap();
        let stream = f
            .data
            .prefetch(
                Cursor {
                    seed: 128,
                    position: 0,
                },
                2,
                Box::new(BrushLoader),
            )
            .unwrap();
        let gate = trainer
            .owned_step_boundary(
                &gpu,
                f.binding,
                Box::new(stream),
                cfg!(feature = "internal-training").then_some(4),
            )
            .unwrap();
        train(&gpu, gate, Inputs::Shuffled(&f.data));
    } else {
        let degree = kind.strip_prefix("tile").unwrap().parse().unwrap();
        let mut trainer = brush
            .photo_trainer(f.binding.run, model(degree).into())
            .unwrap();
        let gate = trainer
            .step_boundary(&gpu, f.binding, &f.views, schedule)
            .unwrap();
        assert_eq!(gate.contract().degree as usize, degree);
        train(&gpu, gate, Inputs::Photo(&f.views));
    }
    drop(brush);
    let totals = ledger(&gpu);
    println!("RELEASE177 host_gpu={totals:?}");
    assert_eq!(totals, [0; 4]);
}

fn launch(kind: &str, cut: u32, input: Option<Vec<u8>>) -> (TempDir, Vec<Bytes>) {
    let dir = tempfile::tempdir().unwrap();
    if let Some(bytes) = input {
        fs::write(dir.path().join("cut"), bytes).unwrap();
    }
    let child = Command::new(env::current_exe().unwrap())
        .current_dir(dir.path())
        .env("PENSIEVE_177_CHILD", kind)
        .args([
            "--exact",
            "cold_optimizer",
            "--test-threads=1",
            "--nocapture",
        ])
        .stdout(process::Stdio::piped())
        .stderr(process::Stdio::piped())
        .spawn()
        .unwrap();
    println!(
        "SPAWN177 {kind} {cut} parent={} child={}",
        process::id(),
        child.id()
    );
    let out = child.wait_with_output().unwrap();
    eprint!("{}", String::from_utf8_lossy(&out.stderr));
    println!("{}", String::from_utf8_lossy(&out.stdout));
    assert!(out.status.success());
    let records = serde_json::from_slice(&fs::read(dir.path().join("trace")).unwrap()).unwrap();
    (dir, records)
}

#[test]
fn cold_optimizer() {
    if let Ok(kind) = env::var("PENSIEVE_177_CHILD") {
        return child(&kind);
    }
    for kind in ["fixed", "tile0", "tile1", "tile2", "tile3", "tile4"] {
        let (reference, expected) = launch(kind, 0, None);
        assert_eq!(expected.len(), STEPS as usize);
        let cuts: &[u32] = if kind == "fixed" { &[3, 4, 5, 8] } else { &[3] };
        let saved = |d: &TempDir, step| fs::read(d.path().join(format!("s{step}"))).unwrap();
        for &cut in cuts {
            let (cold, actual) = launch(kind, cut, Some(saved(&reference, cut)));
            let mut suffix = expected[cut as usize - 1..].to_vec();
            // Gradients are ephemeral. Compare all persisted state at the
            // cut and all gradients starting with the very next sample.
            suffix[0].retain(|k, _| !k.starts_with("Backward") && !k.starts_with("LayoutBackward"));
            trace::compare(&format!("Opt{kind}+{cut}"), &suffix, &actual);
            assert_eq!(suffix, actual);
            for step in cut + 1..=STEPS {
                assert_eq!(saved(&reference, step), saved(&cold, step));
            }
            println!(
                "MATCH177 {kind} cut={cut} updates={} exact=true",
                STEPS - cut
            );
        }
    }
}
