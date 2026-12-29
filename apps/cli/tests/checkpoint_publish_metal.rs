//! Independent reference on Metal. CLI children receive only the project,
//! run, asset and trusted schedule, never the reference state.
#![cfg(target_os = "macos")]
use pensieve_application::{
    TrainingConfig,
    dataset::{Dataset, context::Inputs},
};
use pensieve_brush::{BrushLoader, BrushViewer, StepBoundary};
use pensieve_engine::{
    PackedGaussians, TrainingSample,
    checkpoint::{Binding, Cursor, Rejection},
    retrain::Schedule,
};
use pensieve_gpu::{Gpu, Source};
use pensieve_project::{
    Project, ProjectError, Run, RunConfig, Sampling, save_generation::PublishStep,
};
use pensieve_scene::{AssetId, AssetPoints, camera::ClipPlanes};
use pollster::block_on;
use serde_json::{Value, json};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::Command,
};

#[path = "checkpoint_publish_metal/atomic.rs"]
mod atomic;
#[path = "checkpoint_publish_metal/branch.rs"]
mod branch;
#[path = "checkpoint_publish_metal/fixture.rs"]
mod fixture;
#[path = "checkpoint_publish_metal/reject.rs"]
mod reject;
#[path = "checkpoint_publish_metal/setup.rs"]
mod setup;

fn cli(path: &Path, action: &str, run: &str, args: &[&str], error: Option<&str>) -> Value {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pensieve-cli"));
    cmd.args(["checkpoint", action])
        .arg(path)
        .arg(run)
        .args(args);
    if action != "list" && run == "10" {
        cmd.args(["--end", "1e-6", "--trace"]);
        if cfg!(feature = "internal-training") {
            cmd.args(["--split", "4"]);
        }
    }
    let out = cmd.output().unwrap();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{out:?}"));
    println!("CLI179 {action} {run} {args:?} {v}");
    assert_eq!(
        out.status.code(),
        Some(if error.is_some() { 1 } else { 0 }),
        "{out:?}"
    );
    if let Some(e) = error {
        assert_eq!(v["code"], e, "{v}");
    } else {
        assert_eq!(v["status"], "ok");
    }
    if action != "list" && error != Some("usage") {
        assert_eq!(v["host_gpu"], json!([0, 0, 0, 0]), "{v}");
        assert!(v["adapter"].as_str().unwrap().contains("Apple"));
    }
    v
}
fn list(path: &Path, expected: &[u32]) {
    assert_eq!(cli(path, "list", "10", &[], None)["steps"], json!(expected));
}
fn clip() -> ClipPlanes {
    ClipPlanes::new(0.1, 10.).unwrap()
}
fn schedule() -> Schedule {
    Schedule {
        initial: TrainingConfig::default().rates,
        position_end: 1e-6,
        steps: 8,
    }
}
fn with_gate(
    path: &Path,
    gpu: &Gpu,
    brush: &BrushViewer,
    run: impl FnOnce(StepBoundary<'_>, Inputs<'_>),
) {
    let p = Project::open_read_only(path).unwrap();
    let d = p.dataset("images").unwrap();
    let data = Dataset::synthetic(
        &d.reconstruction().unwrap(),
        &d.index().root,
        clip(),
        &d.index().sampling.validation,
    )
    .unwrap();
    let binding = Binding {
        dataset: d.checkpoint_fingerprint(clip()).unwrap(),
        run: 10,
        asset: 100,
        lineage: None,
    };
    drop(p);
    let mut trainer = brush.fixed_trainer(fixture::model(), schedule()).unwrap();
    let q = data
        .prefetch(
            Cursor {
                seed: 128,
                position: 0,
            },
            3,
            Box::new(BrushLoader),
        )
        .unwrap();
    let gate = trainer
        .owned_step_boundary(
            gpu,
            binding,
            Box::new(q),
            cfg!(feature = "internal-training").then_some(4),
        )
        .unwrap();
    run(gate, Inputs::Shuffled(&data));
}
fn step(g: &mut StepBoundary<'_>) {
    let id = g.begin_step().unwrap();
    let report = g.finish_step().unwrap();
    assert_eq!(report.sample, id);
    g.flush().unwrap();
}
fn root(path: &Path) -> PathBuf {
    let pointer: Value =
        serde_json::from_slice(&fs::read(path.join("project.json")).unwrap()).unwrap();
    path.with_extension("pensieve.generations")
        .join(format!("{}.pensieve", pointer["current"]["generation"]))
}
fn directory(path: &Path, step: u32) -> PathBuf {
    root(path).join(format!("training/runs/10/checkpoints/step_{step}"))
}
fn verify(path: &Path, from: u32, reference: &[Value]) {
    let v = cli(path, "resume", "10", &["100", &from.to_string(), "8"], None);
    assert_eq!(v["trace"], json!(&reference[from as usize - 1..]));
    println!("COLD179 from={from} states={} differences=0", 9 - from);
}
fn exercise(path: &Path, mut g: StepBoundary<'_>, inputs: Inputs<'_>) {
    let mut reference = vec![];
    let mut raw = vec![];
    list(path, &[]);
    for i in 1..=8 {
        step(&mut g);
        let state = g.capture().unwrap();
        let m = &state.manifest;
        let progress = g.contract().optimizer_progress(&state).unwrap();
        assert_eq!((m.step, m.adam_count, m.cursor), (i, i, i as u64));
        let grown = cfg!(feature = "internal-training") && i >= 4;
        assert_eq!(
            m.ids,
            if grown {
                vec![5, 1, 2, 3, 4]
            } else {
                vec![1, 2, 3, 4]
            }
        );
        assert_eq!(state.adam.second[1].shape, [m.ids.len(), 1, 1]);
        assert_eq!(m.split_parent, if grown { Some(1) } else { None });
        let bytes = inputs.capture(&g).unwrap();
        let r = g.last_report().unwrap();
        let rates = |v: pensieve_engine::LearningRates| v.named().map(|(_, v)| v.to_bits());
        let entry = json!({"step":i,"sample":r.sample.0,"visible":r.visible,"loss_bits":r.loss.to_bits(),"rates":rates(progress.applied),"next_rates":progress.next.map(rates),"pctx_sha256":&bytes[bytes.len()-32..]});
        println!(
            "REF179 step={i} ids={:?} parent={:?} cursor={} adam={} bytes={} {entry}",
            m.ids,
            m.split_parent,
            m.cursor,
            m.adam_count,
            bytes.len()
        );
        reference.push(entry);
        raw.push(bytes.clone());
        if i == 3 || i == 5 {
            if i == 5 {
                atomic::before(path, &g, inputs);
            }
            let from = if i == 3 { 0 } else { 3 };
            let v = cli(
                path,
                "publish",
                "10",
                &["100", &from.to_string(), &i.to_string()],
                None,
            );
            assert_eq!(v["result"], reference[i as usize - 1]);
            let saved = Project::open_read_only(path)
                .unwrap()
                .load_checkpoint(g.contract(), clip(), i)
                .unwrap()
                .unwrap();
            assert_eq!(saved, bytes);
            if i == 5 {
                reject::reject(path, &mut g, inputs);
            }
            list(path, if i == 3 { &[3] } else { &[3, 5] });
        }
    }
    atomic::after(path, &g, inputs);
    for cut in [3, 5] {
        verify(path, cut, &reference);
        let p = Project::open_read_only(path).unwrap();
        let saved = p
            .load_checkpoint(g.contract(), clip(), cut)
            .unwrap()
            .unwrap();
        inputs.restore(&mut g, &saved, 5).unwrap();
        for i in cut..=8 {
            if i != cut {
                step(&mut g);
            }
            let expected = &raw[i as usize - 1];
            let current = inputs.capture(&g).unwrap();
            let mut pos = 16;
            while pos < expected.len() - 32 {
                let tag = std::str::from_utf8(&expected[pos..pos + 4]).unwrap();
                let len =
                    u64::from_le_bytes(expected[pos + 4..pos + 12].try_into().unwrap()) as usize;
                let end = pos + 12 + len;
                assert_eq!(&current[pos..end], &expected[pos..end], "{cut} {i} {tag}");
                println!("FIELD179 cut={cut} step={i} tag={tag} bytes={len} differences=0");
                pos = end;
            }
            assert_eq!(current, *expected);
        }
    }
}
#[test]
fn checkpoint_metal() {
    let gpu = Gpu::register(
        block_on(
            block_on(Source::request(wgpu::Backends::METAL))
                .unwrap()
                .open(),
        )
        .unwrap(),
    )
    .unwrap();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let info = gpu.handles().adapter().get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    println!("DEVICE179 {:?} pid={}", info.name, std::process::id());
    if let Ok(trigger) = env::var("PENSIEVE_179_CHILD") {
        let path = PathBuf::from(env::var_os("PENSIEVE_179_PROJECT").unwrap());
        with_gate(&path, &gpu, &brush, |g, i| {
            atomic::child(&path, g, i, &trigger)
        });
        unreachable!()
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.pensieve");
    branch::branch(&dir.path().join("branch.pensieve"), &gpu, &brush);
    fixture::create(&path, fixture::model());
    with_gate(&path, &gpu, &brush, |g, i| exercise(&path, g, i));
    atomic::post_crash(&dir.path().join("post.pensieve"), &gpu, &brush);
    drop(brush);
    gpu.handles().wait(None).unwrap();
    let h = gpu.asset_store().cpu_ledger().snapshot();
    let d = gpu.ledger().snapshot();
    let totals = [h.active, h.reserved, d.active, d.reserved];
    println!("RELEASE179 {totals:?}");
    assert_eq!(totals, [0; 4]);
    if env::var_os("PENSIEVE_179_KEEP").is_some() {
        println!("CASE179 {}", dir.keep().display());
    }
}
