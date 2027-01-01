#![cfg(all(
    target_os = "macos",
    feature = "fault-injection",
    feature = "internal-training"
))]

use pensieve_application::{TrainingConfig, dataset::Dataset};
use pensieve_brush::{BrushLoader, BrushViewer};
use pensieve_engine::{
    PackedGaussians, StepError, StepReport, TrainingStep,
    checkpoint::*,
    retrain::{Plane, Schedule},
};
use pensieve_gpu::{AllocationFault, AllocationKind, Gpu, Source};
use pensieve_io::dataset::View;
use pollster::block_on;

#[path = "../../pensieve-brush/tests/checkpoint_contract_metal/fixture.rs"]
#[allow(dead_code)]
mod fixture;
#[path = "../../pensieve-brush/tests/checkpoint_contract_metal/trace.rs"]
#[allow(dead_code)]
mod trace;

const START: Cursor = Cursor {
    seed: 128,
    position: 0,
};

fn ledger(gpu: &Gpu) -> [u64; 4] {
    let host = gpu.asset_store().cpu_ledger().snapshot();
    let device = gpu.ledger().snapshot();
    [host.active, host.reserved, device.active, device.reserved]
}

fn schedule() -> Schedule {
    let rates = TrainingConfig::default().rates;
    Schedule {
        initial: rates,
        position_end: 1e-6,
        steps: 8,
    }
}

#[test]
fn real_fixed_and_split_densification_faults_are_atomic_and_retryable() {
    let source = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
    let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
    drop(preview);
    let fixture = fixture::fixture(32);

    let mut fixed = brush.fixed_trainer(fixture::model(), schedule()).unwrap();
    let mut stream = fixture
        .data
        .prefetch(START, 2, Box::new(BrushLoader))
        .unwrap();
    let (sample, batch) = stream.receive().unwrap();
    let before = fixed.checkpoint().unwrap();
    {
        let faults = gpu.fault_scope();
        faults.inject_next_fault(AllocationKind::Densification, AllocationFault::DeviceLost);
        assert_eq!(
            fixed.step(sample, batch.as_ref()),
            Err(StepError::DeviceLost)
        );
    }
    let after = fixed.checkpoint().unwrap();
    assert_eq!(before.completed, after.completed);
    assert_eq!(before.model.transforms(), after.model.transforms());
    assert_eq!(before.model.sh(), after.model.sh());
    assert_eq!(before.model.opacity_logits(), after.model.opacity_logits());
    assert_eq!(before.adam.is_none(), after.adam.is_none());
    assert_eq!(before.statistics, after.statistics);
    fixed.step(sample, batch.as_ref()).unwrap();
    drop(stream);
    drop(fixed);

    let mut trainer = brush.fixed_trainer(fixture::model(), schedule()).unwrap();
    let stream = fixture
        .data
        .prefetch(START, 3, Box::new(BrushLoader))
        .unwrap();
    let mut gate = trainer
        .owned_step_boundary(&gpu, fixture.binding, Box::new(stream), Some(4))
        .unwrap();
    for _ in 0..3 {
        gate.begin_step().unwrap();
        gate.audited_step().unwrap();
        gate.flush().unwrap();
    }
    let baseline = gate.capture().unwrap();
    gate.begin_step().unwrap();
    {
        let faults = gpu.fault_scope();
        faults.inject_next_fault(AllocationKind::Densification, AllocationFault::DeviceLost);
        assert_eq!(gate.audited_step(), Err(Rejection::DeviceLost));
    }
    let (report, _) = gate.audited_step().unwrap();
    assert_eq!(report.step, 4);
    gate.flush().unwrap();
    let after = gate.capture().unwrap();
    assert_eq!(after.manifest.step, 4);
    assert_eq!(after.model.len(), baseline.model.len() + 1);
    assert!(ledger(&gpu).iter().any(|bytes| *bytes > 0));
    drop(gate);
    drop(trainer);
    gpu.handles().wait(None).unwrap();
    assert_eq!(ledger(&gpu), [0; 4]);
    println!(
        "REAL-DENSIFICATION fixed=DeviceLost->retry split=DeviceLost->retry four_ledgers=[0,0,0,0]"
    );
}
