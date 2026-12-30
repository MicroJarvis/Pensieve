//! Studio-owned access to the UI budget sampler.

use pensieve_gpu::Gpu;
#[allow(unused_imports)]
pub use pensieve_ui::budget::{
    CapsuleState, ChannelReading, LedgerReading, TelemetryReadout, TelemetrySampler, VramHealth,
};

pub fn sampler_for_gpu(gpu: &Gpu) -> TelemetrySampler {
    let host = gpu.asset_store().cpu_ledger().clone();
    let device = gpu.ledger().clone();
    TelemetrySampler::from_ledgers(host, device)
}
