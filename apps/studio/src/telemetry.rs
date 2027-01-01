//! Studio-owned access to the UI budget sampler.

use pensieve_gpu::Gpu;
#[allow(unused_imports)]
pub use pensieve_ui::budget::{
    CapsuleState, ChannelReading, LedgerReading, TelemetryReadout, TelemetrySampler, VramHealth,
};
use std::{sync::Arc, time::Duration};

pub fn sampler_for_gpu(gpu: &Gpu) -> TelemetrySampler {
    let host = gpu.asset_store().cpu_ledger().clone();
    let device = gpu.ledger().clone();
    let handles = gpu.handles().clone();
    TelemetrySampler::from_ledgers_with_platform(
        host,
        device,
        Arc::new(move || handles.current_allocated_size()),
    )
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameHealth {
    Missing,
    Danger,
    Warning,
    Healthy,
}
#[allow(dead_code)]
impl FrameHealth {
    pub const fn from_fps(fps: f64) -> Self {
        if !fps.is_finite() || fps < 12.0 {
            Self::Danger
        } else if fps < 24.0 {
            Self::Warning
        } else {
            Self::Healthy
        }
    }
    pub const fn color(self) -> eframe::egui::Color32 {
        match self {
            Self::Missing => pensieve_ui::theme::MUTED,
            Self::Danger => pensieve_ui::theme::DANGER,
            Self::Warning => pensieve_ui::theme::WARNING,
            Self::Healthy => pensieve_ui::theme::SUCCESS,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PresentedTelemetry {
    pub fps: Option<f64>,
    pub frame_ms: Option<f64>,
    pub frame_id: Option<u64>,
    pub points: u64,
    pub sh_degree: Option<u32>,
    pub selection: u64,
}
#[allow(dead_code)]
impl PresentedTelemetry {
    pub fn health(self) -> FrameHealth {
        self.fps
            .map(FrameHealth::from_fps)
            .unwrap_or(FrameHealth::Missing)
    }
    pub fn mixed_sh(degrees: impl IntoIterator<Item = u32>) -> Option<u32> {
        let mut iter = degrees.into_iter();
        let first = iter.next()?;
        iter.all(|degree| degree == first).then_some(first)
    }
}

#[derive(Default)]
pub struct PresentedFrameTracker {
    last_frame: Option<u64>,
    last_present: Option<Duration>,
    presented: u64,
    current: PresentedTelemetry,
}
impl PresentedFrameTracker {
    pub fn record(
        &mut self,
        frame_id: Option<u64>,
        at: Duration,
        model: PresentedTelemetry,
    ) -> bool {
        let Some(id) = frame_id else { return false };
        if self.last_frame == Some(id) {
            return false;
        }
        let fps = self.last_present.and_then(|previous| {
            let delta = at.saturating_sub(previous).as_secs_f64();
            (delta > 0.0).then(|| 1.0 / delta)
        });
        self.last_frame = Some(id);
        self.last_present = Some(at);
        self.presented = self.presented.saturating_add(1);
        self.current = PresentedTelemetry {
            fps,
            frame_ms: fps.map(|v| 1000.0 / v),
            frame_id: Some(id),
            ..model
        };
        true
    }
    pub fn snapshot(&self) -> PresentedTelemetry {
        self.current
    }
    #[allow(dead_code)]
    pub const fn presented_count(&self) -> u64 {
        self.presented
    }
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod frame_tests {
    #[allow(unused_imports)]
    use super::*;
    #[allow(unused_imports)]
    use std::time::Duration;
    #[test]
    fn real_frame_dedup_and_empty_scene() {
        let mut tracker = PresentedFrameTracker::default();
        assert!(!tracker.record(None, Duration::ZERO, PresentedTelemetry::default()));
        assert!(tracker.record(
            Some(7),
            Duration::from_millis(0),
            PresentedTelemetry {
                points: 4,
                ..Default::default()
            }
        ));
        assert!(!tracker.record(
            Some(7),
            Duration::from_millis(1),
            PresentedTelemetry {
                points: 99,
                ..Default::default()
            }
        ));
        assert!(tracker.record(
            Some(8),
            Duration::from_millis(41),
            PresentedTelemetry::default()
        ));
        assert!((tracker.snapshot().fps.unwrap() - 24.3902439).abs() < 0.001);
        assert!(tracker.record(
            Some(9),
            Duration::from_millis(41),
            PresentedTelemetry::default()
        ));
        assert!(tracker.snapshot().fps.is_none());
    }
    #[test]
    fn exact_thresholds_and_mixed_sh() {
        assert_eq!(FrameHealth::from_fps(12.0), FrameHealth::Warning);
        assert_eq!(FrameHealth::from_fps(11.999), FrameHealth::Danger);
        assert_eq!(FrameHealth::from_fps(24.0), FrameHealth::Healthy);
        assert_eq!(FrameHealth::from_fps(23.999), FrameHealth::Warning);
        assert_eq!(PresentedTelemetry::mixed_sh([3, 3]), Some(3));
        assert_eq!(PresentedTelemetry::mixed_sh([3, 4]), None);
    }
}
