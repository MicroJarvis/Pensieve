//! A frame and its telemetry travel as one value. The worker owns dispatch,
//! the painter owns the displayed lease, and only one completion waits here.
use crate::Navigation;
use pensieve_gpu::Snapshot;
use std::{sync::Arc, time::Duration};

pub const MAX_PREVIEW_WIDTH: u32 = 1280;
pub const MAX_PREVIEW_HEIGHT: u32 = 720;
pub const INTERACTIVE_DOWNSAMPLE: u32 = 2;
pub const VRAM_DOWNGRADE_PERCENT: u64 = 85;
pub const FINE_RENDER_DELAY: Duration = Duration::from_millis(250);
pub const PREVIEW_POOL_SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewQuality {
    Interactive,
    Fine,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewPolicy {
    pub requested: [u32; 2],
    pub size: [u32; 2],
    pub quality: PreviewQuality,
    pub downgraded: bool,
}

impl PreviewPolicy {
    pub fn interactive(self) -> bool {
        self.quality == PreviewQuality::Interactive
    }
}

/// Fit a requested viewport into the fixed 720p ceiling while preserving its
/// aspect ratio. A one-pixel extent keeps the allocation path total for small
/// or transient UI rectangles.
pub fn capped_preview_size(requested: [u32; 2]) -> [u32; 2] {
    let [width, height] = requested;
    if width == 0 || height == 0 {
        return [1, 1];
    }
    let scale = (f64::from(MAX_PREVIEW_WIDTH) / f64::from(width))
        .min(f64::from(MAX_PREVIEW_HEIGHT) / f64::from(height))
        .min(1.);
    [
        (f64::from(width) * scale).round().max(1.) as u32,
        (f64::from(height) * scale).round().max(1.) as u32,
    ]
}

pub fn watermark_reached(snapshot: Snapshot, limit: u64) -> bool {
    limit > 0
        && u128::from(snapshot.active.saturating_add(snapshot.reserved)) * 100
            >= u128::from(limit) * u128::from(VRAM_DOWNGRADE_PERCENT)
}

pub fn preview_pool_bytes(size: [u32; 2], slots: usize) -> Option<u64> {
    u64::from(size[0])
        .checked_mul(u64::from(size[1]))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| bytes.checked_mul(slots as u64))
}

pub fn preview_policy(
    requested: [u32; 2],
    snapshot: Snapshot,
    limit: u64,
    interacting: bool,
) -> PreviewPolicy {
    let capped = capped_preview_size(requested);
    let downgraded = interacting || watermark_reached(snapshot, limit);
    let quality = if downgraded {
        PreviewQuality::Interactive
    } else {
        PreviewQuality::Fine
    };
    let size = if downgraded {
        [
            (capped[0] / INTERACTIVE_DOWNSAMPLE).max(1),
            (capped[1] / INTERACTIVE_DOWNSAMPLE).max(1),
        ]
    } else {
        capped
    };
    PreviewPolicy {
        requested,
        size,
        quality,
        downgraded,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Telemetry {
    pub step: u32,
    pub revision: u64,
    pub loss: Option<f32>,
    pub elapsed: Duration,
}

#[derive(Debug)]
pub struct Request {
    generation: Arc<()>,
    session: u64,
    id: u64,
    camera: Navigation,
    sample: Telemetry,
}

impl Request {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn session(&self) -> u64 {
        self.session
    }
    pub fn camera(&self) -> Navigation {
        self.camera
    }
    pub fn sample(&self) -> Telemetry {
        self.sample
    }
}

pub struct Completed<T> {
    pub request: Arc<Request>,
    pub image: T,
}

pub struct Latest<T> {
    session: u64,
    generation: Arc<()>,
    issued: u64,
    published: u64,
    last: Option<Telemetry>,
    ready: Option<Completed<T>>,
    error: Option<String>,
}

impl<T> Latest<T> {
    pub fn new(session: u64) -> Self {
        Self {
            session,
            generation: Arc::new(()),
            issued: 0,
            published: 0,
            last: None,
            ready: None,
            error: None,
        }
    }

    /// Allocate a token only for a validated step. Reprojection may repeat
    /// a sample, but cannot silently change its model, time or loss.
    pub fn begin(
        &mut self,
        session: u64,
        camera: Navigation,
        sample: Telemetry,
    ) -> Option<Request> {
        if self.session != session
            || sample.step == 0
            || sample.revision == 0
            || sample.loss.is_some_and(|loss| !loss.is_finite())
            || self.last.is_some_and(|last| {
                sample.step < last.step
                    || sample.elapsed < last.elapsed
                    || if sample.step == last.step {
                        sample != last
                    } else {
                        sample.revision <= last.revision
                    }
            })
        {
            return None;
        }
        self.issued = self.issued.checked_add(1)?;
        self.last = Some(sample);
        Some(Request {
            generation: self.generation.clone(),
            session,
            id: self.issued,
            camera,
            sample,
        })
    }

    /// Enqueueing a successor never hides a completed frame. Retain the
    /// watermark after take, including when an earlier callback arrives late.
    pub fn finish(&mut self, request: Request, result: Result<T, String>) -> bool {
        if !Arc::ptr_eq(&request.generation, &self.generation) || request.id <= self.published {
            return false;
        }
        match result {
            Ok(image) => {
                self.published = request.id;
                if request.id == self.issued {
                    self.error = None;
                }
                self.ready = Some(Completed {
                    request: Arc::new(request),
                    image,
                });
                true
            }
            Err(error) if request.id == self.issued => {
                self.error = Some(error);
                true
            }
            Err(_) => false,
        }
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
    pub fn take(&mut self) -> Option<Completed<T>> {
        self.ready.take()
    }
    pub fn pending(&self) -> usize {
        usize::from(self.ready.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn step(n: u32) -> Telemetry {
        Telemetry {
            step: n,
            revision: u64::from(n),
            loss: Some(1. / n as f32),
            elapsed: Duration::from_millis(n.into()),
        }
    }

    #[test]
    fn policy_caps_to_720p_and_halves_both_axes_while_interacting() {
        let fine = preview_policy([2560, 1440], Snapshot::default(), 1_000, false);
        assert_eq!(fine.size, [1280, 720]);
        assert_eq!(fine.quality, PreviewQuality::Fine);
        let moving = preview_policy([2560, 1440], Snapshot::default(), 1_000, true);
        assert_eq!(moving.size, [640, 360]);
        assert_eq!(moving.quality, PreviewQuality::Interactive);
        assert_eq!(
            preview_pool_bytes(moving.size, PREVIEW_POOL_SLOTS),
            Some(2_764_800)
        );
    }

    #[test]
    fn watermark_forces_interactive_quality_without_exceeding_limit() {
        let snapshot = Snapshot {
            active: 84,
            reserved: 1,
            ..Default::default()
        };
        let policy = preview_policy([800, 600], snapshot, 100, false);
        assert!(policy.downgraded);
        assert_eq!(policy.size, [400, 300]);
        assert!(watermark_reached(snapshot, 100));
    }

    #[test]
    fn slow_reader_keeps_latest_completion_through_inflight_and_reordering() {
        let mut frames = Latest::new(1);
        let mut camera = Navigation::default();
        let late = frames.begin(1, camera, step(1)).unwrap();
        let late_error = frames.begin(1, camera, step(1)).unwrap();
        for n in 2..=100 {
            camera.orbit(0.01, 0.);
            let request = frames.begin(1, camera, step(n)).unwrap();
            assert!(frames.finish(request, Ok(n)));
            assert_eq!(frames.pending(), 1);
        }
        let mut next = camera;
        next.orbit(0.1, 0.);
        let current = frames.begin(1, next, step(101)).unwrap();
        let shown = frames.take().unwrap();
        assert_eq!(
            (shown.image, shown.request.camera(), shown.request.sample()),
            (100, camera, step(100))
        );
        assert!(!frames.finish(late, Ok(1)));
        assert!(!frames.finish(late_error, Err("late".into())));
        assert!(frames.take().is_none());
        assert!(frames.finish(current, Ok(101)));
        assert_eq!(frames.take().unwrap().request.camera(), next);
    }

    #[test]
    fn rejects_foreign_same_step_old_generation_and_bad_samples_without_poisoning_retry() {
        let mut frames = Latest::new(2);
        let camera = Navigation::default();
        for session in [1, 2] {
            let stale = || {
                Latest::<u32>::new(session)
                    .begin(session, camera, step(1))
                    .unwrap()
            };
            assert!(!frames.finish(stale(), Err("foreign".into())));
            assert!(!frames.finish(stale(), Ok(0)));
        }
        assert!(frames.begin(1, camera, step(1)).is_none());
        let first = frames.begin(2, camera, step(1)).unwrap();
        assert!(frames.finish(first, Ok(1)));
        let failed = frames.begin(2, camera, step(2)).unwrap();
        assert!(frames.finish(failed, Err("render".into())));
        assert_eq!(frames.error(), Some("render"));
        assert_eq!(frames.take().unwrap().image, 1);
        for bad in [
            step(1),
            Telemetry {
                revision: 1,
                ..step(3)
            },
            Telemetry {
                loss: None,
                ..step(2)
            },
            Telemetry {
                loss: Some(f32::NAN),
                ..step(3)
            },
        ] {
            assert!(frames.begin(2, camera, bad).is_none());
        }
        let retry = frames.begin(2, camera, step(2)).unwrap();
        let newest = frames
            .begin(
                2,
                camera,
                Telemetry {
                    loss: None,
                    ..step(3)
                },
            )
            .unwrap();
        assert!(!frames.finish(retry, Err("stale".into())));
        assert!(frames.finish(newest, Ok(3)));
        assert!(frames.error().is_none());
        assert_eq!(frames.take().unwrap().request.sample().loss, None);
    }

    #[test]
    fn fine_render_delay_is_stable() {
        assert_eq!(FINE_RENDER_DELAY, Duration::from_millis(250));
    }
}
