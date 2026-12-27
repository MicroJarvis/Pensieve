//! A frame and its telemetry travel as one value. The worker owns dispatch,
//! the painter owns the displayed lease, and only one completion waits here.
use crate::Navigation;
use std::{sync::Arc, time::Duration};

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
}
