//! Two attachments per extent. Queue callbacks own the entire generation until
//! its last use and only post notifications to that generation's mailbox.
use crate::NativeImage;
use pensieve_gpu::{AllocationKind, Gpu, Handles};
use std::any::Any;
use std::sync::{Arc, OnceLock, Weak, mpsc};
use wgpu::{CommandBuffer, SubmissionIndex};

type Error = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Free,
    Writing(u64),
    Ready(u64),
    Reading(u64),
}

#[derive(Debug, Clone, Copy)]
enum Notice {
    Render(usize, u64),
    Release(usize, u64),
}

#[derive(Debug)]
struct Slots {
    state: [Slot; 2],
    // Persists even when the ready slot is reclaimed for writing.
    newest: u64,
}

impl Slots {
    fn new(floor: u64) -> Self {
        Self {
            state: [Slot::Free; 2],
            newest: floor,
        }
    }

    fn ready(&self) -> Option<(usize, u64)> {
        self.state.iter().enumerate().find_map(|(i, s)| match s {
            Slot::Ready(id) => Some((i, *id)),
            _ => None,
        })
    }

    fn writer(&self) -> Option<usize> {
        self.state
            .iter()
            .position(|s| *s == Slot::Free)
            .or_else(|| self.ready().map(|(i, _)| i))
    }

    fn begin(&mut self, i: usize, id: u64) {
        assert_eq!(self.writer(), Some(i));
        self.state[i] = Slot::Writing(id);
    }

    fn notify(&mut self, notice: Notice) {
        match notice {
            Notice::Render(i, id) if self.state[i] == Slot::Writing(id) => {
                self.state[i] = Slot::Free;
                if id > self.newest {
                    if let Some((old, _)) = self.ready() {
                        self.state[old] = Slot::Free;
                    }
                    self.newest = id;
                    self.state[i] = Slot::Ready(id);
                }
            }
            Notice::Release(i, id) if self.state[i] == Slot::Reading(id) => {
                self.state[i] = Slot::Free;
            }
            _ => {}
        }
    }

    fn take(&mut self, expected: Option<u64>) -> Option<(usize, u64)> {
        let (i, id) = self.ready()?;
        if self.state.iter().any(|s| matches!(s, Slot::Reading(_)))
            || expected.is_some_and(|wanted| wanted != id)
        {
            return None;
        }
        self.state[i] = Slot::Reading(id);
        Some((i, id))
    }
}

struct Pair {
    generation: u64,
    owner: Handles,
    // Drop UI registrations before either view and its ledger-backed texture.
    // Keep one renderer binding per slot without a viewport -> UI dependency.
    registrations: [OnceLock<Box<dyn Any + Send + Sync>>; 2],
    images: [NativeImage; 2],
    sender: mpsc::Sender<Notice>,
}

impl Pair {
    fn notify(&self, event: Notice) {
        eprintln!(
            "viewport notify generation={} event={event:?}",
            self.generation
        );
        // No receiver after resize or close. Never publish into the next pair.
        let _ = self.sender.send(event);
    }
}

struct Active {
    size: [u32; 2],
    pair: Arc<Pair>,
    receiver: mpsc::Receiver<Notice>,
    slots: Slots,
}

impl Active {
    fn collect(&mut self) {
        while let Ok(event) = self.receiver.try_recv() {
            self.slots.notify(event);
            eprintln!(
                "viewport collect generation={} event={event:?} slots={:?}",
                self.pair.generation, self.slots
            );
        }
    }
}

/// A single producer and a single UI reader per generation. Poll the registered
/// device to drive callbacks. Resizing never waits for an old generation.
#[derive(Default)]
pub struct DoubleBuffer {
    active: Option<Active>,
    last: u64,
    generation: u64,
    // Do not hand out a newer lease while an earlier generation is still read.
    reader: Weak<()>,
    closed: bool,
}

impl DoubleBuffer {
    fn build(&self, gpu: &Gpu, size: [u32; 2]) -> Result<Active, Error> {
        if self.closed || size.contains(&0) {
            return Err("closed viewport or invalid size".into());
        }
        let (sender, receiver) = mpsc::channel();
        let [w, h] = size;
        let generation = self
            .generation
            .checked_add(1)
            .ok_or("viewport generation overflow")?;
        let bytes = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or("viewport size overflow")?;
        let first_charge = gpu.ledger().reserve_kind(AllocationKind::Textures, bytes)?;
        let first = NativeImage::new_reserved(gpu, w, h, first_charge)?;
        // Admit and create the second slot independently. If this fails, the
        // first slot is dropped during unwind and the prior generation stays
        // installed. This preserves the observable create-attempt diagnostic
        // while keeping every texture creation reserve-before-commit.
        let second_charge = gpu.ledger().reserve_kind(AllocationKind::Textures, bytes)?;
        let images = [first, NativeImage::new_reserved(gpu, w, h, second_charge)?];
        for (slot, image) in images.iter().enumerate() {
            eprintln!(
                "viewport pair generation={generation} slot={slot} view={:?}",
                image.view()
            );
        }
        let pair = Arc::new(Pair {
            generation,
            owner: gpu.handles().clone(),
            registrations: Default::default(),
            images,
            sender,
        });
        Ok(Active {
            size,
            pair,
            receiver,
            slots: Slots::new(self.last),
        })
    }

    fn install(&mut self, active: Active) {
        self.generation = active.pair.generation;
        self.active = Some(active);
    }

    /// Rebuild immediately on a surface change, even before the next draw.
    pub fn resize(&mut self, gpu: &Gpu, size: [u32; 2]) -> Result<(), Error> {
        if self.active.as_ref().is_none_or(|a| a.size != size) {
            let active = self.build(gpu, size)?;
            self.install(active);
        }
        Ok(())
    }

    /// Record into the selected attachment. A failed allocation or encoding
    /// leaves the last successful generation and its ready image intact.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        size: [u32; 2],
        id: u64,
        encode: impl FnOnce(&NativeImage) -> Result<CommandBuffer, Error>,
    ) -> Result<SubmissionIndex, Error> {
        if self.closed || id <= self.last || size.contains(&0) {
            return Err("closed viewport, stale frame or invalid size".into());
        }
        let mut replacement = if self.active.as_ref().is_none_or(|a| a.size != size) {
            Some(self.build(gpu, size)?)
        } else {
            None
        };
        let active = replacement.as_mut().or(self.active.as_mut()).unwrap();
        active.collect();
        let i = active.slots.writer().ok_or("both viewport slots busy")?;
        let pair = active.pair.clone();
        let generation = pair.generation;
        let image = &pair.images[i];
        eprintln!(
            "viewport encode generation={generation} slot={i} frame={id} view={:?}",
            image.view()
        );
        let command = encode(image)?;
        let owner = gpu.handles();
        owner.record("render begin");
        let index = owner.submit_tracked(vec![command], move || {
            pair.owner.record("render complete");
            pair.notify(Notice::Render(i, id));
        });
        active.slots.begin(i, id);
        eprintln!("render submit={index:?}");
        eprintln!("viewport submitted generation={generation} slot={i} frame={id} index={index:?}");
        if let Some(active) = replacement {
            self.install(active);
        }
        self.last = id;
        Ok(index)
    }

    pub fn ready(&mut self) -> Option<u64> {
        let active = self.active.as_mut()?;
        active.collect();
        active.slots.ready().map(|(_, id)| id)
    }

    /// None selects the latest completion. A mismatched request is non-consuming.
    pub fn take(&mut self, expected: Option<u64>) -> Option<ReadFrame> {
        let active = self.active.as_mut()?;
        active.collect();
        if self.reader.upgrade().is_some() {
            return None;
        }
        let (slot, id) = active.slots.take(expected)?;
        let reader = Arc::new(());
        self.reader = Arc::downgrade(&reader);
        let pair = active.pair.clone();
        eprintln!(
            "viewport read generation={} slot={slot} frame={id}",
            pair.generation
        );
        Some(ReadFrame {
            pair,
            slot,
            id,
            _reader: reader,
        })
    }

    /// Discard a minimized surface. Frame numbers continue across rebuilds.
    pub fn suspend(&mut self) {
        self.active = None;
    }

    /// Stop admission. Each outstanding submission or read lease retains the
    /// old pair independently, including if the entire buffer is dropped.
    pub fn close(&mut self) {
        self.closed = true;
        self.suspend();
    }
}

/// Non-cloneable UI lease. Drop to discard without sampling, or submit once.
/// The original image is borrowed only during encoding.
pub struct ReadFrame {
    _reader: Arc<()>,
    pair: Arc<Pair>,
    slot: usize,
    id: u64,
}

impl ReadFrame {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn generation(&self) -> u64 {
        self.pair.generation
    }
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Finalize a freshly acquired frame before handing it to the UI. The
    /// exclusive borrow excludes concurrent sampling. Both passes use the
    /// same queue, and the completion retains the image even on UI discard.
    pub fn overlay(
        &mut self,
        encode: impl FnOnce(&NativeImage) -> Result<CommandBuffer, Error>,
    ) -> Result<(), Error> {
        let pair = self.pair.clone();
        let command = encode(&pair.images[self.slot])?;
        self.pair
            .owner
            .submit_tracked(vec![command], move || drop(pair));
        Ok(())
    }

    /// Native eframe owns submission. Keep this lease alive in the actual
    /// paint pass completion callback for each use of the registration.
    pub fn registration<T: Send + Sync + 'static>(
        &self,
        register: impl FnOnce(&NativeImage) -> T,
    ) -> &T {
        self.pair.registrations[self.slot]
            .get_or_init(|| Box::new(register(&self.pair.images[self.slot])))
            .downcast_ref::<T>()
            .expect("viewport registration type changed")
    }

    /// Inspect the native image without installing a renderer registration.
    ///
    /// Readback helpers often need a transient texture view for a single
    /// command buffer.  Those views must not consume the two persistent
    /// eframe registration slots, which are reserved for the paint pass.
    pub fn sample_view<T>(&self, sample: impl FnOnce(&NativeImage) -> T) -> T {
        sample(&self.pair.images[self.slot])
    }

    /// Register once per slot and submit all sampling commands together.
    /// Use the same registration type for the life of the viewport. Do not
    /// submit separately or retain native handles beyond these closures.
    pub fn sample<T: Send + Sync + 'static, R>(
        self,
        register: impl FnOnce(&NativeImage) -> T,
        encode: impl FnOnce(&T) -> (Vec<CommandBuffer>, R),
    ) -> (R, SubmissionIndex) {
        let guard = self.registration(register);
        let (commands, result) = encode(guard);
        let owner = self.pair.owner.clone();
        let index = owner.submit_tracked(commands, move || drop(self));
        (result, index)
    }
}

impl Drop for ReadFrame {
    fn drop(&mut self) {
        self.pair.notify(Notice::Release(self.slot, self.id));
    }
}

#[cfg(test)]
mod tests {
    use super::{Notice::*, Slot::*, Slots};

    fn writes() -> Slots {
        let mut slots = Slots::new(0);
        slots.begin(0, 1);
        slots.begin(1, 2);
        assert_eq!(slots.writer(), None);
        assert_eq!(slots.take(None), None);
        slots
    }

    #[test]
    fn reversed_notifications_before_during_and_after_read() {
        for when in 0..=2 {
            let mut s = writes();
            s.notify(Render(1, 2));
            if when == 0 {
                s.notify(Render(0, 1));
            }
            assert_eq!(s.ready(), Some((1, 2)));
            assert_eq!(s.take(Some(1)), None);
            assert_eq!(s.take(None), Some((1, 2)));
            if when == 1 {
                s.notify(Render(0, 1));
            }
            assert_eq!(s.state[1], Reading(2));
            assert_eq!(s.ready(), None);
            s.notify(Release(1, 2));
            if when == 2 {
                s.notify(Render(0, 1));
            }
            eprintln!("simulated reverse timing={when} slots={s:?}");
            assert_eq!(s.state, [Free, Free]);
            assert_eq!(s.newest, 2);
        }
    }

    #[test]
    fn newer_replaces_only_ready_and_stale_tokens_cannot_unlock_reused_slot() {
        let mut s = writes();
        s.notify(Render(0, 1));
        s.notify(Render(1, 2));
        assert_eq!(s.state, [Free, Ready(2)]);
        assert_eq!(s.take(None), Some((1, 2)));
        for id in 3..=100 {
            s.begin(0, id);
            s.notify(Render(0, 1));
            s.notify(Release(1, 1));
            assert_eq!(s.writer(), None);
            assert_eq!(s.state, [Writing(id), Reading(2)]);
            s.notify(Render(0, id));
            assert_eq!(s.state, [Ready(id), Reading(2)]);
            assert_eq!(s.take(None), None);
        }
        s.notify(Release(1, 2));
        assert_eq!(s.take(None), Some((0, 100)));
        s.notify(Render(1, 2));
        assert_eq!(s.state, [Reading(100), Free]);
    }

    #[test]
    fn reclaimed_ready_does_not_reset_high_water_mark() {
        let mut s = writes();
        s.notify(Render(1, 2));
        s.begin(1, 3);
        s.notify(Render(0, 1));
        assert_eq!(s.state, [Free, Writing(3)]);
        s.notify(Render(1, 3));
        assert_eq!(s.take(None), Some((1, 3)));
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn metal_reverse_delivery_after_real_completions() {
        use super::DoubleBuffer;
        use pensieve_gpu::{Gpu, Source};
        use std::task::{Context, Poll, Waker};
        use wgpu::*;

        // The pinned native backend completes adapter and device requests inline.
        fn native<T>(future: impl Future<Output = T>) -> T {
            let mut future = std::pin::pin!(future);
            match future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
            {
                Poll::Ready(value) => value,
                Poll::Pending => panic!("expected synchronous native wgpu setup"),
            }
        }
        // A standalone viewport build has no device backend. The workspace
        // Metal probe requires actual submission and notification records.
        if !Instance::enabled_backend_features().contains(Backends::METAL) {
            eprintln!("Metal not linked in this build");
            return;
        }
        let source = native(Source::request(Backends::METAL)).unwrap();
        let h = native(source.open()).unwrap();
        let gpu = Gpu::register(h.clone()).unwrap();
        let mut frames = DoubleBuffer::default();
        for base in [0, 2] {
            let submit = |frames: &mut DoubleBuffer, id, color| {
                frames
                    .render(&gpu, [17, 5], id, |image| {
                        let mut encoder = h.device().create_command_encoder(&Default::default());
                        drop(encoder.begin_render_pass(&RenderPassDescriptor {
                            color_attachments: &[Some(RenderPassColorAttachment {
                                view: image.view(),
                                depth_slice: None,
                                resolve_target: None,
                                ops: Operations {
                                    load: LoadOp::Clear(color),
                                    store: StoreOp::Store,
                                },
                            })],
                            ..Default::default()
                        }));
                        Ok(encoder.finish())
                    })
                    .unwrap()
            };
            // Intercept the actual old notification before render() can collect
            // it. Only delivery is reordered. Metal executes in queue order.
            h.wait(Some(submit(&mut frames, base + 1, Color::RED)))
                .unwrap();
            let old = frames.active.as_ref().unwrap().receiver.try_recv().unwrap();
            h.wait(Some(submit(&mut frames, base + 2, Color::GREEN)))
                .unwrap();
            assert_eq!(frames.ready(), Some(base + 2));
            let pair = frames.active.as_ref().unwrap().pair.clone();
            eprintln!(
                "simulated delivery of Metal {old:?} after newer frame {}",
                base + 2
            );
            if base == 0 {
                pair.sender.send(old).unwrap();
                assert_eq!(frames.ready(), Some(base + 2));
            }
            let reader = frames.take(None).unwrap();
            assert_eq!((reader.id(), reader.slot()), (base + 2, 1));
            if base != 0 {
                pair.sender.send(old).unwrap();
            }
            assert_eq!(frames.ready(), None);
            assert_eq!(
                frames.active.as_ref().unwrap().slots.state,
                [Free, Reading(base + 2)]
            );
            drop(reader);
            frames.suspend();
        }
        assert_eq!(gpu.ledger().snapshot().active, 0);
    }
}
