//! Pause the real single producer after selecting a view but before decoding.
//! A subsequent reservation proves all preceding sends have completed.
use super::*;
use pensieve_engine::{BatchError, BatchLoader, HostBatch};
use pensieve_io::media::MediaError;
use pensieve_scene::camera::Camera;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

struct Paused(Sender<u64>, Receiver<()>);
impl BatchLoader<View, Camera, MediaError> for Paused {
    fn load(&mut self, v: &View) -> Result<Box<dyn HostBatch<Camera>>, BatchError<MediaError>> {
        if self.0.send(v.id().0).is_ok() {
            assert!(!matches!(
                self.1.recv_timeout(Duration::from_secs(60)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ));
        }
        BrushLoader.load(v)
    }
}

pub struct Probe {
    selected: Receiver<u64>,
    release: Sender<()>,
    ids: Vec<u64>,
}

impl Probe {
    pub fn start(data: &Dataset) -> (Self, Prefetch) {
        let (send, selected) = channel();
        let (release, wait) = channel();
        let stream = data
            .prefetch(START, 3, Box::new(Paused(send, wait)))
            .unwrap();
        let mut p = Self {
            selected,
            release,
            ids: vec![],
        };
        for _ in 0..2 {
            p.wait();
            p.release.send(()).unwrap();
        }
        p.wait();
        assert_eq!((stream.queued(), stream.occupied()), (2, 3));
        (p, stream)
    }
    fn wait(&mut self) {
        self.ids
            .push(self.selected.recv_timeout(Duration::from_secs(10)).unwrap());
    }
    pub fn advance(&mut self, step: usize, id: u64, c: &Contract) {
        assert_eq!(self.ids[step - 1], id);
        self.release.send(()).unwrap();
        self.wait();
        assert_eq!(self.ids.len(), step + 3);
        for (pos, &id) in self.ids.iter().enumerate() {
            assert_eq!(id, c.epoch_order(pos as u64)[pos % c.split.len()]);
        }
        println!(
            "QUEUE178 cursor={step} queued={:?} in_flight={} producer={}",
            &self.ids[step..step + 2],
            self.ids[step + 2],
            step + 3
        );
    }
}

// Independent oracle for each raw draw. The actual producer consumes the
// engine permutation. Check the resulting order AND the stored final word.
pub fn draws(c: &Contract, step: u32, bytes: &[u8]) -> Vec<u8> {
    let mut ids = c.split.clone();
    let epoch = u64::from(step) / ids.len() as u64;
    let mut state = c.seed.unwrap() ^ epoch.wrapping_mul(0xd1342543de82ef95);
    let mut draws = vec![];
    for i in (1..ids.len()).rev() {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        draws.push(x);
        ids.swap(i, ((x as u128 * (i + 1) as u128) >> 64) as usize);
    }
    let start = controls::block(bytes, b"RNGS") + 16;
    assert_eq!(state.to_le_bytes(), bytes[start..start + 8]);
    assert_eq!(ids, c.epoch_order(step.into()));
    println!(
        "RNG178 step={step} epoch={epoch} offset={} state={state:016x} draws={draws:x?} order={ids:?}",
        step as usize % ids.len()
    );
    draws.into_iter().flat_map(u64::to_le_bytes).collect()
}
