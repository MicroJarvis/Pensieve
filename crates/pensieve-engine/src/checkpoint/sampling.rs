use crate::{HostBatch, TrainingSample};

/// Resume against the same ordered split. Position counts successfully
/// delivered samples across epochs, with u64::MAX denoting exhaustion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cursor {
    pub seed: u64,
    pub position: u64,
}

// Fisher-Yates with a fixed SplitMix64 stream per epoch. Multiply-high avoids
// selecting from just the low bits and uses the same arithmetic on all hosts.
pub fn permutation(order: &mut [usize], seed: u64, epoch: u64) {
    for (index, slot) in order.iter_mut().enumerate() {
        *slot = index;
    }
    let mut state = seed ^ epoch.wrapping_mul(0xd1342543de82ef95);
    for i in (1..order.len()).rev() {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let index = ((u128::from(z) * (i as u128 + 1)) >> 64) as usize;
        order.swap(i, index);
    }
}

/// Read the consumer position, never producer progress. The exclusive
/// borrow prevents delivery outside the optimizer transaction.
pub trait SampleStream<C> {
    fn cursor(&self) -> Cursor;
    fn training_ids(&self) -> Vec<u64>;
    fn receive(&mut self) -> Option<(TrainingSample, Box<dyn HostBatch<C>>)>;
}
