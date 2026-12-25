//! Logical byte accounting. Pool pages and driver allocations are observed separately.
use std::sync::{Arc, Mutex};

/// Initial configuration targets only. All four modes need hardware calibration.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Budget {
    Lite,
    #[default]
    Standard,
    Pro,
    Custom(u64),
}

impl Budget {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Lite => 2 << 30,
            Self::Standard => 4 << 30,
            Self::Pro => 8 << 30,
            Self::Custom(bytes) => bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub reserved: u64,
    pub active: u64,
    pub peak_reserved: u64,
    pub peak_active: u64,
    /// Maximum simultaneous reserved + active, never a sum of separate peaks.
    pub peak_total: u64,
    /// Direct managed wgpu create_buffer/create_texture invocations, including failures.
    pub create_calls: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverBudget {
    pub requested: u64,
    pub available: u64,
    pub limit: u64,
}

impl std::fmt::Display for OverBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GPU budget exceeded: requested {} bytes, {} available of {}. Reduce the workload or raise the budget.",
            self.requested, self.available, self.limit
        )
    }
}
impl std::error::Error for OverBudget {}

/// One shared account per registered process owner. No GPU work holds this lock.
#[derive(Clone, Debug)]
pub struct AllocationLedger {
    budget: Budget,
    state: Arc<Mutex<Snapshot>>,
}

impl AllocationLedger {
    /// Independent host account. GPU allocations always use the registered ledger.
    pub(crate) fn host(limit: u64) -> Self {
        Self::new(Budget::Custom(limit))
    }

    pub(crate) fn new(budget: Budget) -> Self {
        Self {
            budget,
            state: Arc::default(),
        }
    }

    pub fn budget(&self) -> Budget {
        self.budget
    }

    pub fn snapshot(&self) -> Snapshot {
        *self.state.lock().unwrap()
    }

    pub fn reserve(&self, bytes: u64) -> Result<Reservation, OverBudget> {
        let mut state = self.state.lock().unwrap();
        // Subtract before adding. Every transition preserves reserved + active <= limit.
        let limit = self.budget.bytes();
        let available = limit - state.active - state.reserved;
        if bytes > available {
            return Err(OverBudget {
                requested: bytes,
                available,
                limit,
            });
        }
        state.reserved += bytes;
        state.peak_reserved = state.peak_reserved.max(state.reserved);
        state.peak_total = state.peak_total.max(state.active + state.reserved);
        Ok(Reservation(Charge {
            ledger: self.clone(),
            bytes,
            active: false,
        }))
    }

    pub(crate) fn count_create(&self) -> Result<(), super::AllocationError> {
        let mut state = self.state.lock().unwrap();
        state.create_calls = state
            .create_calls
            .checked_add(1)
            .ok_or(super::AllocationError::Overflow)?;
        Ok(())
    }
}

#[derive(Debug)]
struct Charge {
    ledger: AllocationLedger,
    bytes: u64,
    active: bool,
}

impl Drop for Charge {
    fn drop(&mut self) {
        let mut state = self.ledger.state.lock().unwrap();
        if self.active {
            state.active -= self.bytes;
        } else {
            state.reserved -= self.bytes;
        }
    }
}

/// Drop to cancel. A reservation can be consumed only once.
/// ```compile_fail,E0382
/// fn twice(r: pensieve_gpu::Reservation) { drop(r); drop(r.commit()); }
/// ```
#[must_use]
#[derive(Debug)]
pub struct Reservation(Charge);

impl Reservation {
    /// Partition a single admission without opening a race for the remainder.
    pub(crate) fn split_off(&mut self, bytes: u64) -> Self {
        self.0.bytes -= bytes;
        Self(Charge {
            ledger: self.0.ledger.clone(),
            bytes,
            active: false,
        })
    }

    pub fn commit(self) -> Allocation {
        let mut charge = self.0;
        {
            let mut state = charge.ledger.state.lock().unwrap();
            state.reserved -= charge.bytes;
            state.active += charge.bytes;
            state.peak_active = state.peak_active.max(state.active);
            charge.active = true;
        }
        Allocation { charge }
    }
}

/// Hold through the last use of the allocation. Drop releases it exactly once.
/// ```compile_fail,E0382
/// fn twice(a: pensieve_gpu::Allocation) { drop(a); drop(a); }
/// ```
#[must_use]
#[derive(Debug)]
pub struct Allocation {
    charge: Charge,
}

impl Allocation {
    /// A logical charge belongs to exactly one ledger and byte count.
    pub fn matches(&self, ledger: &AllocationLedger, bytes: u64) -> bool {
        Arc::ptr_eq(&self.charge.ledger.state, &ledger.state) && self.charge.bytes == bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Barrier, thread};

    #[test]
    fn targets_and_limits() {
        for (target, gib) in [(Budget::Lite, 2), (Budget::Standard, 4), (Budget::Pro, 8)] {
            assert_eq!(target.bytes(), gib * 1_073_741_824);
        }
        let ledger = AllocationLedger::new(Budget::Custom(u64::MAX));
        let first = ledger.reserve(1).unwrap().commit();
        assert!(first.matches(&ledger.clone(), 1));
        assert!(!first.matches(&ledger, 2));
        assert!(!first.matches(&AllocationLedger::new(ledger.budget()), 1));
        let rest = ledger.reserve(u64::MAX - 1).unwrap();
        let full = ledger.snapshot();
        assert_eq!(ledger.reserve(u64::MAX).unwrap_err().available, 0);
        assert_eq!(ledger.snapshot(), full);
        let rest = rest.commit();
        assert_eq!(ledger.snapshot().active, u64::MAX);
        drop(first);
        drop(rest);
        assert_eq!(ledger.snapshot().active, 0);
        let zero = AllocationLedger::new(Budget::Custom(0));
        drop(zero.reserve(0).unwrap().commit());
        assert!(zero.reserve(1).is_err());
        ledger.state.lock().unwrap().create_calls = u64::MAX;
        assert!(ledger.count_create().is_err());
        assert_eq!(ledger.snapshot().create_calls, u64::MAX);
    }

    #[test]
    fn concurrent_admission_and_out_of_order_retirement() {
        let ledger = AllocationLedger::new(Budget::Custom(33));
        let baseline = ledger.reserve(1).unwrap().commit();
        let barrier = Barrier::new(16);
        let mut winners = thread::scope(|scope| {
            let workers: Vec<_> = (0..16)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        ledger.reserve(4).ok()
                    })
                })
                .collect();
            workers
                .into_iter()
                .filter_map(|w| w.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(winners.len(), 8);
        assert_eq!(ledger.snapshot().reserved, 32);
        let mut live: Vec<_> = winners.drain(..6).map(Reservation::commit).collect();
        drop(live.remove(2));
        drop(winners);
        assert_eq!(
            (ledger.snapshot().active, ledger.snapshot().reserved),
            (21, 0)
        );
        thread::scope(|scope| {
            for charge in live.into_iter().rev() {
                scope.spawn(move || drop(charge));
            }
        });
        assert_eq!(
            ledger.snapshot(),
            Snapshot {
                active: 1,
                peak_active: 25,
                peak_reserved: 32,
                peak_total: 33,
                ..Default::default()
            }
        );
        drop(baseline);
        assert_eq!(ledger.snapshot().active, 0);
    }
}
