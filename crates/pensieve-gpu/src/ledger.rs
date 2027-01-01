//! Logical byte accounting. Pool pages and driver allocations are observed separately.
#[cfg(any(test, feature = "fault-injection"))]
use std::sync::MutexGuard;
use std::sync::{Arc, Mutex};

/// Point capacity supplements the hard logical byte ceiling.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Budget {
    Lite,
    #[default]
    Standard,
    Pro,
    Custom(u64),
}

impl Budget {
    // BrushViewer::attach holds a scalar alongside the 3x5 RGBA8 target.
    pub const STARTUP_BYTES: u64 = 4 + 3 * 5 * 4;

    pub fn validate(self) -> Result<Self, BudgetError> {
        if self.bytes() < Self::STARTUP_BYTES {
            Err(BudgetError::Startup)
        } else {
            Ok(self)
        }
    }

    /// Use the architecture's SH3 training layout. Eight rows include exactly
    /// one selection byte. Uploads reserve their actual SH and staging separately.
    pub fn point_limit(self) -> u64 {
        match self {
            Self::Lite => 500_000,
            Self::Standard => 1_000_000,
            Self::Pro => 3_000_000,
            Self::Custom(bytes) => {
                // Custom is a conservative admission hint for the smallest
                // legal upload stride. Actual reservations remain authoritative.
                bytes.saturating_sub(Self::STARTUP_BYTES) / 56
            }
        }
    }

    pub const fn bytes(self) -> u64 {
        match self {
            Self::Lite => 2 << 30,
            Self::Standard => 4 << 30,
            Self::Pro => 8 << 30,
            Self::Custom(bytes) => bytes,
        }
    }
}

impl std::fmt::Display for Budget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lite => f.write_str("lite"),
            Self::Standard => f.write_str("standard"),
            Self::Pro => f.write_str("pro"),
            Self::Custom(bytes) => write!(f, "custom:{bytes}"),
        }
    }
}

impl std::str::FromStr for Budget {
    type Err = BudgetError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "lite" => Ok(Self::Lite),
            "standard" => Ok(Self::Standard),
            "pro" => Ok(Self::Pro),
            value => value
                .strip_prefix("custom:")
                .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse().ok())
                .map(Self::Custom)
                .ok_or(BudgetError::Syntax),
        }
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum BudgetError {
    Syntax,
    Startup,
    InUse {
        bytes: u64,
    },
    Points {
        used: u64,
        requested: u64,
        limit: u64,
    },
}
impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Syntax => f.write_str("expected lite, standard, pro or custom:BYTES"),
            Self::Startup => write!(
                f,
                "GPU budget cannot cover fixed startup cost of {} bytes",
                Budget::STARTUP_BYTES
            ),
            Self::InUse { bytes } => {
                write!(f, "GPU budget below {bytes} active and reserved bytes")
            }
            Self::Points {
                used,
                requested,
                limit,
            } => write!(
                f,
                "GPU point limit {limit} exceeded ({used} used, {requested} requested)"
            ),
        }
    }
}
impl std::error::Error for BudgetError {}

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

/// Logical ownership classes used by the Studio memory inspector.  Every
/// reservation is assigned a class, including allocations whose producer has
/// not supplied a more specific label yet.  That last class is intentionally
/// visible as `unknown` instead of silently disappearing from the ledger.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AllocationKind {
    Parameters,
    Gradients,
    Adam,
    Editing,
    Sorting,
    Image,
    Densification,
    Textures,
    Pool,
    SaveStaging,
    Platform,
    Reservation,
    #[default]
    Unknown,
}

/// Synthetic failures used by the release regression matrix. This API is
/// omitted from normal production builds so the allocation hot path has no
/// fault queue or branch.
#[cfg(any(test, feature = "fault-injection"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationFault {
    Allocation,
    DeviceLost,
}

#[cfg(any(test, feature = "fault-injection"))]
static FAULT_SCOPE_LOCK: Mutex<()> = Mutex::new(());

impl AllocationKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parameters => "parameters",
            Self::Gradients => "gradients",
            Self::Adam => "adam",
            Self::Editing => "editing",
            Self::Sorting => "sorting",
            Self::Image => "image",
            Self::Densification => "densification",
            Self::Textures => "textures",
            Self::Pool => "pool",
            Self::SaveStaging => "save_staging",
            Self::Platform => "platform",
            Self::Reservation => "reservation",
            Self::Unknown => "unknown",
        }
    }
}

impl std::fmt::Display for AllocationKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AllocationBreakdown {
    pub parameters: u64,
    pub gradients: u64,
    pub adam: u64,
    pub editing: u64,
    pub sorting: u64,
    pub image: u64,
    pub densification: u64,
    pub textures: u64,
    pub pool: u64,
    pub save_staging: u64,
    pub platform: u64,
    pub reservation: u64,
    pub unknown: u64,
}

impl AllocationBreakdown {
    pub const fn total(self) -> u64 {
        self.parameters
            .saturating_add(self.gradients)
            .saturating_add(self.adam)
            .saturating_add(self.editing)
            .saturating_add(self.sorting)
            .saturating_add(self.image)
            .saturating_add(self.densification)
            .saturating_add(self.textures)
            .saturating_add(self.pool)
            .saturating_add(self.save_staging)
            .saturating_add(self.platform)
            .saturating_add(self.reservation)
            .saturating_add(self.unknown)
    }

    fn add(&mut self, kind: AllocationKind, bytes: u64) {
        let slot = match kind {
            AllocationKind::Parameters => &mut self.parameters,
            AllocationKind::Gradients => &mut self.gradients,
            AllocationKind::Adam => &mut self.adam,
            AllocationKind::Editing => &mut self.editing,
            AllocationKind::Sorting => &mut self.sorting,
            AllocationKind::Image => &mut self.image,
            AllocationKind::Densification => &mut self.densification,
            AllocationKind::Textures => &mut self.textures,
            AllocationKind::Pool => &mut self.pool,
            AllocationKind::SaveStaging => &mut self.save_staging,
            AllocationKind::Platform => &mut self.platform,
            AllocationKind::Reservation => &mut self.reservation,
            AllocationKind::Unknown => &mut self.unknown,
        };
        *slot = slot.saturating_add(bytes);
    }

    fn subtract(&mut self, kind: AllocationKind, bytes: u64) {
        let slot = match kind {
            AllocationKind::Parameters => &mut self.parameters,
            AllocationKind::Gradients => &mut self.gradients,
            AllocationKind::Adam => &mut self.adam,
            AllocationKind::Editing => &mut self.editing,
            AllocationKind::Sorting => &mut self.sorting,
            AllocationKind::Image => &mut self.image,
            AllocationKind::Densification => &mut self.densification,
            AllocationKind::Textures => &mut self.textures,
            AllocationKind::Pool => &mut self.pool,
            AllocationKind::SaveStaging => &mut self.save_staging,
            AllocationKind::Platform => &mut self.platform,
            AllocationKind::Reservation => &mut self.reservation,
            AllocationKind::Unknown => &mut self.unknown,
        };
        *slot = slot.saturating_sub(bytes);
    }

    /// Five stable UI buckets. The first four are business buckets and the
    /// final bucket deliberately keeps platform and unknown observations
    /// visible instead of treating them as zero.
    pub const fn business_buckets(self) -> [u64; 5] {
        [
            self.parameters,
            self.gradients
                .saturating_add(self.adam)
                .saturating_add(self.densification),
            self.editing,
            self.sorting
                .saturating_add(self.image)
                .saturating_add(self.textures)
                .saturating_add(self.pool)
                .saturating_add(self.save_staging),
            self.platform
                .saturating_add(self.reservation)
                .saturating_add(self.unknown),
        ]
    }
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
    state: Arc<Mutex<Account>>,
}

#[derive(Debug, Default)]
struct Account {
    budget: Budget,
    snapshot: Snapshot,
    points: u64,
    breakdown: AllocationBreakdown,
    observed_platform_bytes: Option<u64>,
    #[cfg(any(test, feature = "fault-injection"))]
    faults: Vec<(AllocationKind, AllocationFault)>,
}

impl AllocationLedger {
    /// Independent host account. GPU allocations always use the registered ledger.
    pub(crate) fn host(limit: u64) -> Self {
        Self::new(Budget::Custom(limit))
    }

    pub(crate) fn new(budget: Budget) -> Self {
        Self {
            state: Arc::new(Mutex::new(Account {
                budget,
                ..Default::default()
            })),
        }
    }

    pub fn budget(&self) -> Budget {
        self.state.lock().unwrap().budget
    }

    pub fn snapshot(&self) -> Snapshot {
        self.state.lock().unwrap().snapshot
    }

    pub fn readout(&self) -> (Budget, Snapshot, u64) {
        let account = self.state.lock().unwrap();
        (account.budget, account.snapshot, account.points)
    }

    /// Return the category totals for active and reserved charges together.
    /// The sum is always equal to `snapshot.active + snapshot.reserved`.
    pub fn breakdown(&self) -> AllocationBreakdown {
        self.state.lock().unwrap().breakdown
    }

    /// Record an adapter/Metal allocation sample without pretending it is a
    /// logical reservation. The signed delta remains visible to telemetry.
    pub fn record_platform_bytes(&self, observed: u64) {
        self.state.lock().unwrap().observed_platform_bytes = Some(observed);
    }

    pub fn platform_delta_bytes(&self) -> Option<i128> {
        let account = self.state.lock().unwrap();
        account.observed_platform_bytes.map(|observed| {
            i128::from(observed)
                - i128::from(
                    account
                        .snapshot
                        .active
                        .saturating_add(account.snapshot.reserved),
                )
        })
    }

    /// Queue one synthetic failure for a specific allocation class. The
    /// reservation is still taken first and is rolled back when the managed
    /// creation observes the failure. This hook is intentionally one-shot.
    #[cfg(any(test, feature = "fault-injection"))]
    fn inject_next_fault(&self, kind: AllocationKind, fault: AllocationFault) {
        self.state.lock().unwrap().faults.push((kind, fault));
    }

    #[cfg(any(test, feature = "fault-injection"))]
    pub(crate) fn take_fault(&self, kind: AllocationKind) -> Option<AllocationFault> {
        let mut account = self.state.lock().unwrap();
        Self::take_fault_locked(&mut account, kind)
    }

    #[cfg(any(test, feature = "fault-injection"))]
    fn take_fault_locked(account: &mut Account, kind: AllocationKind) -> Option<AllocationFault> {
        let index = account
            .faults
            .iter()
            .position(|(candidate, _)| *candidate == kind)?;
        Some(account.faults.remove(index).1)
    }

    /// Scope synthetic failures to one test or regression operation. Drop
    /// clears any unconsumed entries, including during unwinding.
    #[cfg(any(test, feature = "fault-injection"))]
    pub fn fault_scope(&self) -> FaultScope {
        FaultScope {
            ledger: self.clone(),
            _serial: FAULT_SCOPE_LOCK.lock().unwrap(),
        }
    }

    pub fn change_budget(&self, budget: Budget) -> Result<(), BudgetError> {
        budget.validate()?;
        let mut account = self.state.lock().unwrap();
        let bytes = account
            .snapshot
            .active
            .checked_add(account.snapshot.reserved)
            .ok_or(BudgetError::InUse { bytes: u64::MAX })?;
        if bytes > budget.bytes() {
            return Err(BudgetError::InUse { bytes });
        }
        let limit = budget.point_limit();
        if account.points > limit {
            return Err(BudgetError::Points {
                used: account.points,
                requested: 0,
                limit,
            });
        }
        account.budget = budget;
        Ok(())
    }

    pub fn reserve(&self, bytes: u64) -> Result<Reservation, OverBudget> {
        self.reserve_kind(AllocationKind::Unknown, bytes)
    }

    pub fn reserve_kind(
        &self,
        kind: AllocationKind,
        bytes: u64,
    ) -> Result<Reservation, OverBudget> {
        let mut account = self.state.lock().unwrap();
        let pending = self.reserve_locked(&mut account, bytes, 0, kind)?;
        Ok(attach_scoped_fault(&mut account, kind, pending))
    }

    pub fn reserve_model(&self, bytes: u64, points: u64) -> Result<Reservation, crate::AssetError> {
        self.reserve_model_kind(AllocationKind::Parameters, bytes, points)
    }

    pub fn reserve_model_kind(
        &self,
        kind: AllocationKind,
        bytes: u64,
        points: u64,
    ) -> Result<Reservation, crate::AssetError> {
        let mut account = self.state.lock().unwrap();
        let limit = account.budget.point_limit();
        if points > limit.saturating_sub(account.points) {
            return Err(crate::AssetError::PointBudget(BudgetError::Points {
                used: account.points,
                requested: points,
                limit,
            }));
        }
        self.reserve_locked(&mut account, bytes, points, kind)
            .map_err(|e| crate::AssetError::Allocation(crate::AllocationError::Budget(e)))
    }

    fn reserve_locked(
        &self,
        account: &mut Account,
        bytes: u64,
        points: u64,
        kind: AllocationKind,
    ) -> Result<Reservation, OverBudget> {
        let limit = account.budget.bytes();
        let state = &mut account.snapshot;
        // The ledger is the admission boundary. Treat an already-corrupt
        // counter as exhausted instead of allowing saturating arithmetic to
        // turn it into a second admission window.
        let Some(used) = state.active.checked_add(state.reserved) else {
            return Err(OverBudget {
                requested: bytes,
                available: 0,
                limit,
            });
        };
        let available = limit.saturating_sub(used);
        if bytes > available {
            return Err(OverBudget {
                requested: bytes,
                available,
                limit,
            });
        }
        let Some(new_points) = account.points.checked_add(points) else {
            return Err(OverBudget {
                requested: bytes,
                available: 0,
                limit,
            });
        };
        let Some(reserved) = state.reserved.checked_add(bytes) else {
            return Err(OverBudget {
                requested: bytes,
                available: 0,
                limit,
            });
        };
        account.points = new_points;
        account.breakdown.add(kind, bytes);
        state.reserved = reserved;
        state.peak_reserved = state.peak_reserved.max(state.reserved);
        state.peak_total = state
            .peak_total
            .max(state.active.saturating_add(state.reserved));
        Ok(Reservation(Charge {
            ledger: self.clone(),
            bytes,
            points,
            kind,
            active: false,
            #[cfg(any(test, feature = "fault-injection"))]
            fault: None,
        }))
    }

    pub(crate) fn count_create(&self) -> Result<(), super::AllocationError> {
        let state = &mut self.state.lock().unwrap().snapshot;
        state.create_calls = state
            .create_calls
            .checked_add(1)
            .ok_or(super::AllocationError::Overflow)?;
        Ok(())
    }
}

#[cfg(any(test, feature = "fault-injection"))]
#[must_use]
pub struct FaultScope {
    ledger: AllocationLedger,
    _serial: MutexGuard<'static, ()>,
}

#[cfg(any(test, feature = "fault-injection"))]
impl FaultScope {
    pub fn inject_next_fault(&self, kind: AllocationKind, fault: AllocationFault) {
        self.ledger.inject_next_fault(kind, fault);
    }
}

#[cfg(any(test, feature = "fault-injection"))]
impl Drop for FaultScope {
    fn drop(&mut self) {
        self.ledger.state.lock().unwrap().faults.clear();
    }
}

#[derive(Debug)]
struct Charge {
    ledger: AllocationLedger,
    bytes: u64,
    active: bool,
    points: u64,
    kind: AllocationKind,
    #[cfg(any(test, feature = "fault-injection"))]
    fault: Option<AllocationFault>,
}

impl Drop for Charge {
    fn drop(&mut self) {
        let mut account = self.ledger.state.lock().unwrap();
        account.points = account
            .points
            .checked_sub(self.points)
            .expect("allocation point charge was released twice");
        account.breakdown.subtract(self.kind, self.bytes);
        let state = &mut account.snapshot;
        if self.active {
            state.active = state
                .active
                .checked_sub(self.bytes)
                .expect("active allocation was released twice");
        } else {
            state.reserved = state
                .reserved
                .checked_sub(self.bytes)
                .expect("reservation was released twice");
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
    pub fn split_off(&mut self, bytes: u64) -> Self {
        self.try_split_off(bytes)
            .expect("reservation split exceeds the admitted bytes")
    }

    /// Fallible form of [`Self::split_off`]. It keeps the original reservation
    /// untouched when the requested partition is larger than its remaining
    /// bytes, so callers can recover without changing either ledger balance.
    pub fn try_split_off(&mut self, bytes: u64) -> Result<Self, ReservationError> {
        self.try_split_off_kind(bytes, self.0.kind)
    }

    /// Partition bytes into a separate business class without opening a new
    /// admission window. The default `split_off` keeps the source class.
    pub fn split_off_kind(&mut self, bytes: u64, kind: AllocationKind) -> Self {
        self.try_split_off_kind(bytes, kind)
            .expect("reservation split exceeds the admitted bytes")
    }

    /// Fallible form of [`Self::split_off_kind`].
    pub fn try_split_off_kind(
        &mut self,
        bytes: u64,
        kind: AllocationKind,
    ) -> Result<Self, ReservationError> {
        if bytes > self.0.bytes {
            return Err(ReservationError::Exceeds {
                requested: bytes,
                available: self.0.bytes,
            });
        }
        {
            let mut account = self.0.ledger.state.lock().unwrap();
            account.breakdown.subtract(self.0.kind, bytes);
            account.breakdown.add(kind, bytes);
        }
        self.0.bytes -= bytes;
        Ok(Self(Charge {
            ledger: self.0.ledger.clone(),
            bytes,
            points: 0, // staging bytes never own model capacity
            kind,
            active: false,
            #[cfg(any(test, feature = "fault-injection"))]
            fault: self.0.fault.take(),
        }))
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.0.bytes
    }

    pub(crate) fn kind(&self) -> AllocationKind {
        self.0.kind
    }

    pub(crate) fn matches_ledger(&self, ledger: &AllocationLedger) -> bool {
        Arc::ptr_eq(&self.0.ledger.state, &ledger.state)
    }

    #[cfg(any(test, feature = "fault-injection"))]
    pub(crate) fn take_fault(&mut self) -> Option<AllocationFault> {
        self.0.fault.take()
    }

    pub fn commit(self) -> Allocation {
        let mut charge = self.0;
        {
            let mut account = charge.ledger.state.lock().unwrap();
            let state = &mut account.snapshot;
            let reserved = state
                .reserved
                .checked_sub(charge.bytes)
                .expect("reservation was committed or released twice");
            let active = state
                .active
                .checked_add(charge.bytes)
                .expect("committed allocation exceeds ledger capacity");
            state.reserved = reserved;
            state.active = active;
            state.peak_active = state.peak_active.max(state.active);
            state.peak_total = state
                .peak_total
                .max(state.active.saturating_add(state.reserved));
            charge.active = true;
        }
        Allocation { charge }
    }

    /// Commit after consuming any scoped synthetic fault. Production builds
    /// compile this as the same single ledger transition as [`Self::commit`].
    pub fn commit_checked(self) -> Result<Allocation, crate::AllocationError> {
        commit_checked(self)
    }
}

#[cfg(any(test, feature = "fault-injection"))]
fn attach_scoped_fault(
    account: &mut Account,
    kind: AllocationKind,
    mut pending: Reservation,
) -> Reservation {
    pending.0.fault = AllocationLedger::take_fault_locked(account, kind);
    pending
}

#[cfg(not(any(test, feature = "fault-injection")))]
fn attach_scoped_fault(
    _account: &mut Account,
    _kind: AllocationKind,
    pending: Reservation,
) -> Reservation {
    pending
}

#[cfg(any(test, feature = "fault-injection"))]
fn commit_checked(mut pending: Reservation) -> Result<Allocation, crate::AllocationError> {
    if let Some(fault) = pending.take_fault() {
        return Err(crate::AllocationError::Injected(fault));
    }
    Ok(pending.commit())
}

#[cfg(not(any(test, feature = "fault-injection")))]
fn commit_checked(pending: Reservation) -> Result<Allocation, crate::AllocationError> {
    Ok(pending.commit())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservationError {
    Exceeds { requested: u64, available: u64 },
}

impl std::fmt::Display for ReservationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exceeds {
                requested,
                available,
            } => write!(
                f,
                "reservation split requested {requested} bytes, {available} remain"
            ),
        }
    }
}

impl std::error::Error for ReservationError {}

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
    use std::{
        sync::{Arc, Barrier, mpsc},
        thread,
    };

    #[test]
    fn quota_boundaries_and_shared_hot_switch() {
        let ledger = AllocationLedger::new(Budget::default());
        let uploader = ledger.clone();
        for (tier, cap) in [
            (Budget::Lite, 500_000),
            (Budget::Standard, 1_000_000),
            (Budget::Pro, 3_000_000),
            (Budget::Custom(64 + 448), 8),
        ] {
            ledger.change_budget(tier).unwrap();
            assert_eq!(uploader.budget(), tier);
            assert_eq!(tier.point_limit(), cap);
            assert_eq!(tier.to_string().parse::<Budget>().unwrap(), tier);
            let mut pending = uploader.reserve_model(128, cap - 1).unwrap();
            let staging = pending.split_off(32);
            let last = ledger.reserve_model(1, 1).unwrap();
            assert!(matches!(
                ledger.reserve_model(1, 1),
                Err(crate::AssetError::PointBudget(_))
            ));
            drop(staging);
            let live = pending.commit();
            assert_eq!(ledger.readout().2, cap);
            assert_eq!(
                ledger.change_budget(Budget::Custom(96)),
                Err(BudgetError::InUse { bytes: 97 })
            );
            assert!(matches!(
                ledger.change_budget(Budget::Custom(200)),
                Err(BudgetError::Points { .. })
            ));
            assert_eq!(ledger.budget(), tier);
            drop((last, live));
            assert_eq!(ledger.readout().2, 0);
            let hold = ledger.reserve(tier.bytes() - 1).unwrap();
            assert!(matches!(
                ledger.reserve_model(2, 1),
                Err(crate::AssetError::Allocation(_))
            ));
            let exact = ledger.reserve_model(1, 1).unwrap();
            assert!(ledger.reserve(1).is_err());
            ledger.change_budget(tier).unwrap();
            drop((hold, exact));
        }
    }

    #[test]
    fn custom_layout_and_overflow() {
        for bytes in [0, 1, 63] {
            assert_eq!(Budget::Custom(bytes).validate(), Err(BudgetError::Startup));
        }
        assert_eq!(Budget::Custom(64).validate().unwrap().point_limit(), 0);
        for points in [1, 7, 8, 9, 1_000_000] {
            let bytes = 64 + points * 56;
            assert_eq!(Budget::Custom(bytes - 1).point_limit(), points - 1);
            assert_eq!(Budget::Custom(bytes).point_limit(), points);
        }
        assert_eq!(Budget::Custom(u64::MAX).point_limit(), (u64::MAX - 64) / 56);
        assert!("custom:18446744073709551616".parse::<Budget>().is_err());
    }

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
        ledger.state.lock().unwrap().snapshot.create_calls = u64::MAX;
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

    #[test]
    fn categorized_reservations_reconcile_active_and_reserved() {
        let ledger = AllocationLedger::new(Budget::Custom(256));
        let model = ledger.reserve_kind(AllocationKind::Parameters, 64).unwrap();
        let staging = ledger
            .reserve_kind(AllocationKind::SaveStaging, 32)
            .unwrap();
        let breakdown = ledger.breakdown();
        assert_eq!(breakdown.parameters, 64);
        assert_eq!(breakdown.save_staging, 32);
        assert_eq!(breakdown.total(), 96);
        assert_eq!(
            breakdown.total(),
            ledger.snapshot().active + ledger.snapshot().reserved
        );
        let model = model.commit();
        assert_eq!(ledger.breakdown().total(), 96);
        drop((model, staging));
        assert_eq!(ledger.breakdown(), AllocationBreakdown::default());
    }

    #[test]
    fn split_keeps_kind_unless_explicitly_reclassified() {
        let ledger = AllocationLedger::new(Budget::Custom(256));
        let mut source = ledger.reserve_kind(AllocationKind::Editing, 64).unwrap();
        let same = source.split_off(16);
        assert_eq!(ledger.breakdown().editing, 64);
        drop(same);
        let staging = source.split_off_kind(8, AllocationKind::SaveStaging);
        assert_eq!(ledger.breakdown().editing, 40);
        assert_eq!(ledger.breakdown().save_staging, 8);
        drop((source, staging));
        assert_eq!(ledger.breakdown(), AllocationBreakdown::default());
    }

    #[test]
    fn business_buckets_include_unknown_and_platform_without_double_counting() {
        let ledger = AllocationLedger::new(Budget::Custom(256));
        let charges = [
            ledger.reserve_kind(AllocationKind::Parameters, 8).unwrap(),
            ledger.reserve_kind(AllocationKind::Gradients, 4).unwrap(),
            ledger.reserve_kind(AllocationKind::Editing, 2).unwrap(),
            ledger.reserve_kind(AllocationKind::Textures, 1).unwrap(),
            ledger.reserve_kind(AllocationKind::Platform, 3).unwrap(),
            ledger.reserve_kind(AllocationKind::Unknown, 5).unwrap(),
        ];
        let buckets = ledger.breakdown().business_buckets();
        assert_eq!(buckets, [8, 4, 2, 1, 8]);
        assert_eq!(buckets.into_iter().sum::<u64>(), ledger.snapshot().reserved);
        ledger.record_platform_bytes(99);
        assert_eq!(ledger.platform_delta_bytes(), Some(76));
        drop(charges);
    }

    #[test]
    fn last_capacity_is_single_winner_for_every_budget_tier() {
        let budgets = [
            Budget::Lite,
            Budget::Standard,
            Budget::Pro,
            Budget::Custom(Budget::STARTUP_BYTES + 4096),
        ];
        for budget in budgets {
            let ledger = AllocationLedger::new(budget);
            let barrier = Arc::new(Barrier::new(32));
            let winners = thread::scope(|scope| {
                let workers: Vec<_> = (0..32)
                    .map(|_| {
                        let barrier = barrier.clone();
                        let ledger = ledger.clone();
                        scope.spawn(move || {
                            barrier.wait();
                            ledger
                                .reserve_kind(AllocationKind::Reservation, budget.bytes())
                                .ok()
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .filter_map(|worker| worker.join().unwrap())
                    .collect::<Vec<_>>()
            });
            assert_eq!(winners.len(), 1, "tier {budget} admitted more than once");
            assert_eq!(ledger.snapshot().reserved, budget.bytes());
            drop(winners);
            assert_eq!(ledger.snapshot().reserved, 0);
            assert_eq!(ledger.snapshot().active, 0);
            assert_eq!(ledger.breakdown(), AllocationBreakdown::default());
        }
    }

    #[test]
    fn fault_cancel_and_delayed_release_leave_four_path_ledgers_clean() {
        let kinds = [
            AllocationKind::Sorting,
            AllocationKind::Densification,
            AllocationKind::SaveStaging,
            AllocationKind::Textures,
        ];
        for budget in [
            Budget::Lite,
            Budget::Standard,
            Budget::Pro,
            Budget::Custom(Budget::STARTUP_BYTES + 4096),
        ] {
            for kind in kinds {
                let ledger = AllocationLedger::new(budget);
                let scope = ledger.fault_scope();
                scope.inject_next_fault(kind, AllocationFault::Allocation);
                let pending = ledger.reserve_kind(kind, 128).unwrap();
                // The injected operation fails after admission. Dropping the
                // pending transaction is the same rollback used by create.
                assert!(matches!(
                    pending.commit_checked(),
                    Err(crate::AllocationError::Injected(
                        AllocationFault::Allocation
                    ))
                ));
                assert_eq!(ledger.snapshot().reserved, 0);
                assert_eq!(ledger.snapshot().active, 0);
                assert_eq!(ledger.breakdown(), AllocationBreakdown::default());
                drop(scope);

                let pending = ledger.reserve_kind(kind, 128).unwrap();
                drop(pending); // cancellation before publication
                assert_eq!(ledger.snapshot().reserved, 0);

                let pending = ledger.reserve_kind(kind, 128).unwrap();
                let live = pending.commit();
                let gate = Arc::new(Barrier::new(2));
                let (released, receive) = mpsc::channel();
                thread::scope(|scope| {
                    let gate_for_worker = gate.clone();
                    scope.spawn(move || {
                        // Keep the committed allocation alive across the
                        // observation to model delayed GPU completion.
                        released.send(()).unwrap();
                        gate_for_worker.wait();
                        drop(live);
                    });
                    receive.recv().unwrap();
                    assert_eq!(ledger.snapshot().active, 128);
                    gate.wait();
                });
                assert_eq!(ledger.snapshot().active, 0);
                assert_eq!(ledger.snapshot().reserved, 0);
            }
        }
    }

    #[test]
    fn rejected_split_preserves_the_original_reservation() {
        let ledger = AllocationLedger::new(Budget::Custom(512));
        let mut source = ledger.reserve_kind(AllocationKind::Sorting, 128).unwrap();
        assert!(matches!(
            source.try_split_off_kind(129, AllocationKind::SaveStaging),
            Err(ReservationError::Exceeds {
                requested: 129,
                available: 128,
            })
        ));
        assert_eq!(ledger.snapshot().reserved, 128);
        assert_eq!(ledger.breakdown().sorting, 128);
        assert_eq!(ledger.breakdown().save_staging, 0);
        let staging = source
            .try_split_off_kind(32, AllocationKind::SaveStaging)
            .unwrap();
        assert_eq!(ledger.breakdown().sorting, 96);
        assert_eq!(ledger.breakdown().save_staging, 32);
        drop((source, staging));
        assert_eq!(ledger.snapshot().reserved, 0);
        assert_eq!(ledger.breakdown(), AllocationBreakdown::default());
    }

    #[test]
    fn fault_scope_clears_unconsumed_queue_on_drop() {
        let ledger = AllocationLedger::new(Budget::Custom(512));
        {
            let scope = ledger.fault_scope();
            scope.inject_next_fault(AllocationKind::Textures, AllocationFault::DeviceLost);
        }
        assert_eq!(ledger.take_fault(AllocationKind::Textures), None);
    }
}
