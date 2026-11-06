//! Pinned Vulkan Efraimidis–Spirakis draw. No model mutation or implicit RNG.
//! Kept separate from MCMC/CDF and the future device-resident refinement owner.
use spirula_core::{CancelToken, DomainError, ErrorCode};

#[derive(Clone, Copy, Debug)]
pub struct NativeWeightedSampleBudget {
    pub max_sources: u32,
    pub max_host_bytes: u64,
}

#[derive(Debug)]
pub struct NativeWeightedSample {
    /// Order-preserving float-key bits, before sorting, one per source row.
    pub keys: Vec<u32>,
    /// Full stable order; masked and zero-weight rows are retained as in native.
    pub order: Vec<u32>,
    pub selected: Vec<u32>,
    /// Strictly negative keys only; the native draw may request more than this.
    pub eligible: u32,
    /// Owned vector payload; in-place sort uses stack scratch (excludes allocator/RSS).
    pub host_peak_bytes: u64,
}

pub(crate) fn error(code: ErrorCode, message: &str) -> DomainError {
    DomainError::try_new(code, message).expect("sampling error")
}

/// Shared input admission. No key generation, sort or state mutation.
pub(crate) fn validate_shape(
    weights: &[[f32; 2]],
    mask: Option<&[i32]>,
    count: u32,
    cancel: &CancelToken,
) -> Result<u32, DomainError> {
    cancel.check()?;
    let n = u32::try_from(weights.len()).map_err(|_| {
        error(
            ErrorCode::ValueOutOfRange,
            "weighted sampling source count overflow",
        )
    })?;
    if n == 0 || count == 0 || count > n || mask.is_some_and(|m| m.len() != weights.len()) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "weighted sampling shape/count",
        ));
    }
    Ok(n)
}

pub(crate) fn validate_weight(weight: &[f32; 2]) -> Result<(), DomainError> {
    if !weight.iter().all(|v| v.is_finite()) || weight[0] < 0.0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "invalid weighted sampling weights",
        ));
    }
    Ok(())
}

/// Exact integer source of the reference shader: seed, 256-wide block, lane.
pub fn native_refinement_hash(seed: u32, block: u32, lane: u32) -> u32 {
    let mut h = seed.wrapping_mul(0x0100_0193).rotate_left(16);
    h = (h ^ block).wrapping_mul(0x0100_0193).rotate_left(16);
    h = (h ^ lane).wrapping_mul(0x0100_0193);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// `weights` is the native interleaved float2 buffer; lane 1 is carried state,
/// not a denominator. A supplied mask admits a row iff its value is nonzero.
/// Hash==0 produces log(1)==+0: positive weight yields +Infinity, which sorts
/// last. Zero/zero produces NaN and is refused; the production profile has no
/// such row. IEEE signed zero keys otherwise preserve native radix ordering.
pub fn native_weighted_sample_cpu(
    weights: &[[f32; 2]],
    mask: Option<&[i32]>,
    count: u32,
    seed: u32,
    budget: NativeWeightedSampleBudget,
    cancel: &CancelToken,
) -> Result<NativeWeightedSample, DomainError> {
    let n = validate_shape(weights, mask, count, cancel)?;
    // Unstable sort with (key,source-index) gives exactly stable native order,
    // using no auxiliary allocation. Source indices also preserve signed zero.
    let peak = 8 * u64::from(n) + 4 * u64::from(count);
    if n > budget.max_sources || peak > budget.max_host_bytes {
        return Err(error(
            ErrorCode::AllocationFailed,
            "weighted sampling host budget",
        ));
    }
    let allocate = |len: usize| {
        let mut v = Vec::new();
        v.try_reserve_exact(len).map_err(|_| {
            error(
                ErrorCode::AllocationFailed,
                "weighted sampling allocation failed",
            )
        })?;
        Ok::<Vec<u32>, DomainError>(v)
    };
    let mut keys = allocate(weights.len())?;
    let mut order = allocate(weights.len())?;
    let mut selected = allocate(count as usize)?;
    let mut eligible = 0;
    for (i, weight) in weights.iter().enumerate() {
        if i.is_multiple_of(256) {
            cancel.check()?;
        }
        validate_weight(weight)?;
        let hash = native_refinement_hash(seed, i as u32 / 256, i as u32 % 256);
        let u = hash as f32 * (1.0 / 4_294_967_296.0);
        let key = if mask.is_some_and(|m| m[i] == 0) {
            0.0
        } else {
            weight[0] / (1.0 - u).max(1e-30).ln()
        };
        if key.is_nan() {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "NaN weighted sampling key",
            ));
        }
        eligible += u32::from(key < 0.0);
        let bits = key.to_bits();
        keys.push(
            bits ^ if bits >> 31 != 0 {
                u32::MAX
            } else {
                0x8000_0000
            },
        );
        order.push(i as u32);
    }
    cancel.check()?;
    order.sort_unstable_by_key(|&index| (keys[index as usize], index));
    cancel.check()?;
    selected.extend_from_slice(&order[..count as usize]);
    Ok(NativeWeightedSample {
        keys,
        order,
        selected,
        eligible,
        host_peak_bytes: peak,
    })
}
