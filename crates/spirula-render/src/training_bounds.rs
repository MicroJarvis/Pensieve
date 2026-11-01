//! Allocation-free resource bounds owned by the existing SH0 render pipeline.
use crate::{ForwardStatePolicy, TrainingForwardOptions};
use spirula_core::{ContextKey, DomainError, ErrorCode};

fn range(field: &str) -> DomainError {
    DomainError::try_new(
        ErrorCode::ValueOutOfRange,
        "training render bound exceeds supported shape",
    )
    .expect("message")
    .with_context(ContextKey::Field, field)
    .expect("field")
}

/// Logical owned host payload and accounted GPU buffers/staging, excluding
/// caller scene/model/loss gradients, allocator overhead, driver and RSS.
/// Bounds cover successful calls within the supplied pair/work caps; geometry
/// exceeding a cap is still rejected by the execution owner before emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingRenderBounds {
    pub source_count: u64,
    pub pixels: u64,
    pub tiles: u64,
    pub pair_bound: u64,
    pub candidate_visit_bound: u64,
    pub forward_host_peak_bytes: u64,
    pub forward_retained_host_bytes: u64,
    pub forward_gpu_peak_bytes: u64,
    pub backward_host_peak_bytes: u64,
    pub backward_gpu_peak_bytes: u64,
    /// Largest individual buffer, distinct from the total stage GPU peak.
    pub max_buffer_bytes: u64,
}

impl TrainingRenderBounds {
    /// Compute bounds without allocating arrays, creating a scene or opening
    /// a GPU. Byte-budget comparisons remain the caller's responsibility.
    pub fn for_shape(
        width: u32,
        height: u32,
        sources: u64,
        forward: TrainingForwardOptions,
    ) -> Result<Self, DomainError> {
        if sources == 0 || sources > i32::MAX as u64 {
            return Err(range("sources"));
        }
        if forward.state_policy != ForwardStatePolicy::Save {
            return Err(range("state_policy"));
        }
        let options = forward.composite.capped();
        let mut tile = options.tile;
        // Dimension validation must not conflate byte budgets with the bound
        // being queried. Execution still checks its actual byte allowance.
        tile.max_host_bytes = u64::MAX;
        let (tx, ty) = tile.dimensions(width, height, sources as usize)?;
        let tiles = u64::from(tx) * u64::from(ty);
        let pixels = u64::from(width) * u64::from(height);
        if pixels > options.max_pixels
            || pixels > options.sort.max_pixels
            || tiles > options.sort.max_tiles
            || pixels > u32::MAX as u64
        {
            return Err(range("image_size"));
        }
        let pairs = sources
            .checked_mul(tiles)
            .ok_or_else(|| range("pairs"))?
            .min(options.tile.max_pairs)
            .min(options.sort.max_pairs)
            .min(options.max_pairs);
        let visits = pairs
            .checked_mul(u64::from(tile.tile_size).pow(2))
            .ok_or_else(|| range("candidate_visits"))?;
        // Do not shrink pair storage based on a nominal per-pixel fanout.
        // Work caps can reject an actual execution with fewer contributing
        // layers; they are not geometry bounds.
        let mappings = sources
            .checked_mul(8)
            .and_then(|v| v.checked_add(256))
            .ok_or_else(|| range("host_bytes"))?;
        let forward_host_peak_bytes =
            crate::compositing::host_peak_bound(sources, pairs, tiles, pixels)?
                .checked_add(mappings)
                .ok_or_else(|| range("host_bytes"))?;
        let forward_retained_host_bytes = crate::forward::retained_upper_bytes(
            sources,
            pairs,
            tiles,
            pixels,
            ForwardStatePolicy::Save,
        )?;
        let sort = crate::sort_raster::sort_buffer_bounds(sources, pairs, tiles, pixels)?;
        let (tile_first, tile_second) = crate::gpu_tiles::tile_gpu_peaks(sources as u32, pairs)?;
        let composite =
            crate::compositing::composite_gpu_peak_bytes(sources, pairs, tiles, pixels)?;
        let forward_gpu_peak_bytes = tile_first
            .max(tile_second)
            .max(sort.first_peak)
            .max(sort.second_peak)
            .max(composite);
        let raster = crate::gpu_raster_vjp::raster_byte_bounds(sources, pairs, tiles, pixels)?;
        let (parameter_input, parameter_output, parameter_host, parameter_gpu) =
            crate::gpu_projection_vjp::gpu_projection_byte_bounds(sources as u32)?;
        let backward_host_peak_bytes = raster.host_peak.max(
            raster
                .retained
                .checked_add(parameter_host)
                .ok_or_else(|| range("host_bytes"))?,
        );
        let max_buffer_bytes = [
            64 * sources + 128,
            (crate::tiles::RECORD_WORDS * 4) as u64 * sources,
            8 * pairs,
            sort.state,
            sort.input,
            sort.readback,
            crate::compositing::composite_pack_bytes(sources, pairs, tiles)?,
            32 * pixels,
            raster.input,
            raster.output,
            parameter_input,
            parameter_output,
        ]
        .into_iter()
        .max()
        .expect("nonempty bounds");
        Ok(Self {
            source_count: sources,
            pixels,
            tiles,
            pair_bound: pairs,
            candidate_visit_bound: visits,
            forward_host_peak_bytes,
            forward_retained_host_bytes,
            forward_gpu_peak_bytes,
            backward_host_peak_bytes,
            backward_gpu_peak_bytes: raster.gpu_peak.max(parameter_gpu),
            max_buffer_bytes,
        })
    }
}
