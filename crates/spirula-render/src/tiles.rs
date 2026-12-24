//! P4-F03 projection and conservative AABB tile intersections, before sorting.
use crate::RenderRequest;
use spirula_core::{
    CancelToken, ContextKey, DomainError, ErrorCode, mat3_row_major, try_mat_mul, try_mat_vec,
    try_vec_sub, vec3_array,
};

pub const TILE_CONTRACT_VERSION: u32 = 3;
pub(crate) const RECORD_WORDS: usize = 17;

pub(crate) fn error(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("tile error")
        .with_context(ContextKey::Field, field)
        .expect("tile field")
}
fn range(field: &str) -> DomainError {
    error(
        ErrorCode::ValueOutOfRange,
        field,
        format!("tile extent or resource budget exceeded: {field}"),
    )
}

/// Explicit limits apply before allocation; no automatic tile coarsening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileBuildOptions {
    pub tile_size: u32,
    pub max_pairs: u64,
    pub max_tiles: u64,
    /// All owned host output/scratch allocations, excluding caller scene.
    pub max_host_bytes: u64,
    /// Accounted GPU buffers and staging, excluding existing caller resources.
    pub max_gpu_bytes: u64,
}
impl Default for TileBuildOptions {
    fn default() -> Self {
        Self {
            tile_size: 8,
            max_pairs: 1_000_000,
            max_tiles: 1_000_000,
            max_host_bytes: 256 << 20,
            max_gpu_bytes: 256 << 20,
        }
    }
}
impl TileBuildOptions {
    pub(crate) fn dimensions(
        self,
        width: u32,
        height: u32,
        n: usize,
    ) -> Result<(u32, u32), DomainError> {
        if self.tile_size == 0 || self.tile_size > 128 || !self.tile_size.is_power_of_two() {
            return Err(range("tile_size"));
        }
        if width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(range("image_size"));
        }
        if self.max_pairs == 0 || self.max_pairs > i32::MAX as u64 || self.max_tiles == 0 {
            return Err(range("pair_or_tile_budget"));
        }
        let tx = width.div_ceil(self.tile_size);
        let ty = height.div_ceil(self.tile_size);
        if u64::from(tx) * u64::from(ty) > self.max_tiles || n > i32::MAX as usize {
            return Err(range("tiles_or_splats"));
        }
        self.host_preflight(n, 0)?;
        Ok((tx, ty))
    }
    pub(crate) fn host_preflight(self, n: usize, pairs: u64) -> Result<u64, DomainError> {
        // Includes projected records, two GPU readback/packing copies, count/scan,
        // and output pairs. This upper bound deliberately exceeds Vec payloads.
        let bytes = (n as u64)
            .checked_mul(256)
            .and_then(|v| v.checked_add(pairs.checked_mul(32)?))
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(|| range("host_bytes"))?;
        if bytes > self.max_host_bytes {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "host_bytes",
                format!(
                    "tile host bytes required {bytes} exceed limit {}",
                    self.max_host_bytes
                ),
            ));
        }
        Ok(bytes)
    }
    pub(crate) fn pair_preflight(self, total: u64, n: usize) -> Result<(), DomainError> {
        let limit = self.max_pairs.min(i32::MAX as u64);
        if total > limit {
            return Err(error(
                ErrorCode::ValueOutOfRange,
                "max_pairs",
                format!("tile pair count {total} exceeds limit {limit}"),
            ));
        }
        self.host_preflight(n, total)?;
        Ok(())
    }

    pub(crate) fn debit_mask_host(mut self, bytes: u64) -> Result<Self, DomainError> {
        self.max_host_bytes = self
            .max_host_bytes
            .checked_sub(bytes)
            .ok_or_else(|| range("host_bytes"))?;
        Ok(self)
    }
}

/// Training-only tile liveness for an exact render grid.
///
/// `true` in the row-major input means the pixel participates in training.
/// Construct from the raw supervision mask only where every active training
/// term permits skipping masked pixels.
/// A tile stays live if any pixel in its clipped one-pixel halo is live,
/// matching Spirula C++ `9a24f099` `IntersectTile.cu::tile_active_kernel`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingTileMask {
    width: u32,
    height: u32,
    tile_size: u32,
    words: Vec<u32>,
}

impl TrainingTileMask {
    pub fn from_pixels(
        width: u32,
        height: u32,
        options: TileBuildOptions,
        raw_mask: &[bool],
        cancel: &CancelToken,
    ) -> Result<Self, DomainError> {
        cancel.check()?;
        let (tiles_x, tiles_y) = options.dimensions(width, height, 0)?;
        if raw_mask.len() as u64 != u64::from(width) * u64::from(height) {
            return Err(range("training_tile_mask_pixels"));
        }
        let word_count = (tiles_x as usize * tiles_y as usize).div_ceil(32);
        options
            .debit_mask_host(word_count as u64 * 4)?
            .host_preflight(0, 0)?;
        let mut words = vec![0; word_count];
        let tile_size = options.tile_size;
        for tile_y in 0..tiles_y {
            for tile_x in 0..tiles_x {
                cancel.check()?;
                let x_start = (tile_x * tile_size).saturating_sub(1) as usize;
                let x_end = ((tile_x + 1) * tile_size + 1).min(width) as usize;
                let y_start = (tile_y * tile_size).saturating_sub(1);
                let y_end = ((tile_y + 1) * tile_size + 1).min(height);
                if (y_start..y_end).any(|row| {
                    let base = (row * width) as usize;
                    raw_mask[base + x_start..base + x_end].contains(&true)
                }) {
                    let tile = (tile_y * tiles_x + tile_x) as usize;
                    words[tile / 32] |= 1 << (tile % 32);
                }
            }
        }
        Ok(Self {
            width,
            height,
            tile_size,
            words,
        })
    }

    pub(crate) fn validate_grid(
        &self,
        width: u32,
        height: u32,
        tile_size: u32,
    ) -> Result<(), DomainError> {
        if (self.width, self.height, self.tile_size) != (width, height, tile_size) {
            return Err(range("training_tile_mask_grid"));
        }
        Ok(())
    }

    pub(crate) fn host_bytes(&self) -> u64 {
        self.words.capacity() as u64 * 4
    }

    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }

    fn keeps(&self, tile: usize) -> bool {
        self.words[tile / 32] & (1 << (tile % 32)) != 0
    }
}

fn active_tiles(
    bounds: [u32; 4],
    tiles_x: u32,
    mask: Option<&TrainingTileMask>,
) -> impl Iterator<Item = usize> + '_ {
    (bounds[1]..bounds[3])
        .flat_map(move |row| (bounds[0]..bounds[2]).map(move |col| (row * tiles_x + col) as usize))
        .filter(move |&tile| mask.is_none_or(|mask| mask.keeps(tile)))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedTileSplat {
    pub source_index: usize,
    pub pixel: [f64; 2],
    /// Positive axial depth for sorting. Ray distance is separate.
    pub depth: f64,
    pub ray_depth: f64,
    pub radius_px: [f64; 2],
    /// Reference dimensionless view radius (world support sphere / distance).
    /// Zero outside the native clipped AABB even for conservative coverage.
    /// This is independent of the pixel-space footprint above.
    pub normalized_radius: f64,
    /// Symmetric blurred 2D covariance [xx, xy, yy].
    pub covariance: [f64; 3],
    pub opacity: f64,
    /// Half-open integer tile bounds [xmin, ymin, xmax, ymax].
    pub tile_bounds: [u32; 4],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilePair {
    pub tile_id: usize,
    pub source_index: usize,
}
/// One source's contiguous pair range. Source-major order is intentional;
/// P4-F04 owns tile/depth sorting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileCoverage {
    pub source_index: usize,
    pub pair_offset: usize,
    pub pair_count: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TileBins {
    pub contract_version: u32,
    pub width: u32,
    pub height: u32,
    /// Cutoff used to cull/project this candidate set; zero only for empty input.
    pub projection_alpha_cutoff: f64,
    pub tile_size: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// One entry per source; culled entries are None, indices remain stable.
    pub projected: Vec<Option<ProjectedTileSplat>>,
    pub coverage: Vec<TileCoverage>,
    pub pairs: Vec<TilePair>,
    /// Inclusive scan of each source's intersection count.
    pub inclusive_offsets: Vec<u32>,
    pub training_tile_mask: Option<TrainingTileMask>,
}
impl TileBins {
    pub fn empty(width: u32, height: u32, options: TileBuildOptions) -> Result<Self, DomainError> {
        finish(width, height, options, vec![], vec![], vec![], 0.0, None)
    }
    pub fn tile_count(&self) -> usize {
        self.tiles_x as usize * self.tiles_y as usize
    }
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.contract_version != TILE_CONTRACT_VERSION {
            return Err(error(
                ErrorCode::UnsupportedVersion,
                "contract_version",
                "unsupported tile contract",
            ));
        }
        if !self.projection_alpha_cutoff.is_finite()
            || self.projection_alpha_cutoff < 0.0
            || self.projection_alpha_cutoff > 1.0
            || (!self.projected.is_empty() && self.projection_alpha_cutoff == 0.0)
        {
            return Err(range("projection_alpha_cutoff"));
        }
        let options = TileBuildOptions {
            tile_size: self.tile_size,
            max_pairs: i32::MAX as u64,
            max_tiles: u64::MAX,
            max_host_bytes: u64::MAX,
            ..TileBuildOptions::default()
        };
        let (tx, ty) = options.dimensions(self.width, self.height, self.projected.len())?;
        if let Some(mask) = &self.training_tile_mask {
            mask.validate_grid(self.width, self.height, self.tile_size)?;
        }
        if (tx, ty) != (self.tiles_x, self.tiles_y)
            || self.coverage.len() != self.projected.len()
            || self.inclusive_offsets.len() != self.projected.len()
        {
            return Err(range("tile_structure"));
        }
        let mut end = 0usize;
        for (i, c) in self.coverage.iter().enumerate() {
            if c.source_index != i || c.pair_offset != end {
                return Err(range("coverage"));
            }
            let expected = if let Some(p) = self.projected[i] {
                let b = p.tile_bounds;
                if p.source_index != i
                    || b[0] >= b[2]
                    || b[1] >= b[3]
                    || b[2] > tx
                    || b[3] > ty
                    || !p
                        .pixel
                        .iter()
                        .chain(p.radius_px.iter())
                        .chain(p.covariance.iter())
                        .all(|v| v.is_finite())
                    || p.radius_px.iter().any(|v| *v < 0.0)
                    || !p.normalized_radius.is_finite()
                    || !(0.0..=1.0).contains(&p.normalized_radius)
                    || !p.depth.is_finite()
                    || p.depth <= 0.0
                    || !p.ray_depth.is_finite()
                    || p.ray_depth < p.depth
                    || !p.opacity.is_finite()
                    || !(0.0..=1.0).contains(&p.opacity)
                    || p.covariance[0] <= 0.0
                    || p.covariance[2] <= 0.0
                    || !(p.covariance[0] * p.covariance[2] - p.covariance[1] * p.covariance[1])
                        .is_finite()
                    || p.covariance[0] * p.covariance[2] - p.covariance[1] * p.covariance[1] <= 0.0
                {
                    return Err(range("projected"));
                }
                if self.training_tile_mask.is_some() {
                    c.pair_count
                } else {
                    ((b[2] - b[0]) as usize) * ((b[3] - b[1]) as usize)
                }
            } else {
                0
            };
            end = end.checked_add(expected).ok_or_else(|| range("coverage"))?;
            if c.pair_count != expected
                || end > self.pairs.len()
                || self.inclusive_offsets[i] as usize != end
            {
                return Err(range("scan"));
            }
            if let Some(p) = self.projected[i] {
                let b = p.tile_bounds;
                let expected =
                    active_tiles(b, tx, self.training_tile_mask.as_ref()).map(|tile_id| TilePair {
                        tile_id,
                        source_index: i,
                    });
                if !self.pairs[c.pair_offset..end].iter().copied().eq(expected) {
                    return Err(range("pairs"));
                }
            }
        }
        if end != self.pairs.len() {
            return Err(range("pairs"));
        }
        Ok(())
    }
}
pub struct CpuTileBuilder;
impl CpuTileBuilder {
    pub fn build(
        request: &RenderRequest,
        options: TileBuildOptions,
    ) -> Result<TileBins, DomainError> {
        Self::build_with_training_tile_mask(request, options, None)
    }

    pub fn build_with_training_tile_mask(
        request: &RenderRequest,
        options: TileBuildOptions,
        mask: Option<TrainingTileMask>,
    ) -> Result<TileBins, DomainError> {
        validate_request(request)?;
        let options = if let Some(mask) = &mask {
            mask.validate_grid(
                request.camera.width(),
                request.camera.height(),
                options.tile_size,
            )?;
            options.debit_mask_host(mask.host_bytes())?
        } else {
            options
        };
        let (tx, ty) = options.dimensions(
            request.camera.width(),
            request.camera.height(),
            request.scene.len(),
        )?;
        let mut projected = Vec::with_capacity(request.scene.len());
        let mut offsets = Vec::with_capacity(request.scene.len());
        let mut total = 0u64;
        for i in 0..request.scene.len() {
            let p = project(request, i, options.tile_size, tx, ty)?;
            if let Some(p) = p {
                let b = p.tile_bounds;
                let count = if mask.is_some() {
                    active_tiles(b, tx, mask.as_ref()).count() as u64
                } else {
                    u64::from(b[2] - b[0]) * u64::from(b[3] - b[1])
                };
                total = total.checked_add(count).ok_or_else(|| range("max_pairs"))?;
            }
            options.pair_preflight(total, request.scene.len())?;
            offsets.push(total as u32);
            projected.push(p);
        }
        let mut pairs = Vec::with_capacity(total as usize);
        for p in projected.iter().flatten() {
            pairs.extend(
                active_tiles(p.tile_bounds, tx, mask.as_ref()).map(|tile_id| TilePair {
                    tile_id,
                    source_index: p.source_index,
                }),
            );
        }
        finish(
            request.camera.width(),
            request.camera.height(),
            options,
            projected,
            offsets,
            pairs,
            request.thresholds.alpha_cutoff,
            mask,
        )
    }
    pub fn build_empty(
        width: u32,
        height: u32,
        options: TileBuildOptions,
    ) -> Result<TileBins, DomainError> {
        TileBins::empty(width, height, options)
    }
}
pub(crate) fn validate_request(request: &RenderRequest) -> Result<(), DomainError> {
    validate_input(crate::scene::RenderInput::Host(request))
}

pub(crate) fn validate_input(request: crate::scene::RenderInput<'_>) -> Result<(), DomainError> {
    request.validate()?;
    if request.camera().distortion().coefficients() != [0.0; 4] {
        return Err(error(
            ErrorCode::UnimplementedOption,
            "distortion",
            "projection tiles currently require undistorted pinhole camera",
        ));
    }
    if request.thresholds().alpha_cutoff <= 0.0 {
        return Err(error(
            ErrorCode::ValueOutOfRange,
            "alpha_cutoff",
            "projection requires positive alpha cutoff",
        ));
    }
    Ok(())
}
fn project(
    request: &RenderRequest,
    i: usize,
    tile: u32,
    tx: u32,
    ty: u32,
) -> Result<Option<ProjectedTileSplat>, DomainError> {
    let pose = request.camera.pose();
    let view = pose.rotation().transpose();
    let splat = &request.scene.splats()[i];
    let gl = try_mat_vec(view, try_vec_sub(splat.mean(), pose.translation())?)?;
    let depth = -gl.z;
    if depth <= 0.0 {
        return Ok(None);
    }
    let opacity = splat.opacity();
    if opacity < request.thresholds.alpha_cutoff {
        return Ok(None);
    }
    let [fx, fy, cx, cy] = request.camera.intrinsics();
    let pixel = [fx * gl.x / depth + cx, -fy * gl.y / depth + cy];
    let jx = [
        fx / depth,
        0.0,
        (fx * gl.x / depth).clamp(
            -0.15 * f64::from(request.camera.width()) - cx,
            1.15 * f64::from(request.camera.width()) - cx,
        ) / depth,
    ];
    // Camera y is upward and z negative; pixel y is downward.
    let jy = [
        0.0,
        -fy / depth,
        (-fy * gl.y / depth).clamp(
            -0.15 * f64::from(request.camera.height()) - cy,
            1.15 * f64::from(request.camera.height()) - cy,
        ) / depth,
    ];
    let axis = mat3_row_major(&try_mat_mul(view, request.rotation_matrix(i))?);
    let scales = vec3_array(&splat.scales());
    let mut cov = [0.3, 0.0, 0.3];
    for k in 0..3 {
        let ax = (jx[0] * axis[k] + jx[1] * axis[3 + k] + jx[2] * axis[6 + k]) * scales[k];
        let ay = (jy[0] * axis[k] + jy[1] * axis[3 + k] + jy[2] * axis[6 + k]) * scales[k];
        cov[0] += ax * ax;
        cov[1] += ax * ay;
        cov[2] += ay * ay;
    }
    let extend = (2.0 * (opacity / request.thresholds.alpha_cutoff).ln())
        .sqrt()
        .min(3.33);
    let radius = [extend * cov[0].sqrt(), extend * cov[2].sqrt()];
    let det = cov[0] * cov[2] - cov[1] * cov[1];
    if !det.is_finite()
        || !pixel
            .iter()
            .chain(radius.iter())
            .chain(cov.iter())
            .all(|v| v.is_finite())
    {
        return Err(range("projection"));
    }
    if det <= 0.0 {
        return Ok(None);
    }
    let bounds = [
        pixel[0] - radius[0],
        pixel[1] - radius[1],
        pixel[0] + radius[0],
        pixel[1] + radius[1],
    ];
    let w = f64::from(request.camera.width());
    let h = f64::from(request.camera.height());
    if bounds[2] <= 0.0 || bounds[3] <= 0.0 || bounds[0] >= w || bounds[1] >= h {
        return Ok(None);
    }
    // run_packed_mask gates training visibility. Generic compositing can
    // still sample the last half pixel even when the view statistic is zero.
    let defined = native_extent(
        bounds[2].clamp(0.0, w - 1.0) - bounds[0].clamp(0.0, w - 1.0),
        bounds[3].clamp(0.0, h - 1.0) - bounds[1].clamp(0.0, h - 1.0),
    );
    if request.projection_policy == crate::ProjectionPolicy::NativeTraining && !defined {
        return Ok(None);
    }
    // Conservative full precision AABB, with the reference pixel-center shift.
    // Reference 16-bit quantization and ellipse rejection are not applied.
    let ts = f64::from(tile);
    let b = [
        ((bounds[0].max(0.0) + 0.5) / ts).floor().min(f64::from(tx)) as u32,
        ((bounds[1].max(0.0) + 0.5) / ts).floor().min(f64::from(ty)) as u32,
        ((bounds[2].min(w) + 0.5) / ts).ceil().min(f64::from(tx)) as u32,
        ((bounds[3].min(h) + 0.5) / ts).ceil().min(f64::from(ty)) as u32,
    ];
    if b[0] >= b[2] || b[1] >= b[3] {
        return Ok(None);
    }
    Ok(Some(ProjectedTileSplat {
        source_index: i,
        pixel,
        depth,
        ray_depth: (gl.x * gl.x + gl.y * gl.y + gl.z * gl.z).sqrt(),
        radius_px: radius,
        normalized_radius: if defined {
            view_radius(request, i)?
        } else {
            0.0
        },
        covariance: cov,
        opacity,
        tile_bounds: b,
    }))
}

fn native_extent(width: f64, height: f64) -> bool {
    width > 1e-3 && height > 1e-3
}

#[test]
fn native_extent_is_strict_on_both_axes() {
    let limit = 1e-3_f64;
    for (extent, keep) in [
        (limit.next_down(), false),
        (limit, false),
        (limit.next_up(), true),
    ] {
        assert_eq!(native_extent(1., extent), keep);
        assert_eq!(native_extent(extent, 1.), keep);
    }
}

/// Pinned view_radius_3dgs for a surviving projection.
/// The fixed 255 is the reference support cutoff, not a screen pixel scale.
fn view_radius(request: &RenderRequest, index: usize) -> Result<f64, DomainError> {
    let splat = &request.scene.splats()[index];
    let extend = (2.0 * (255.0 * splat.opacity()).max(1.0).ln()).sqrt();
    let radius = splat.scale_log().max().exp() * extend;
    let distance = (splat.mean() - request.camera.pose().translation()).norm();
    let result =
        radius / (distance.max(radius) + (distance * distance - radius * radius).max(0.0).sqrt());
    if !result.is_finite() || !(0.0..=1.0).contains(&result) {
        return Err(range("normalized_radius"));
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish(
    width: u32,
    height: u32,
    options: TileBuildOptions,
    projected: Vec<Option<ProjectedTileSplat>>,
    inclusive_offsets: Vec<u32>,
    pairs: Vec<TilePair>,
    projection_alpha_cutoff: f64,
    training_tile_mask: Option<TrainingTileMask>,
) -> Result<TileBins, DomainError> {
    let (tx, ty) = options.dimensions(width, height, projected.len())?;
    options.pair_preflight(pairs.len() as u64, projected.len())?;
    let mut start = 0;
    let coverage = inclusive_offsets
        .iter()
        .enumerate()
        .map(|(source_index, &end)| {
            let end = end as usize;
            let c = TileCoverage {
                source_index,
                pair_offset: start,
                pair_count: end.saturating_sub(start),
            };
            start = end;
            c
        })
        .collect();
    let bins = TileBins {
        contract_version: TILE_CONTRACT_VERSION,
        projection_alpha_cutoff,
        width,
        height,
        tile_size: options.tile_size,
        tiles_x: tx,
        tiles_y: ty,
        projected,
        coverage,
        pairs,
        inclusive_offsets,
        training_tile_mask,
    };
    bins.validate()?;
    Ok(bins)
}
