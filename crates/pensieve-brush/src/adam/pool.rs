//! Preallocated GPU buffer capacity planner and fused, zero-`unsafe` CubeCL
//! lifecycle kernels for `PhotoTrainer` (A6: Zero-Churn Buffer Lifecycle).
//!
//! Keeps Adam moments and densification statistics inside capacity-planned GPU
//! buffers (`1.25×` geometric growth, strictly bounded by VRAM budget and
//! `max_splats`, automatically shrinking after heavy pruning) and replaces
//! multi-pass Burn `select`/`select_assign`/`cat` chains with single-pass
//! fused GPU kernels.
use brush_cube::{CubeDim, CubeTensor, MainBackendBase, is_finite_f32};
use burn::backend::{
    Backend, Dispatch, ExtensionType, backend_extension,
    fusion::custom::TensorSpec,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl::calculate_cube_count_elemwise;
use burn::tensor::{DType, Int, Shape, Tensor};

const WG_SIZE: u32 = 256;

/// Geometric capacity headroom (`5/4 = 1.25×`) used when adaptive refinement
/// grows GPU buffers, balancing zero-churn reuse against tight VRAM footprint.
pub const PREALLOC_GROWTH_NUMERATOR: usize = 5;
pub const PREALLOC_GROWTH_DENOMINATOR: usize = 4;

/// Minimum unused row slack required before shrinking an over-provisioned
/// buffer after heavy pruning (`capacity > required * 2 && slack > 4096`).
pub const PREALLOC_SHRINK_MIN_SLACK: usize = 4_096;

/// Plan GPU buffer row capacity for `required` active splats given the current
/// backing capacity and hard `max_allowed` ceiling (from VRAM budget +
/// `DensificationConfig::max_splats`).
///
/// - Reuses `current_capacity` with zero reallocation whenever
///   `required <= current_capacity <= ceiling`, unless heavy pruning left
///   `> 2×` over-provisioning with more than `PREALLOC_SHRINK_MIN_SLACK` rows.
/// - Grows geometrically by `1.25×` (`ceil(required * 5 / 4)`) strictly
///   clamped to `[required, max(max_allowed, required)]`.
pub const fn plan_buffer_capacity(
    required: usize,
    current_capacity: usize,
    max_allowed: usize,
) -> usize {
    if required == 0 {
        return 0;
    }
    let ceiling = if max_allowed > required {
        max_allowed
    } else {
        required
    };
    if required <= current_capacity && current_capacity <= ceiling {
        let slack = current_capacity - required;
        if current_capacity > required.saturating_mul(2) && slack > PREALLOC_SHRINK_MIN_SLACK {
            let shrunk = required
                .saturating_mul(PREALLOC_GROWTH_NUMERATOR)
                .div_ceil(PREALLOC_GROWTH_DENOMINATOR);
            if shrunk > ceiling {
                return ceiling;
            }
            if shrunk < required {
                return required;
            }
            return shrunk;
        }
        return current_capacity;
    }
    let grown = required
        .saturating_mul(PREALLOC_GROWTH_NUMERATOR)
        .div_ceil(PREALLOC_GROWTH_DENOMINATOR);
    if grown > ceiling {
        ceiling
    } else if grown < required {
        required
    } else {
        grown
    }
}

/// Total Adam moment storage bytes per splat row across all 6 moment tensors:
/// - `transform.{first,second}`: `2 * 10 = 20` floats
/// - `color.first`: `3 * sh_count` floats, `color.second`: `1` float
/// - `opacity.{first,second}`: `2` floats
pub const fn adam_bytes_per_splat(sh_count: usize) -> u64 {
    let floats_per_splat = 23u64.saturating_add((sh_count as u64).saturating_mul(3));
    floats_per_splat.saturating_mul(4)
}

/// Extra GPU ledger bytes occupied by preallocated Adam slack rows
/// (`capacity - active_len`). Active rows are already charged via
/// `GaussianLayout::estimate(active_len, degree)`.
pub const fn adam_pool_slack_bytes(active_len: usize, capacity: usize, sh_count: usize) -> u64 {
    capacity
        .saturating_sub(active_len)
        .saturating_mul(adam_bytes_per_splat(sh_count) as usize) as u64
}

#[derive(Clone, Copy, Debug)]
struct StatsAccumArgs {
    n: u32,
}

#[derive(Clone, Copy, Debug)]
struct ZeroLenArgs {
    len: u32,
}

#[derive(Clone, Debug)]
struct RemapRowsArgs {
    out_shape: Shape,
    final_n: u32,
    new_cap: u32,
    row_elems: u32,
}

#[derive(Clone, Copy, Debug)]
struct ResetInPlaceArgs {
    n_reset: u32,
    old_n: u32,
    final_n: u32,
    row_elems: u32,
}

#[derive(ExtensionType)]
#[extension_type(fusion)]
struct StatsTripleOut<B: Backend> {
    grad_sum: FloatTensor<B>,
    vis_count: FloatTensor<B>,
    max_radius: FloatTensor<B>,
}

#[derive(ExtensionType)]
#[extension_type(fusion)]
struct PairOut<B: Backend> {
    first: FloatTensor<B>,
    second: FloatTensor<B>,
}

fn stats_accum_meta(
    grad_sum: &TensorSpec,
    vis_count: &TensorSpec,
    max_radius: &TensorSpec,
    _refine_weight: &TensorSpec,
    _visible: &TensorSpec,
    _step_radius: &TensorSpec,
    _args: &StatsAccumArgs,
) -> StatsTripleOutMetadata {
    StatsTripleOutMetadata {
        grad_sum: grad_sum.clone(),
        vis_count: vis_count.clone(),
        max_radius: max_radius.clone(),
    }
}

fn stats_zero_meta(
    grad_sum: &TensorSpec,
    vis_count: &TensorSpec,
    max_radius: &TensorSpec,
    _args: &ZeroLenArgs,
) -> StatsTripleOutMetadata {
    StatsTripleOutMetadata {
        grad_sum: grad_sum.clone(),
        vis_count: vis_count.clone(),
        max_radius: max_radius.clone(),
    }
}

fn pair_zero_meta(first: &TensorSpec, second: &TensorSpec, _args: &ZeroLenArgs) -> PairOutMetadata {
    PairOutMetadata {
        first: first.clone(),
        second: second.clone(),
    }
}

fn remap_rows_meta(
    src: &TensorSpec,
    _src_indices: &TensorSpec,
    args: &RemapRowsArgs,
) -> TensorSpec {
    TensorSpec::new(args.out_shape.clone(), src.dtype)
}

fn reset_in_place_meta(
    buf: &TensorSpec,
    _reset_indices: &TensorSpec,
    _args: &ResetInPlaceArgs,
) -> TensorSpec {
    buf.clone()
}

#[backend_extension(Cube, Fusion)]
trait PoolOps: Backend {
    #[fusion(meta = stats_accum_meta)]
    fn accumulate_densify_stats(
        grad_sum: FloatTensor<Self>,
        vis_count: FloatTensor<Self>,
        max_radius: FloatTensor<Self>,
        refine_weight: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        step_radius: FloatTensor<Self>,
        args: StatsAccumArgs,
    ) -> StatsTripleOut<Self>;

    #[fusion(meta = stats_zero_meta)]
    fn zero_densify_stats(
        grad_sum: FloatTensor<Self>,
        vis_count: FloatTensor<Self>,
        max_radius: FloatTensor<Self>,
        args: ZeroLenArgs,
    ) -> StatsTripleOut<Self>;

    #[fusion(meta = pair_zero_meta)]
    fn zero_pair_prefix(
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        args: ZeroLenArgs,
    ) -> PairOut<Self>;

    #[fusion(meta = remap_rows_meta)]
    fn remap_rows(
        src: FloatTensor<Self>,
        src_indices: IntTensor<Self>,
        args: RemapRowsArgs,
    ) -> FloatTensor<Self>;

    #[fusion(meta = reset_in_place_meta)]
    fn reset_rows_and_tail_in_place(
        buf: FloatTensor<Self>,
        reset_indices: IntTensor<Self>,
        args: ResetInPlaceArgs,
    ) -> FloatTensor<Self>;
}

mod kernels {
    use super::is_finite_f32;
    use cubecl::prelude::*;

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
    pub fn accumulate_densify_stats_kernel(
        grad_sum: &mut Tensor<f32>,
        vis_count: &mut Tensor<f32>,
        max_radius: &mut Tensor<f32>,
        refine_weight: &Tensor<f32>,
        visible: &Tensor<f32>,
        step_radius: &Tensor<f32>,
        n: u32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= n {
            terminate!();
        }
        let idx = gid as usize;
        let w = refine_weight[idx];
        let w_clean = select(is_finite_f32(w) && w > 0.0f32, w, 0.0f32);
        let v = visible[idx];
        let v_clean = select(is_finite_f32(v) && v > 0.0f32, v, 0.0f32);
        let r = step_radius[idx];
        let r_clean = select(is_finite_f32(r) && r > 0.0f32, r, 0.0f32);

        grad_sum[idx] = grad_sum[idx] + w_clean;
        vis_count[idx] = vis_count[idx] + v_clean;
        let prev_r = max_radius[idx];
        max_radius[idx] = select(r_clean > prev_r, r_clean, prev_r);
    }

    #[cube(launch)]
    pub fn zero_triple_prefix_kernel(
        a: &mut Tensor<f32>,
        b: &mut Tensor<f32>,
        c: &mut Tensor<f32>,
        len: u32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= len {
            terminate!();
        }
        let idx = gid as usize;
        a[idx] = 0.0f32;
        b[idx] = 0.0f32;
        c[idx] = 0.0f32;
    }

    #[cube(launch)]
    pub fn zero_pair_prefix_kernel(a: &mut Tensor<f32>, b: &mut Tensor<f32>, len: u32) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= len {
            terminate!();
        }
        let idx = gid as usize;
        a[idx] = 0.0f32;
        b[idx] = 0.0f32;
    }

    #[cube(launch)]
    pub fn remap_rows_kernel(
        src: &Tensor<f32>,
        src_indices: &Tensor<i32>,
        dst: &mut Tensor<f32>,
        final_n: u32,
        total_elems: u32,
        row_elems: u32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= total_elems {
            terminate!();
        }
        let dst_row = gid / row_elems;
        let col = gid - dst_row * row_elems;
        if dst_row >= final_n {
            dst[gid as usize] = 0.0f32;
            terminate!();
        }
        let src_row = src_indices[dst_row as usize];
        if src_row < 0i32 {
            dst[gid as usize] = 0.0f32;
        } else {
            let src_idx = (src_row as u32 * row_elems + col) as usize;
            dst[gid as usize] = src[src_idx];
        }
    }

    #[cube(launch)]
    pub fn zero_indexed_rows_kernel(
        buf: &mut Tensor<f32>,
        reset_indices: &Tensor<i32>,
        total_reset_elems: u32,
        row_elems: u32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= total_reset_elems {
            terminate!();
        }
        let r = gid / row_elems;
        let col = gid - r * row_elems;
        let row = reset_indices[r as usize];
        if row >= 0i32 {
            let idx = (row as u32 * row_elems + col) as usize;
            buf[idx] = 0.0f32;
        }
    }

    #[cube(launch)]
    pub fn zero_row_tail_kernel(buf: &mut Tensor<f32>, start_elem: u32, tail_elems: u32) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= tail_elems {
            terminate!();
        }
        buf[(start_elem + gid) as usize] = 0.0f32;
    }
}

fn ensure_contiguous(t: CubeTensor) -> CubeTensor {
    if t.is_contiguous() { t } else { t.copy() }
}

fn ensure_unique_contiguous(t: CubeTensor) -> CubeTensor {
    if t.can_mut() && t.is_contiguous() {
        t
    } else {
        t.copy()
    }
}

impl PoolOps for MainBackendBase {
    fn accumulate_densify_stats(
        grad_sum: FloatTensor<Self>,
        vis_count: FloatTensor<Self>,
        max_radius: FloatTensor<Self>,
        refine_weight: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        step_radius: FloatTensor<Self>,
        args: StatsAccumArgs,
    ) -> StatsTripleOut<Self> {
        let grad_sum = ensure_unique_contiguous(grad_sum);
        let vis_count = ensure_unique_contiguous(vis_count);
        let max_radius = ensure_unique_contiguous(max_radius);
        let refine_weight = ensure_contiguous(refine_weight);
        let visible = ensure_contiguous(visible);
        let step_radius = ensure_contiguous(step_radius);

        if args.n > 0 {
            let client = grad_sum.client.clone();
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, args.n as usize, cube_dim);
            kernels::accumulate_densify_stats_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                grad_sum.clone().into_tensor_arg(),
                vis_count.clone().into_tensor_arg(),
                max_radius.clone().into_tensor_arg(),
                refine_weight.into_tensor_arg(),
                visible.into_tensor_arg(),
                step_radius.into_tensor_arg(),
                args.n,
            );
        }
        StatsTripleOut {
            grad_sum,
            vis_count,
            max_radius,
        }
    }

    fn zero_densify_stats(
        grad_sum: FloatTensor<Self>,
        vis_count: FloatTensor<Self>,
        max_radius: FloatTensor<Self>,
        args: ZeroLenArgs,
    ) -> StatsTripleOut<Self> {
        let grad_sum = ensure_unique_contiguous(grad_sum);
        let vis_count = ensure_unique_contiguous(vis_count);
        let max_radius = ensure_unique_contiguous(max_radius);

        if args.len > 0 {
            let client = grad_sum.client.clone();
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, args.len as usize, cube_dim);
            kernels::zero_triple_prefix_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                grad_sum.clone().into_tensor_arg(),
                vis_count.clone().into_tensor_arg(),
                max_radius.clone().into_tensor_arg(),
                args.len,
            );
        }
        StatsTripleOut {
            grad_sum,
            vis_count,
            max_radius,
        }
    }

    fn zero_pair_prefix(
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        args: ZeroLenArgs,
    ) -> PairOut<Self> {
        let first = ensure_unique_contiguous(first);
        let second = ensure_unique_contiguous(second);

        if args.len > 0 {
            let client = first.client.clone();
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, args.len as usize, cube_dim);
            kernels::zero_pair_prefix_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                first.clone().into_tensor_arg(),
                second.clone().into_tensor_arg(),
                args.len,
            );
        }
        PairOut { first, second }
    }

    fn remap_rows(
        src: FloatTensor<Self>,
        src_indices: IntTensor<Self>,
        args: RemapRowsArgs,
    ) -> FloatTensor<Self> {
        let src = ensure_contiguous(src);
        let src_indices = ensure_contiguous(src_indices);
        debug_assert_eq!(src.dtype, DType::F32);
        debug_assert_eq!(src_indices.dtype, DType::I32);

        let client = src.client.clone();
        let device = src.device.clone();
        let total_elems = args.new_cap as usize * args.row_elems as usize;
        let handle = client.empty(total_elems * DType::F32.size());
        let dst =
            CubeTensor::new_contiguous(client.clone(), device, args.out_shape, handle, DType::F32);

        if total_elems > 0 {
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, total_elems, cube_dim);
            kernels::remap_rows_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                src.into_tensor_arg(),
                src_indices.into_tensor_arg(),
                dst.clone().into_tensor_arg(),
                args.final_n,
                total_elems as u32,
                args.row_elems,
            );
        }
        dst
    }

    fn reset_rows_and_tail_in_place(
        buf: FloatTensor<Self>,
        reset_indices: IntTensor<Self>,
        args: ResetInPlaceArgs,
    ) -> FloatTensor<Self> {
        let buf = ensure_unique_contiguous(buf);
        let reset_indices = ensure_contiguous(reset_indices);
        let client = buf.client.clone();
        let cube_dim = CubeDim::new_1d(WG_SIZE);

        if args.n_reset > 0 && args.row_elems > 0 {
            let total_reset = args.n_reset as usize * args.row_elems as usize;
            let cube_count = calculate_cube_count_elemwise(&client, total_reset, cube_dim);
            kernels::zero_indexed_rows_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                buf.clone().into_tensor_arg(),
                reset_indices.into_tensor_arg(),
                total_reset as u32,
                args.row_elems,
            );
        }
        if args.final_n > args.old_n && args.row_elems > 0 {
            let start_elem = args.old_n * args.row_elems;
            let tail_elems = (args.final_n - args.old_n) * args.row_elems;
            let cube_count = calculate_cube_count_elemwise(&client, tail_elems as usize, cube_dim);
            kernels::zero_row_tail_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                buf.clone().into_tensor_arg(),
                start_elem,
                tail_elems,
            );
        }
        buf
    }
}

pub(crate) fn accumulate_densify_stats(
    grad_sum: Tensor<1>,
    vis_count: Tensor<1>,
    max_radius: Tensor<1>,
    refine_weight: Tensor<1>,
    visible: Tensor<1>,
    step_radius: Tensor<1>,
    n: usize,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let out = <Dispatch as PoolOps>::accumulate_densify_stats(
        grad_sum.into_dispatch(),
        vis_count.into_dispatch(),
        max_radius.into_dispatch(),
        refine_weight.into_dispatch(),
        visible.into_dispatch(),
        step_radius.into_dispatch(),
        StatsAccumArgs { n: n as u32 },
    );
    (
        Tensor::from_dispatch(out.grad_sum),
        Tensor::from_dispatch(out.vis_count),
        Tensor::from_dispatch(out.max_radius),
    )
}

pub(crate) fn zero_densify_stats(
    grad_sum: Tensor<1>,
    vis_count: Tensor<1>,
    max_radius: Tensor<1>,
    len: usize,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let out = <Dispatch as PoolOps>::zero_densify_stats(
        grad_sum.into_dispatch(),
        vis_count.into_dispatch(),
        max_radius.into_dispatch(),
        ZeroLenArgs { len: len as u32 },
    );
    (
        Tensor::from_dispatch(out.grad_sum),
        Tensor::from_dispatch(out.vis_count),
        Tensor::from_dispatch(out.max_radius),
    )
}

pub(crate) fn zero_pair_prefix(
    first: Tensor<1>,
    second: Tensor<1>,
    len: usize,
) -> (Tensor<1>, Tensor<1>) {
    let out = <Dispatch as PoolOps>::zero_pair_prefix(
        first.into_dispatch(),
        second.into_dispatch(),
        ZeroLenArgs { len: len as u32 },
    );
    (
        Tensor::from_dispatch(out.first),
        Tensor::from_dispatch(out.second),
    )
}

pub(crate) fn remap_rows<const D: usize>(
    src: Tensor<D>,
    src_indices: Tensor<1, Int>,
    final_n: usize,
    new_cap: usize,
) -> Tensor<D> {
    let dims = src.dims();
    let mut out_dims = dims;
    out_dims[0] = new_cap;
    let row_elems: usize = dims[1..].iter().product();
    let out = <Dispatch as PoolOps>::remap_rows(
        src.into_dispatch(),
        src_indices.into_dispatch(),
        RemapRowsArgs {
            out_shape: Shape::from(out_dims.to_vec()),
            final_n: final_n as u32,
            new_cap: new_cap as u32,
            row_elems: row_elems as u32,
        },
    );
    Tensor::from_dispatch(out)
}

pub(crate) fn reset_rows_and_tail_in_place<const D: usize>(
    buf: Tensor<D>,
    reset_indices: Tensor<1, Int>,
    n_reset: usize,
    old_n: usize,
    final_n: usize,
) -> Tensor<D> {
    let dims = buf.dims();
    let row_elems: usize = dims[1..].iter().product();
    let out = <Dispatch as PoolOps>::reset_rows_and_tail_in_place(
        buf.into_dispatch(),
        reset_indices.into_dispatch(),
        ResetInPlaceArgs {
            n_reset: n_reset as u32,
            old_n: old_n as u32,
            final_n: final_n as u32,
            row_elems: row_elems as u32,
        },
    );
    Tensor::from_dispatch(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_gpu::GaussianLayout;

    #[test]
    fn plan_buffer_capacity_growth_reuse_shrink_and_budget_clamp() {
        assert_eq!(plan_buffer_capacity(0, 0, 100), 0);
        assert_eq!(plan_buffer_capacity(0, 128, 1000), 0);

        // Geometric 1.25x growth when exceeding current capacity.
        assert_eq!(plan_buffer_capacity(100, 0, 10_000), 125);
        assert_eq!(plan_buffer_capacity(1_000, 1_000, 10_000), 1_000);
        assert_eq!(plan_buffer_capacity(1_001, 1_000, 10_000), 1_252);
        assert_eq!(plan_buffer_capacity(10_000, 8_000, 100_000), 12_500);

        // Exact reuse with zero reallocation while required <= current_capacity.
        assert_eq!(plan_buffer_capacity(11_000, 12_500, 100_000), 12_500);
        assert_eq!(plan_buffer_capacity(12_500, 12_500, 100_000), 12_500);

        // Budget / max_splats ceiling clamp prevents over-allocation.
        assert_eq!(plan_buffer_capacity(10_000, 8_000, 11_000), 11_000);
        assert_eq!(plan_buffer_capacity(10_000, 8_000, 10_000), 10_000);
        assert_eq!(plan_buffer_capacity(10_000, 8_000, 9_000), 10_000);

        // Shrinks only when > 2x over-provisioned AND slack > PREALLOC_SHRINK_MIN_SLACK.
        assert_eq!(plan_buffer_capacity(1_500, 4_000, 100_000), 4_000);
        assert_eq!(plan_buffer_capacity(4_000, 20_000, 100_000), 5_000);
        assert_eq!(plan_buffer_capacity(5_000, 10_000, 100_000), 10_000);

        // Exact byte accounting matches GaussianLayout::estimate(n, degree) Adam fields.
        for degree in 0..=3 {
            let sh_count = crate::sh_coeffs_for_degree(degree);
            let layout = GaussianLayout::estimate(1, degree).unwrap();
            assert_eq!(
                adam_bytes_per_splat(sh_count),
                layout.adam_first + layout.adam_second
            );
            assert_eq!(adam_pool_slack_bytes(100, 100, sh_count), 0);
            assert_eq!(
                adam_pool_slack_bytes(100, 125, sh_count),
                25 * (layout.adam_first + layout.adam_second)
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn fused_pool_kernels_stats_remap_and_in_place_reuse_metal() {
        if std::env::var_os("PENSIEVE_POOL_KERNELS_UNIT_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "adam::pool::tests::fused_pool_kernels_stats_remap_and_in_place_reuse_metal",
                    "--nocapture",
                ])
                .env("PENSIEVE_POOL_KERNELS_UNIT_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        use burn::tensor::{Device, TensorData};
        use pensieve_gpu::{Gpu, Source};
        use pollster::block_on;

        let source = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(block_on(source.open()).unwrap()).unwrap();
        let (brush, preview) = crate::BrushViewer::attach(&gpu).unwrap();
        drop(preview);
        let device = Device::from(brush.device.clone());

        let read1d = |t: &Tensor<1>| -> Vec<f32> {
            block_on(t.clone().into_data_async())
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap()
        };

        // 1. accumulate_densify_stats sanitizes NaN/+Inf/-Inf/negative and preserves slack tail.
        let grad = Tensor::<1>::zeros([6], &device);
        let vis = Tensor::<1>::zeros([6], &device);
        let rad = Tensor::<1>::zeros([6], &device);
        let w1 = Tensor::<1>::from_data(
            TensorData::new(vec![1.5, f32::NAN, f32::INFINITY, -2.0], [4]),
            &device,
        );
        let v1 = Tensor::<1>::from_data(
            TensorData::new(vec![1.0, 2.0, f32::NEG_INFINITY, 0.5], [4]),
            &device,
        );
        let r1 = Tensor::<1>::from_data(
            TensorData::new(vec![0.25, 0.5, f32::NAN, 0.1], [4]),
            &device,
        );
        let (grad, vis, rad) = accumulate_densify_stats(grad, vis, rad, w1, v1, r1, 4);
        let w2 = Tensor::<1>::from_data(TensorData::new(vec![0.5, 3.0, 0.25, 4.0], [4]), &device);
        let v2 = Tensor::<1>::from_data(TensorData::new(vec![1.0, 1.0, 1.0, 0.5], [4]), &device);
        let r2 = Tensor::<1>::from_data(TensorData::new(vec![0.1, 0.8, 0.3, 0.05], [4]), &device);
        let (grad, vis, rad) = accumulate_densify_stats(grad, vis, rad, w2, v2, r2, 4);
        assert_eq!(read1d(&grad), vec![2.0, 3.0, 0.25, 4.0, 0.0, 0.0]);
        assert_eq!(read1d(&vis), vec![2.0, 3.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(read1d(&rad), vec![0.25, 0.8, 0.3, 0.1, 0.0, 0.0]);

        // 2. zero_densify_stats resets active prefix strictly in-place.
        let (grad, vis, rad) = zero_densify_stats(grad, vis, rad, 4);
        assert_eq!(read1d(&grad), vec![0.0; 6]);
        assert_eq!(read1d(&vis), vec![0.0; 6]);
        assert_eq!(read1d(&rad), vec![0.0; 6]);
        drop((grad, vis, rad));

        // 3. remap_rows gathers survivors, zeros -1 rows and slack tail [final_n..new_cap].
        let src = Tensor::<2>::from_data(
            TensorData::new(vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0], [3, 2]),
            &device,
        );
        let idx =
            Tensor::<1, Int>::from_data(TensorData::new(vec![2_i32, -1, 0, -1], [4]), &device);
        let dst = remap_rows(src, idx, 4, 6);
        assert_eq!(dst.dims(), [6, 2]);
        let dst_vals = block_on(dst.clone().into_data_async())
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            dst_vals,
            vec![
                30.0, 31.0, 0.0, 0.0, 10.0, 11.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ]
        );

        // 4. reset_rows_and_tail_in_place zeros reset rows and tail [old_n..final_n] in-place.
        let reset_idx = Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32], [1]), &device);
        let updated = reset_rows_and_tail_in_place(dst, reset_idx, 1, 4, 6);
        let updated_vals = block_on(updated.into_data_async())
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            updated_vals,
            vec![0.0, 0.0, 0.0, 0.0, 10.0, 11.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );

        drop(brush);
        gpu.handles().wait(None).unwrap();
        let h = gpu.asset_store().cpu_ledger().snapshot();
        let g = gpu.ledger().snapshot();
        assert_eq!((h.active, h.reserved, g.active, g.reserved), (0, 0, 0, 0));
    }
}
