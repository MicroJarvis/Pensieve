//! Fused, zero-`unsafe` CubeCL kernels for Visible-Only Selective Adam (A3).
//!
//! Only Gaussians marked visible (`visible[gid] > 0.0`) by the forward
//! rasterizer update `(param, first, second)`. Invisible Gaussians exit after
//! reading a single `f32` visibility flag, preserving their parameters and Adam
//! moments bit-for-bit without spurious momentum decay or memory traffic.
//!
//! When the owning `Param` and `Moments` tensors are uniquely referenced and
//! contiguous (`can_mut() && is_contiguous()`), updates execute strictly
//! in-place with zero buffer allocation. If any input is aliased or
//! non-contiguous, only that tensor is copied before the identical kernel runs,
//! keeping the result bit-for-bit identical and memory-safe.
use brush_cube::{CubeDim, CubeTensor, MainBackendBase};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{
    Backend, Dispatch, ExtensionType, TensorMetadata, backend_extension, tensor::FloatTensor,
};
use burn::cubecl::calculate_cube_count_elemwise;
use burn::tensor::Tensor;

const WG_SIZE: u32 = 256;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const ONE_MINUS_BETA1: f32 = 1.0 - BETA1;
const ONE_MINUS_BETA2: f32 = 1.0 - BETA2;
const EPS: f32 = 1e-15;

#[derive(Clone, Copy, Debug)]
pub(super) struct TransformsAdamArgs {
    pub n: u32,
    pub lr_pos: f32,
    pub lr_rot: f32,
    pub lr_scale: f32,
    pub inv_bc1: f32,
    pub inv_bc2: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ShAdamArgs {
    pub n: u32,
    pub total_k: u32,
    pub active_k: u32,
    pub lr_dc: f32,
    pub lr_rest: f32,
    pub inv_bc1: f32,
    pub inv_bc2: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OpacityAdamArgs {
    pub n: u32,
    pub lr: f32,
    pub inv_bc1: f32,
    pub inv_bc2: f32,
}

#[derive(ExtensionType)]
#[extension_type(fusion)]
struct SelectiveAdamOut<B: Backend> {
    param: FloatTensor<B>,
    first: FloatTensor<B>,
    second: FloatTensor<B>,
}

fn transforms_meta(
    param: &TensorSpec,
    _grad: &TensorSpec,
    first: &TensorSpec,
    second: &TensorSpec,
    _visible: &TensorSpec,
    _args: &TransformsAdamArgs,
) -> SelectiveAdamOutMetadata {
    SelectiveAdamOutMetadata {
        param: param.clone(),
        first: first.clone(),
        second: second.clone(),
    }
}

fn sh_meta(
    param: &TensorSpec,
    _grad: &TensorSpec,
    _sh_square: &TensorSpec,
    first: &TensorSpec,
    second: &TensorSpec,
    _visible: &TensorSpec,
    _args: &ShAdamArgs,
) -> SelectiveAdamOutMetadata {
    SelectiveAdamOutMetadata {
        param: param.clone(),
        first: first.clone(),
        second: second.clone(),
    }
}

fn opacity_meta(
    param: &TensorSpec,
    _grad: &TensorSpec,
    first: &TensorSpec,
    second: &TensorSpec,
    _visible: &TensorSpec,
    _args: &OpacityAdamArgs,
) -> SelectiveAdamOutMetadata {
    SelectiveAdamOutMetadata {
        param: param.clone(),
        first: first.clone(),
        second: second.clone(),
    }
}

#[backend_extension(Cube, Fusion)]
trait SelectiveAdamOps: Backend {
    #[fusion(meta = transforms_meta)]
    fn selective_adam_transforms(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        args: TransformsAdamArgs,
    ) -> SelectiveAdamOut<Self>;

    #[fusion(meta = sh_meta)]
    fn selective_adam_sh(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        sh_square: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        args: ShAdamArgs,
    ) -> SelectiveAdamOut<Self>;

    #[fusion(meta = opacity_meta)]
    fn selective_adam_opacity(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        args: OpacityAdamArgs,
    ) -> SelectiveAdamOut<Self>;
}

mod kernels {
    use super::{BETA1, BETA2, EPS, ONE_MINUS_BETA1, ONE_MINUS_BETA2};
    use cubecl::prelude::*;

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
    pub fn selective_adam_transforms_kernel(
        param: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        first: &mut Tensor<f32>,
        second: &mut Tensor<f32>,
        visible: &Tensor<f32>,
        n: u32,
        lr_pos: f32,
        lr_rot: f32,
        lr_scale: f32,
        inv_bc1: f32,
        inv_bc2: f32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= n {
            terminate!();
        }
        if visible[gid as usize] <= 0.0f32 {
            terminate!();
        }
        let base = (gid * 10u32) as usize;
        #[unroll]
        for c in 0u32..10u32 {
            let idx = base + c as usize;
            let g = grad[idx];
            let m_new = first[idx] * BETA1 + g * ONE_MINUS_BETA1;
            let v_new = second[idx] * BETA2 + (g * g) * ONE_MINUS_BETA2;
            let mean = m_new * inv_bc1;
            let rms = f32::sqrt(v_new * inv_bc2);
            let lr = if comptime![c < 3u32] {
                lr_pos
            } else if comptime![c < 7u32] {
                lr_rot
            } else {
                lr_scale
            };
            let delta = (mean / (rms + EPS)) * lr;
            first[idx] = m_new;
            second[idx] = v_new;
            param[idx] = param[idx] - delta;
        }
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
    pub fn selective_adam_sh_kernel(
        param: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        sh_square: &Tensor<f32>,
        first: &mut Tensor<f32>,
        second: &mut Tensor<f32>,
        visible: &Tensor<f32>,
        n: u32,
        total_elems: u32,
        active_elems: u32,
        lr_dc: f32,
        lr_rest: f32,
        inv_bc1: f32,
        inv_bc2: f32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= n {
            terminate!();
        }
        if visible[gid as usize] <= 0.0f32 {
            terminate!();
        }
        let gidx = gid as usize;
        let v_new = second[gidx] * BETA2 + sh_square[gidx] * ONE_MINUS_BETA2;
        second[gidx] = v_new;
        let denom = f32::sqrt(v_new * inv_bc2) + EPS;

        let param_base = (gid * total_elems) as usize;
        let grad_base = (gid * active_elems) as usize;
        let mut e = 0u32;
        while e < active_elems {
            let p_idx = param_base + e as usize;
            let g = grad[grad_base + e as usize];
            let m_new = first[p_idx] * BETA1 + g * ONE_MINUS_BETA1;
            let mean = m_new * inv_bc1;
            let lr = select(e < 3u32, lr_dc, lr_rest);
            let delta = (mean / denom) * lr;
            first[p_idx] = m_new;
            param[p_idx] = param[p_idx] - delta;
            e += 1u32;
        }
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
    pub fn selective_adam_opacity_kernel(
        param: &mut Tensor<f32>,
        grad: &Tensor<f32>,
        first: &mut Tensor<f32>,
        second: &mut Tensor<f32>,
        visible: &Tensor<f32>,
        n: u32,
        lr: f32,
        inv_bc1: f32,
        inv_bc2: f32,
    ) {
        let gid = ABSOLUTE_POS as u32;
        if gid >= n {
            terminate!();
        }
        if visible[gid as usize] <= 0.0f32 {
            terminate!();
        }
        let idx = gid as usize;
        let g = grad[idx];
        let m_new = first[idx] * BETA1 + g * ONE_MINUS_BETA1;
        let v_new = second[idx] * BETA2 + (g * g) * ONE_MINUS_BETA2;
        let mean = m_new * inv_bc1;
        let rms = f32::sqrt(v_new * inv_bc2);
        let delta = (mean / (rms + EPS)) * lr;
        first[idx] = m_new;
        second[idx] = v_new;
        param[idx] = param[idx] - delta;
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

impl SelectiveAdamOps for MainBackendBase {
    fn selective_adam_transforms(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        args: TransformsAdamArgs,
    ) -> SelectiveAdamOut<Self> {
        let param = ensure_unique_contiguous(param);
        let grad = ensure_contiguous(grad);
        let first = ensure_unique_contiguous(first);
        let second = ensure_unique_contiguous(second);
        let visible = ensure_contiguous(visible);

        if args.n > 0 {
            let client = param.client.clone();
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, args.n as usize, cube_dim);
            kernels::selective_adam_transforms_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                param.clone().into_tensor_arg(),
                grad.into_tensor_arg(),
                first.clone().into_tensor_arg(),
                second.clone().into_tensor_arg(),
                visible.into_tensor_arg(),
                args.n,
                args.lr_pos,
                args.lr_rot,
                args.lr_scale,
                args.inv_bc1,
                args.inv_bc2,
            );
        }
        SelectiveAdamOut {
            param,
            first,
            second,
        }
    }

    fn selective_adam_sh(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        sh_square: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        args: ShAdamArgs,
    ) -> SelectiveAdamOut<Self> {
        let param = ensure_unique_contiguous(param);
        let grad = ensure_contiguous(grad);
        let sh_square = ensure_contiguous(sh_square);
        let first = ensure_unique_contiguous(first);
        let second = ensure_unique_contiguous(second);
        let visible = ensure_contiguous(visible);

        debug_assert_eq!(
            param.shape().as_slice(),
            &[args.n as usize, args.total_k as usize, 3]
        );
        debug_assert_eq!(
            grad.shape().as_slice(),
            &[args.n as usize, args.active_k as usize, 3]
        );

        if args.n > 0 && args.active_k > 0 {
            let client = param.client.clone();
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, args.n as usize, cube_dim);
            kernels::selective_adam_sh_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                param.clone().into_tensor_arg(),
                grad.into_tensor_arg(),
                sh_square.into_tensor_arg(),
                first.clone().into_tensor_arg(),
                second.clone().into_tensor_arg(),
                visible.into_tensor_arg(),
                args.n,
                args.total_k * 3,
                args.active_k * 3,
                args.lr_dc,
                args.lr_rest,
                args.inv_bc1,
                args.inv_bc2,
            );
        }
        SelectiveAdamOut {
            param,
            first,
            second,
        }
    }

    fn selective_adam_opacity(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        first: FloatTensor<Self>,
        second: FloatTensor<Self>,
        visible: FloatTensor<Self>,
        args: OpacityAdamArgs,
    ) -> SelectiveAdamOut<Self> {
        let param = ensure_unique_contiguous(param);
        let grad = ensure_contiguous(grad);
        let first = ensure_unique_contiguous(first);
        let second = ensure_unique_contiguous(second);
        let visible = ensure_contiguous(visible);

        if args.n > 0 {
            let client = param.client.clone();
            let cube_dim = CubeDim::new_1d(WG_SIZE);
            let cube_count = calculate_cube_count_elemwise(&client, args.n as usize, cube_dim);
            kernels::selective_adam_opacity_kernel::launch(
                &client,
                cube_count,
                cube_dim,
                param.clone().into_tensor_arg(),
                grad.into_tensor_arg(),
                first.clone().into_tensor_arg(),
                second.clone().into_tensor_arg(),
                visible.into_tensor_arg(),
                args.n,
                args.lr,
                args.inv_bc1,
                args.inv_bc2,
            );
        }
        SelectiveAdamOut {
            param,
            first,
            second,
        }
    }
}

pub(super) fn step_transforms(
    param: Tensor<2>,
    grad: Tensor<2>,
    first: Tensor<2>,
    second: Tensor<2>,
    visible: Tensor<1>,
    args: TransformsAdamArgs,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let out = <Dispatch as SelectiveAdamOps>::selective_adam_transforms(
        param.into_dispatch(),
        grad.into_dispatch(),
        first.into_dispatch(),
        second.into_dispatch(),
        visible.into_dispatch(),
        args,
    );
    (
        Tensor::from_dispatch(out.param),
        Tensor::from_dispatch(out.first),
        Tensor::from_dispatch(out.second),
    )
}

pub(super) fn step_sh(
    param: Tensor<3>,
    grad: Tensor<3>,
    sh_square: Tensor<3>,
    first: Tensor<3>,
    second: Tensor<3>,
    visible: Tensor<1>,
    args: ShAdamArgs,
) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
    let out = <Dispatch as SelectiveAdamOps>::selective_adam_sh(
        param.into_dispatch(),
        grad.into_dispatch(),
        sh_square.into_dispatch(),
        first.into_dispatch(),
        second.into_dispatch(),
        visible.into_dispatch(),
        args,
    );
    (
        Tensor::from_dispatch(out.param),
        Tensor::from_dispatch(out.first),
        Tensor::from_dispatch(out.second),
    )
}

pub(super) fn step_opacity(
    param: Tensor<1>,
    grad: Tensor<1>,
    first: Tensor<1>,
    second: Tensor<1>,
    visible: Tensor<1>,
    args: OpacityAdamArgs,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let out = <Dispatch as SelectiveAdamOps>::selective_adam_opacity(
        param.into_dispatch(),
        grad.into_dispatch(),
        first.into_dispatch(),
        second.into_dispatch(),
        visible.into_dispatch(),
        args,
    );
    (
        Tensor::from_dispatch(out.param),
        Tensor::from_dispatch(out.first),
        Tensor::from_dispatch(out.second),
    )
}
