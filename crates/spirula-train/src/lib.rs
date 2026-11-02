//! Training orchestration, optimization, densification, evaluation, and resume.

mod plan;
pub use plan::*;
mod strategy;
pub use strategy::{apply_preset, expand_train_config, resolve_macros};
mod optimization;
pub use optimization::*;
mod checkpoint;
pub use checkpoint::*;

mod worker;
pub use worker::*;

mod seed_knn;
mod seed_rng;
pub use seed_knn::{seed_knn_distances, seed_knn_host_bytes};
mod initialization;
pub use initialization::{
    SEED_RNG_PROFILE, SeedInitialization, SeedLayout, initialize_seed_points,
};
mod model;
pub use model::{
    REFERENCE_MODEL_CONTRACT, ReferenceModelLayout, ReferenceModelTensors, ReferenceSplatModel,
};

mod native_rgb_loss;
pub use native_rgb_loss::{
    NativeRgbLossBounds, NativeRgbLossBudget, NativeRgbLossInput, NativeRgbLossOutput,
    NativeRgbLossWeights, native_rgb_loss_cpu,
};
mod gpu_rgb_loss;
pub use gpu_rgb_loss::native_rgb_loss_gpu;
