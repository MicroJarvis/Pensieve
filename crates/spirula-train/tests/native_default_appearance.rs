//! FT4 default appearance math and owner hook smoke tests.

use spirula_core::{CancelToken, TrainConfig};
use spirula_train::{
    NativeDefaultAppearance, admit_native_default_appearance_config, fixed_appearance_forward_cpu,
    fixed_appearance_vjp_cpu,
};
use std::path::PathBuf;

fn tiny_dataset() -> spirula_io::ParsedDataset {
    spirula_io::load_colmap_dataset(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/datasets/tiny-colmap"),
        &spirula_io::ColmapLoadConfig::default(),
        None,
    )
    .unwrap()
}

#[test]
fn forward_vjp_roundtrip_slot_finite() {
    let c = TrainConfig {
        quantization_level: 0,
        use_ppisp: true,
        use_bilateral_grid: true,
        depth_supervision_weight: 0.0,
        normal_supervision_weight: 0.0,
        ..Default::default()
    };
    admit_native_default_appearance_config(&c).unwrap();
    let ds = tiny_dataset();
    let app = NativeDefaultAppearance::try_new(&c, &ds, &CancelToken::new()).unwrap();
    let h = 4usize;
    let w = 4usize;
    let raw = vec![0.2f32; h * w * 3];
    let frame_index = ds.split.train[0];
    let cam = app.slot_for_frame_index(frame_index).unwrap() as i32;
    let (_, corrected) = fixed_appearance_forward_cpu(
        &raw,
        &app.ppisp_params,
        &app.grid,
        cam,
        cam,
        h,
        w,
        app.layout().ncam,
        app.layout().layers,
        app.layout().grid_h,
        app.layout().grid_w,
    );
    assert!(corrected.iter().all(|v| v.is_finite()));
    let grad = vec![0.01f32; h * w * 3];
    let (pre, _) = fixed_appearance_forward_cpu(
        &raw,
        &app.ppisp_params,
        &app.grid,
        cam,
        cam,
        h,
        w,
        app.layout().ncam,
        app.layout().layers,
        app.layout().grid_h,
        app.layout().grid_w,
    );
    let out = fixed_appearance_vjp_cpu(
        &grad,
        &pre,
        &app.grid,
        cam,
        &raw,
        &app.ppisp_params,
        cam,
        h,
        w,
        app.layout().ncam,
        app.layout().layers,
        app.layout().grid_h,
        app.layout().grid_w,
    );
    assert!(out.raw_rgb_cotan.iter().all(|v| v.is_finite()));
}
