use spirula_core::{CancelToken, TrainConfig};
use spirula_io::SamplerState;
use spirula_render::{PARAMETER_VJP_CONTRACT_VERSION, ParameterGradient, ParameterVjpOutput};
use spirula_train::{
    AdamOptions, AdamState, DatasetSummary, GpuCapabilitySnapshot, TrainableSplat,
    TrainingCheckpoint, resolve_train_plan_from_config,
};
use std::{fs, path::PathBuf};
fn main() {
    let output = PathBuf::from(std::env::args().nth(1).unwrap());
    fs::create_dir_all(&output).unwrap();
    for (name, max_steps) in [("default", None), ("separate-horizons", Some(3))] {
        let plan = resolve_train_plan_from_config(
            TrainConfig {
                num_iterations: 100,
                max_steps,
                cap_max: 64,
                sh_degree: 0,
                ..Default::default()
            },
            DatasetSummary {
                dataset_id: "plan-compat-golden".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 2,
                max_width: 64,
                max_height: 48,
            },
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        fs::write(
            output.join(format!("{name}.plan.json")),
            plan.to_json().unwrap(),
        )
        .unwrap();
        let mut params = vec![
            TrainableSplat {
                mean: [0.0, 0.0, -2.0],
                rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                scale_log: [-1.0; 3],
                opacity_logit: -1.0,
                dc: [0.1; 3],
            };
            2
        ];
        let mut adam = AdamState::new(params.len());
        let gradients = vec![
            ParameterGradient {
                source_index: 0,
                mean: [0.2; 3],
                rotation_wxyz: [0.1; 4],
                scale_log: [0.3; 3],
                opacity_logit: 0.4,
                dc: [0.5; 3],
            },
            ParameterGradient {
                source_index: 1,
                mean: [-0.2; 3],
                rotation_wxyz: [-0.1; 4],
                scale_log: [-0.3; 3],
                opacity_logit: -0.4,
                dc: [-0.5; 3],
            },
        ];
        let bytes = (gradients.capacity() * std::mem::size_of::<ParameterGradient>()) as u64 + 256;
        adam.update(
            &mut params,
            &ParameterVjpOutput {
                contract_version: PARAMETER_VJP_CONTRACT_VERSION,
                gradients,
                retained_host_bytes: bytes,
                host_peak_bound_bytes: bytes,
            },
            AdamOptions::default(),
            &CancelToken::new(),
        )
        .unwrap();
        let mut sampler = SamplerState::new(42, &[0]).unwrap();
        sampler.advance();
        let ckpt = TrainingCheckpoint::new(&plan, sampler, params, adam).unwrap();
        ckpt.save(
            &output.join(format!("{name}.checkpoint.json")),
            &plan,
            &CancelToken::new(),
        )
        .unwrap();
    }
}
