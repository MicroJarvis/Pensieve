//! Exact-boundary plan from the real 0cfb101 schema-3 resolver.
use spirula_core::TrainConfig;
use spirula_train::{DatasetSummary, GpuCapabilitySnapshot, TrainPlanRequest, resolve_train_plan};

fn main() {
    let output = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let mut request = TrainPlanRequest::new(
        TrainConfig {
            sh_degree: 0,
            cap_max: 64,
            ..Default::default()
        },
        DatasetSummary {
            dataset_id: "schema3-exact-budget".into(),
            train_images: 1,
            eval_images: 0,
            validation_images: 0,
            point_count: 2,
            max_width: 64,
            max_height: 48,
        },
        Some(GpuCapabilitySnapshot::host_test()),
    );
    let plan = resolve_train_plan(&request).unwrap();
    request.budget.host_bytes = plan.memory_breakdown().unwrap().host_peak_bytes;
    let exact = resolve_train_plan(&request).unwrap();
    assert_eq!(exact.budget.host_bytes, 600_998);
    std::fs::write(
        output.join("exact-host.plan.json"),
        exact.to_json().unwrap(),
    )
    .unwrap();
    let mut cases = Vec::new();
    for (points, width, height, train_images, batch) in [
        (0, 1, 1, 1, 1),
        (1, 1, 1, 1, 1),
        (65, 17, 9, 1, 1),
        (2, 64, 48, 3, 2),
        (1000, 129, 65, 5, 4),
        (65, 4096, 1, 2, 2),
        (1_000_000, 1, 1, 1, 1),
    ] {
        request.config.max_train_batch_size = batch;
        request.dataset.point_count = points;
        request.dataset.max_width = width;
        request.dataset.max_height = height;
        request.dataset.train_images = train_images;
        request.budget = Default::default();
        let plan = resolve_train_plan(&request).unwrap();
        let memory = plan.memory_breakdown().unwrap();
        cases.push(serde_json::json!({
            "points": points, "width": width, "height": height,
            "train_images": train_images, "batch": batch,
            "memory": {
                "model_parameter_bytes": memory.model_parameter_bytes,
                "sh_bytes": memory.sh_bytes,
                "adam_bytes": memory.adam_bytes,
                "image_bytes": memory.image_bytes,
                "supervision_bytes": memory.supervision_bytes,
                "sort_pair_bytes": memory.sort_pair_bytes,
                "forward_state_bytes": memory.forward_state_bytes,
                "growth_migration_bytes": memory.growth_migration_bytes,
                "snapshot_bytes": memory.snapshot_bytes,
                "host_peak_bytes": memory.host_peak_bytes,
                "device_peak_bytes": memory.device_peak_bytes,
                "max_buffer_bytes": memory.max_buffer_bytes,
                "gradient_bytes": memory.gradient_bytes,
                "request_bytes": memory.request_bytes,
                "optimizer_update_bytes": memory.optimizer_update_bytes,
                "render_forward_host_peak_bytes": memory.render_forward_host_peak_bytes,
                "render_backward_host_peak_bytes": memory.render_backward_host_peak_bytes,
            }
        }));
    }
    std::fs::write(
        output.join("memory-bounds.json"),
        serde_json::to_vec_pretty(&cases).unwrap(),
    )
    .unwrap();
}
