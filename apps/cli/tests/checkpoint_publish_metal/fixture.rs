use super::*;
use pensieve_reconstruction::{ImageId, Scale};
#[path = "inputs.rs"]
mod inputs;
pub use inputs::{IDS, model};

pub fn create(path: &Path, initial: PackedGaussians) {
    let root = path.parent().unwrap();
    let model = inputs::inputs(root);
    let mut p = Project::create(path, "publication", "Checkpoint").unwrap();
    let train = IDS.map(ImageId).to_vec();
    p.save_dataset(
        "images",
        &model,
        root,
        Sampling {
            image_scale: 1.,
            train: train.clone(),
            validation: vec![ImageId(62)],
            sample_to_image: train.clone(),
        },
    )
    .unwrap();
    for (id, parent) in [("10", None), ("20", Some("10"))] {
        p.save_run(&Run {
            config: RunConfig {
                run_id: id.into(),
                dataset_id: "images".into(),
                scale: Scale::Unknown,
                resolution: [32; 2],
                sample_to_image: train.clone(),
                sample: TrainingSample(0),
                max_steps: 8,
                rates: TrainingConfig::default().rates,
                branch: format!("branch-{id}"),
                parent_run: parent.map(str::to_owned),
            },
            metrics: vec![],
            evaluations: vec![],
        })
        .unwrap();
    }
    for asset in [100, 101] {
        let points = AssetPoints::fresh(AssetId(asset), initial.clone()).unwrap();
        p.save_gaussian_asset(&points, Default::default(), 2)
            .unwrap();
    }
}
