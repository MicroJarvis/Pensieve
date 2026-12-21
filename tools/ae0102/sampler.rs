//! CPU first fetch, matching NativeModelOwnerStep's issue-ordered B1 route.
use serde_json::json;
use spirula_core::{CancelToken, LoadedTrainConfig};
use spirula_io::{
    BoundedDatasetLoader, BoundedLoaderConfig, BoundedSamplerTraceSink, ColmapLoadConfig,
    CompletionPolicy, NativeUniformSchedule, PreparedDataset, SamplerScheduleAdmit,
    SamplerTraceBoundary, load_dataset_budgeted,
};
use std::{fs, path::PathBuf};

fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let export = fs::read_to_string(args.next().unwrap())?;
    let dataset = PathBuf::from(args.next().unwrap());
    let launch: serde_json::Value = serde_json::from_slice(&fs::read(args.next().unwrap())?)?;
    let argv = launch["rust"].as_array().unwrap();
    let seed = argv
        .iter()
        .position(|arg| arg == "--seed")
        .map(|position| argv[position + 1].as_str().unwrap().parse().unwrap())
        .unwrap_or(0);
    let config = LoadedTrainConfig::parse(export.lines().next().unwrap())
        .unwrap()
        .config;
    assert_eq!(config.view_sampling, "uniform");
    assert!(!config.progressive_resolution);
    let cancel = CancelToken::new();
    let bytes = 4096 << 20;
    let load = ColmapLoadConfig::try_from_train_config(&config).unwrap();
    let parsed = load_dataset_budgeted(&dataset, &load, Some(&cancel), bytes).unwrap();
    let prepared = PreparedDataset::prepare_budgeted(parsed, &cancel, bytes).unwrap();
    let ds = prepared.dataset();
    let batch =
        spirula_train::resolve_native_train_batch_size(ds, &config, bytes, &cancel).unwrap();
    assert_eq!(batch, 1);
    let (schedule, mut view) =
        NativeUniformSchedule::from_dataset_with_batch(ds, seed, batch, bytes, &cancel).unwrap();
    let mut trace = SamplerTraceBoundary::new(SamplerScheduleAdmit {
        completion: CompletionPolicy::IssueOrdered,
        train_batch_size: batch,
        divisor: 1,
        deficit_sampling: false,
        has_resolution_stages: false,
    })
    .unwrap();
    let mut sink = BoundedSamplerTraceSink::try_new(256, bytes).unwrap();
    let issued = trace
        .issue_count_at_divisor(&view, batch, 1, &mut sink, &cancel)
        .unwrap();
    let frames:Vec<_>=ds.split.train.iter().map(|&index| {
        let f=&ds.frames[index];
        json!({"index":index,"image_id":f.image_id,"name":f.name,"size":[f.width,f.height],"K":f.intrins.map(f64::from),"c2w":f.c2w})
    }).collect();
    let loader = BoundedDatasetLoader::new_prepared(
        prepared,
        BoundedLoaderConfig {
            seed,
            ..Default::default()
        },
    )
    .unwrap();
    let loaded = loader.next_batch(&mut view, batch, Some(&cancel)).unwrap();
    assert_eq!(loaded.len(), 1);
    let first = &loaded[0];
    assert_eq!(issued, [first.frame_index]);
    fs::write("rust.rgb", &first.rgb)?;
    fs::write("rust-schedule.txt", format!("{schedule:?}\n"))?;
    let observed = json!({"requested_seed":seed,"resolved_seed":view.seed,"seed_source":if seed == 0 {"steady_clock"} else {"explicit"},"draws":schedule.rng_draws(),"consumed":first.frame_index,"image_id":first.image_id,"order":view.frame_indices,"frames":frames});
    serde_json::to_writer(fs::File::create_new("rust-sampler.json")?, &observed)?;
    Ok(())
}
