//! Read the archived materialized config and stop at the native host tensors.
use serde_json::json;
use spirula_core::{CancelToken, LoadedTrainConfig};
use spirula_io::{ColmapLoadConfig, PreparedDataset, load_dataset_budgeted};
use spirula_train::{
    DatasetSummary, GpuCapabilitySnapshot, TrainPlanRequest, native_production_initialize,
    resolve_train_plan_budgeted,
};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let export = fs::read_to_string(args.next().unwrap())?;
    let dataset = PathBuf::from(args.next().unwrap());
    let config = LoadedTrainConfig::parse(export.lines().next().unwrap())
        .unwrap()
        .config;
    assert_eq!(config.max_steps, Some(30000));
    assert_eq!(config.sh_degree, 3);
    assert_eq!(config.sb_lobes, 0);
    assert!(config.relative_scale.is_none() && config.init_ply.is_empty());
    let cancel = CancelToken::new();
    let bytes = 4096 << 20;
    let load = ColmapLoadConfig::try_from_train_config(&config).unwrap();
    let parsed = load_dataset_budgeted(&dataset, &load, Some(&cancel), bytes).unwrap();
    let prepared = PreparedDataset::prepare_budgeted(parsed, &cancel, bytes).unwrap();
    let ds = prepared.dataset();
    let mut request = TrainPlanRequest::new(
        config.clone(),
        DatasetSummary {
            dataset_id: prepared.identity().digest.clone(),
            train_images: ds.split.train.len() as u64,
            eval_images: ds.split.eval.len() as u64,
            validation_images: ds.split.validation.len() as u64,
            point_count: ds.points.num() as u64,
            max_width: ds.frames.iter().map(|f| f.width).max().unwrap(),
            max_height: ds.frames.iter().map(|f| f.height).max().unwrap(),
        },
        Some(GpuCapabilitySnapshot::host_test()),
    );
    request.materialize_strategy = false;
    request.preset = "3dgs".into();
    let plan = resolve_train_plan_budgeted(&request, bytes, &cancel).unwrap();
    let initialized =
        native_production_initialize(&plan, &config, &prepared, bytes, &cancel).unwrap();
    let identity = initialized.identity();
    assert_eq!(
        (
            identity.count,
            identity.distinct_count,
            identity.source_count
        ),
        (136029, 136029, 136029)
    );
    assert_eq!(identity.color_basis.row_floats(), 45);
    assert_eq!((ds.split.train.len(), ds.split.eval.len()), (219, 32));
    let tensors = initialized.model().tensors();
    let mut raw = BufWriter::new(File::create_new("rust.bin")?);
    for (i, point) in ds.points.points.iter().enumerate() {
        assert_eq!(tensors.means[i].as_slice(), point.xyz.map(|v| v as f32));
        raw.write_all(&point.point3d_id.to_le_bytes())?;
        for field in [
            tensors.means[i].as_slice(),
            &tensors.quats_wxyz[i],
            tensors.scales_log[i].as_slice(),
            &tensors.opacities_logit[i..=i],
            tensors.features_dc[i].as_slice(),
            &tensors.features_sh[i * 45..(i + 1) * 45],
        ] {
            for x in field {
                raw.write_all(&x.to_le_bytes())?;
            }
        }
    }
    raw.flush()?;
    let frames = [0, 218].map(|slot| {
        let f = &ds.frames[ds.split.train[slot]];
        json!({"name": f.name,"size":[f.width,f.height],"K":f.intrins.map(f64::from),"c2w": f.c2w})
    });
    let meta = json!({"prepared":identity.prepared_digest,"plan":identity.plan_digest,"count":identity.count,"capacity":identity.capacity,"center_mode":ds.center_mode,"center":ds.center,"raw_to_file":ds.raw_to_file,"scale":f64::from(ds.train_frame_scale),"train_to_normalized":ds.train_to_normalized.map(f64::from),"rotation":ds.normalized_rotation.map(f64::from),"frames":frames});
    serde_json::to_writer(File::create_new("rust.json")?, &meta)?;
    Ok(())
}
