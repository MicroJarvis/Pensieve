//! Bounded production-stage observations, separate from numerical Rust replay.
//! Stores immutable admitted bytes; no C++/Python or GPU is executed here.
use super::{
    PIN, Result, array, bad, bounded_read, exact_keys, expect, field, integer,
    normalize_reference_config, safe_path, strict_json, string,
};
use crate::hash::sha256_hex;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const BLOB_CAP: u64 = 4 << 20;
const TOTAL_CAP: u64 = 8 << 20;
const ELEMENT_CAP: u64 = 262144;
const PROFILE: &str = "TrainerSession-3dgs-FP32-nonfused-CPU-B1-growth";
const MODEL: [(&str, u64, &str); 6] = [
    ("means", 3, "scene"),
    ("quats_wxyz", 4, "raw-wxyz"),
    ("scales_log", 3, "log-scene"),
    ("opacities_logit", 1, "logit"),
    ("features_dc", 3, "sh-dc"),
    ("features_sh", 45, "sh-sb"),
];
const ATTRS: [(&str, u64); 6] = [
    ("Means", 3),
    ("Quats", 4),
    ("Scales", 3),
    ("Opacities", 1),
    ("FeaturesDc", 3),
    ("FeaturesSh", 45),
];
const CORE: [(&str, &str); 22] = [
    ("means", "world.means"),
    ("quats_wxyz", "world.quats"),
    ("scales_log", "world.scales"),
    ("opacities_logit", "world.opacities"),
    ("features_dc", "world.features_dc"),
    ("features_sh", "world.features_sh"),
    ("m1_Means", "eng.g1_means"),
    ("m2_Means", "eng.g2_means"),
    ("m1_Quats", "eng.g1_quats"),
    ("m2_Quats", "eng.g2_quats"),
    ("m1_Scales", "eng.g1_scales"),
    ("m2_Scales", "eng.g2_scales"),
    ("m1_Opacities", "eng.g1_opacities"),
    ("m2_Opacities", "eng.g2_opacities"),
    ("m1_FeaturesDc", "eng.g1_features_dc"),
    ("m2_FeaturesDc", "eng.g2_features_dc"),
    ("m1_FeaturesSh", "eng.g1_features_sh"),
    ("m2_FeaturesSh", "eng.g2_features_sh"),
    ("radii", "eng.radii"),
    ("scores", "eng.accum_buffer"),
    ("ages", "eng.bias_correction_steps"),
    ("visits", "eng.visit_counters"),
];

#[derive(Clone, Copy, Debug)]
pub struct ProductionBudget {
    pub manifest_bytes: u64,
    pub blob_bytes: u64,
    pub total_bytes: u64,
}
impl Default for ProductionBudget {
    fn default() -> Self {
        Self {
            manifest_bytes: 512 << 10,
            blob_bytes: BLOB_CAP,
            total_bytes: TOTAL_CAP,
        }
    }
}
#[derive(Debug, Clone)]
pub struct ProductionTensor {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    units: String,
    offset: usize,
    bytes: usize,
    sha256: String,
}
impl ProductionTensor {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn dtype(&self) -> &str {
        &self.dtype
    }
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    pub fn units(&self) -> &str {
        &self.units
    }
}
#[derive(Debug)]
pub struct ProductionRecord {
    pub stage: String,
    pub step: i64,
    pub valid_count: u64,
    pub capacity: u64,
    pub tensors: Vec<ProductionTensor>,
    pub losses: BTreeMap<String, f64>,
}
#[derive(Debug)]
pub struct ProductionRun {
    pub id: String,
    pub seed: u64,
    pub records: Vec<ProductionRecord>,
    pub checkpoint: Vec<ProductionTensor>,
}
#[derive(Debug)]
pub struct ProductionBundle {
    runs: Vec<ProductionRun>,
    blob: Vec<u8>,
}
fn digest(s: &str) -> Result<()> {
    if s.len() != 64
        || !s
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err(bad("invalid SHA-256"));
    }
    Ok(())
}
fn signed(v: &Value, key: &str) -> Result<i64> {
    field(v, key)?
        .as_i64()
        .ok_or_else(|| bad("expected signed step"))
}
fn list_u64(v: &Value, key: &str) -> Result<Vec<u64>> {
    array(v, key)?
        .iter()
        .map(|x| x.as_u64().ok_or_else(|| bad("expected unsigned dimension")))
        .collect()
}
fn parse_tensor(v: &Value, cursor: &mut u64, blob_limit: u64) -> Result<ProductionTensor> {
    exact_keys(
        v,
        &[
            "name",
            "dtype",
            "endian",
            "shape",
            "stride_bytes",
            "units",
            "offset",
            "bytes",
            "sha256",
        ],
    )?;
    let name = string(v, "name")?;
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
    {
        return Err(bad("invalid tensor name"));
    }
    let dtype = string(v, "dtype")?;
    if !matches!(dtype, "f32" | "i32" | "u32") {
        return Err(bad("unsupported production dtype"));
    }
    expect(v, "endian", "little")?;
    let shape = list_u64(v, "shape")?;
    if shape.is_empty() || shape.len() > 4 {
        return Err(bad("tensor rank budget"));
    }
    let mut count = 1u64;
    for d in &shape {
        count = count
            .checked_mul(*d)
            .filter(|n| *d > 0 && *n <= ELEMENT_CAP)
            .ok_or_else(|| bad("tensor shape/element budget"))?;
    }
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| bad("tensor byte overflow"))?;
    let mut stride = 4u64;
    let mut expected = Vec::new();
    for d in shape.iter().rev() {
        expected.insert(0, stride);
        stride = stride
            .checked_mul(*d)
            .ok_or_else(|| bad("stride overflow"))?;
    }
    if list_u64(v, "stride_bytes")? != expected
        || integer(v, "bytes")? != bytes
        || integer(v, "offset")? != *cursor
    {
        return Err(bad("noncontiguous/overlapping tensor layout"));
    }
    let offset = *cursor;
    *cursor = cursor
        .checked_add(bytes)
        .filter(|n| *n <= blob_limit)
        .ok_or_else(|| bad("tensor blob budget/offset overflow"))?;
    let hash = string(v, "sha256")?;
    digest(hash)?;
    Ok(ProductionTensor {
        name: name.into(),
        dtype: dtype.into(),
        shape,
        units: string(v, "units")?.into(),
        offset: usize::try_from(offset).map_err(|_| bad("host offset overflow"))?,
        bytes: usize::try_from(bytes).map_err(|_| bad("host size overflow"))?,
        sha256: hash.into(),
    })
}
fn spec(
    name: &str,
    dtype: &str,
    shape: Vec<u64>,
    units: &str,
) -> (String, String, Vec<u64>, String) {
    (name.into(), dtype.into(), shape, units.into())
}
fn stage_specs(stage: &str) -> Vec<(String, String, Vec<u64>, String)> {
    let mut out = Vec::new();
    if matches!(stage, "initialized" | "optimized" | "densified" | "final") {
        for (name, width, units) in MODEL {
            out.push(spec(name, "f32", vec![16, width], units));
        }
        if stage != "initialized" {
            for (attr, width) in ATTRS {
                for (prefix, units) in [("m1", "first-moment"), ("m2", "second-moment")] {
                    out.push(spec(
                        &format!("{prefix}_{attr}"),
                        "f32",
                        vec![16, width],
                        units,
                    ));
                }
            }
            for (name, width, dtype, units) in [
                ("radii", 1, "f32", "dimensionless"),
                ("scores", 2, "f32", "score-weight"),
                ("ages", 1, "i32", "steps"),
                ("visits", 1, "u32", "packed-render-unseen"),
            ] {
                out.push(spec(name, dtype, vec![16, width], units));
            }
        }
    } else if stage == "forward" {
        for (name, channels, units) in [
            ("render_rgb", 3, "render-color"),
            ("gt_rgb", 3, "training-color"),
            ("render_Ts", 1, "transmittance"),
        ] {
            out.push(spec(name, "f32", vec![1, 8, 8, channels], units));
        }
        out.push(spec(
            "viewmats",
            "f32",
            vec![1, 4, 4],
            "world-to-camera-row-major",
        ));
        out.push(spec("intrins", "f32", vec![1, 4], "fx-fy-cx-cy"));
        out.push(spec("dist_coeffs", "f32", vec![1, 8], "distortion"));
    } else if stage == "backward" {
        for (name, width, units) in [
            ("grad_means", 3, "d-loss-d-scene"),
            ("grad_quats", 4, "d-loss-d-raw-wxyz"),
            ("grad_scales", 3, "d-loss-d-log-scene"),
            ("grad_opacities", 1, "d-loss-d-logit"),
            ("grad_dc", 3, "d-loss-d-sh-dc"),
            ("grad_sh", 45, "d-loss-d-sh-sb"),
        ] {
            out.push(spec(name, "f32", vec![16, width], units));
        }
        for (name, channels, units) in [
            ("loss_map", 1, "conditioned-loss-map"),
            ("grad_rgb", 3, "raster-color-cotangent"),
            ("grad_Ts", 1, "transmittance-cotangent"),
        ] {
            out.push(spec(name, "f32", vec![1, 8, 8, channels], units));
        }
    } else if stage == "committed" {
        out.push(spec("frame_slots", "i32", vec![1], "post-camera-index"));
    }
    out
}
fn validate_specs(
    tensors: &[ProductionTensor],
    specs: &[(String, String, Vec<u64>, String)],
) -> Result<()> {
    if tensors.len() != specs.len() {
        return Err(bad("missing/extra tensor segment"));
    }
    for (t, (name, dtype, shape, units)) in tensors.iter().zip(specs) {
        if &t.name != name || &t.dtype != dtype || &t.shape != shape || &t.units != units {
            return Err(bad("tensor identity/shape/units/order mismatch"));
        }
    }
    Ok(())
}
impl ProductionBundle {
    pub fn open(root: &Path, budget: ProductionBudget) -> Result<Self> {
        if budget.manifest_bytes > 512 << 10
            || budget.blob_bytes > BLOB_CAP
            || budget.total_bytes > TOTAL_CAP
        {
            return Err(bad("production budget exceeds hard cap"));
        }
        let root = std::fs::canonicalize(root).map_err(|e| bad(e.to_string()))?;
        let manifest = strict_json(&bounded_read(
            &safe_path(&root, "manifest.json")?,
            budget.manifest_bytes,
        )?)?;
        exact_keys(
            &manifest,
            &[
                "schema",
                "version",
                "reference_commit",
                "profile",
                "origins",
                "recipe",
                "effective_config",
                "source_count",
                "blob",
                "repeat",
                "files",
                "runs",
            ],
        )?;
        expect(&manifest, "schema", "spirula.production-stage.v1")?;
        expect(&manifest, "reference_commit", PIN)?;
        expect(&manifest, "profile", PROFILE)?;
        if integer(&manifest, "version")? != 1 || integer(&manifest, "source_count")? != 4 {
            return Err(bad("production version/source count mismatch"));
        }
        for (key, value) in [
            ("recipe", "recipe.json"),
            ("effective_config", "effective-config.json"),
            ("blob", "tensors.bin"),
            ("repeat", "repeat.json"),
        ] {
            expect(&manifest, key, value)?;
        }
        let origins = field(&manifest, "origins")?;
        exact_keys(
            origins,
            &[
                "build_evidence_sha256",
                "base_receipt",
                "observer_sha256",
                "builder_sha256",
                "repackager_sha256",
            ],
        )?;
        for key in [
            "build_evidence_sha256",
            "observer_sha256",
            "builder_sha256",
            "repackager_sha256",
        ] {
            digest(string(origins, key)?)?;
        }
        let receipt = field(origins, "base_receipt")?;
        exact_keys(receipt, &["bytes", "sha256"])?;
        digest(string(receipt, "sha256")?)?;
        if integer(receipt, "bytes")? == 0 {
            return Err(bad("empty base receipt"));
        }
        let mut cursor = 0;
        let mut runs = Vec::new();
        let raw_runs = array(&manifest, "runs")?;
        if raw_runs.len() != 3 {
            return Err(bad("missing production runs"));
        }
        for (index, raw) in raw_runs.iter().enumerate() {
            exact_keys(
                raw,
                &[
                    "id",
                    "seed",
                    "seed_before",
                    "cache_mode",
                    "train_batch_size",
                    "records",
                    "raw_capture_sha256",
                    "raw_tar_sha256",
                    "checkpoint",
                ],
            )?;
            let id = ["seed42-a", "seed42-b", "seed7"][index];
            expect(raw, "id", id)?;
            let seed = if index == 2 { 7 } else { 42 };
            if integer(raw, "seed")? != seed
                || integer(raw, "seed_before")? != 0
                || integer(raw, "cache_mode")? != 0
                || integer(raw, "train_batch_size")? != 1
            {
                return Err(bad("sampler seed/cache/batch profile mismatch"));
            }
            for key in ["raw_capture_sha256", "raw_tar_sha256"] {
                digest(string(raw, key)?)?;
            }
            let mut records = Vec::new();
            let rows = array(raw, "records")?;
            if rows.len() != 32 {
                return Err(bad("missing/extra production stage"));
            }
            for (ordinal, row) in rows.iter().enumerate() {
                exact_keys(
                    row,
                    &[
                        "ordinal",
                        "step",
                        "stage",
                        "valid_count",
                        "capacity",
                        "num_sh",
                        "tensors",
                        "losses",
                    ],
                )?;
                let (step, stage) = if ordinal == 0 {
                    (-1, "initialized")
                } else if ordinal == 31 {
                    (5, "final")
                } else {
                    (
                        ((ordinal - 1) / 5) as i64,
                        ["forward", "backward", "optimized", "densified", "committed"]
                            [(ordinal - 1) % 5],
                    )
                };
                if integer(row, "ordinal")? != ordinal as u64
                    || signed(row, "step")? != step
                    || string(row, "stage")? != stage
                {
                    return Err(bad("production stage step/order mismatch"));
                }
                let after = [4, 4, 5, 5, 6, 6];
                let expected_valid = if ordinal == 0 {
                    4
                } else if ordinal == 31 {
                    6
                } else if matches!(stage, "densified" | "committed") {
                    after[step as usize]
                } else if step == 0 {
                    4
                } else {
                    after[step as usize - 1]
                };
                if integer(row, "valid_count")? != expected_valid
                    || integer(row, "capacity")? != 16
                    || integer(row, "num_sh")? != 15
                {
                    return Err(bad("production source/valid/capacity/SH mismatch"));
                }
                let tensors = array(row, "tensors")?
                    .iter()
                    .map(|t| parse_tensor(t, &mut cursor, budget.blob_bytes))
                    .collect::<Result<Vec<_>>>()?;
                validate_specs(&tensors, &stage_specs(stage))?;
                let losses = field(row, "losses")?
                    .as_object()
                    .ok_or_else(|| bad("losses must be object"))?;
                let losses = losses
                    .iter()
                    .map(|(k, v)| {
                        v.as_f64()
                            .filter(|x| x.is_finite())
                            .map(|x| (k.clone(), x))
                            .ok_or_else(|| bad("nonfinite/invalid production loss"))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()?;
                if (stage == "committed") == losses.is_empty() {
                    return Err(bad("losses at wrong stage"));
                }
                if stage == "committed" {
                    let mut keys = vec![
                        "alpha_loss",
                        "alpha_reg",
                        "cur_num_splats",
                        "depth_dist_reg",
                        "depth_loss",
                        "max_num_splats",
                        "mean_median_depth_loss",
                        "median_depth_normal_reg",
                        "median_normal_loss",
                        "median_render_normal_reg",
                        "normal_dist_reg",
                        "normal_loss",
                        "normal_reg",
                        "num_added",
                        "psnr",
                        "rgb_dist_reg",
                        "rgb_loss",
                        "ssim",
                    ];
                    if step > 0 {
                        keys.extend([
                            "bilagrid_tv",
                            "ppisp_reg_color_mean",
                            "ppisp_reg_crf_channel_var",
                            "ppisp_reg_exposure_mean",
                            "ppisp_reg_vig_center",
                            "ppisp_reg_vig_channel_var",
                            "ppisp_reg_vig_non_pos",
                        ]);
                    }
                    if step == 2 || step == 4 {
                        keys.extend(["num_dead", "num_relocated"]);
                    }
                    exact_keys(field(row, "losses")?, &keys)?;
                }
                if stage == "committed"
                    && (losses.get("cur_num_splats") != Some(&(expected_valid as f64))
                        || losses.get("max_num_splats") != Some(&16.0)
                        || losses.get("num_added")
                            != Some(&if step == 2 || step == 4 { 1.0 } else { 0.0 }))
                {
                    return Err(bad("loss/growth trace mismatch"));
                }
                records.push(ProductionRecord {
                    stage: stage.into(),
                    step,
                    valid_count: expected_valid,
                    capacity: 16,
                    tensors,
                    losses,
                });
            }
            let cp = field(raw, "checkpoint")?;
            exact_keys(cp, &["state_file", "tensors"])?;
            expect(cp, "state_file", &format!("{id}-state.json"))?;
            let checkpoint = array(cp, "tensors")?
                .iter()
                .map(|t| parse_tensor(t, &mut cursor, budget.blob_bytes))
                .collect::<Result<Vec<_>>>()?;
            let mut specs = Vec::new();
            for (name, slot_name) in CORE {
                let t = records[31]
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .expect("profile spec");
                specs.push(spec(
                    slot_name,
                    &t.dtype,
                    vec![(t.bytes / 4) as u64],
                    "production-checkpoint-slot",
                ));
            }
            // Production checkpoint enum order groups g1 then g2, unlike the
            // interposer's interleaved m1/m2 records. Preserve that exact order.
            specs.sort_by_key(|(n, _, _, _)| checkpoint_order(n));
            for (name, n) in [
                ("eng.bg.rgb.grids", 73728),
                ("eng.ppisp.params", 36),
                ("eng.ppisp.accum", 36),
                ("eng.bg.rgb.accum", 73728),
            ] {
                specs.push(spec(name, "f32", vec![n], "production-checkpoint-slot"));
            }
            validate_specs(&checkpoint, &specs)?;
            runs.push(ProductionRun {
                id: id.into(),
                seed,
                records,
                checkpoint,
            });
        }
        let files = array(&manifest, "files")?;
        if files.len() != 15 {
            return Err(bad("production payload inventory mismatch"));
        }
        let mut payload = BTreeMap::new();
        let mut total = 0u64;
        for f in files {
            exact_keys(f, &["path", "bytes", "sha256"])?;
            let path = string(f, "path")?;
            let bytes = integer(f, "bytes")?;
            digest(string(f, "sha256")?)?;
            total = total
                .checked_add(bytes)
                .filter(|n| *n <= budget.total_bytes)
                .ok_or_else(|| bad("production total byte budget"))?;
            let cap = if path == "tensors.bin" {
                budget.blob_bytes
            } else {
                256 << 10
            };
            if bytes == 0 || bytes > cap {
                return Err(bad("production file byte budget"));
            }
            if payload
                .insert(path.to_owned(), (bytes, string(f, "sha256")?.to_owned()))
                .is_some()
            {
                return Err(bad("duplicate production payload"));
            }
            safe_path(&root, path)?;
        }
        let mut expected = BTreeSet::from([
            "tensors.bin".to_owned(),
            "recipe.json".into(),
            "effective-config.json".into(),
            "source-count.json".into(),
            "repeat.json".into(),
            "input/cameras.txt".into(),
            "input/images.txt".into(),
            "input/points3D.txt".into(),
        ]);
        for i in 0..4 {
            expected.insert(format!("input/images/frame-{i}.png"));
        }
        for id in ["seed42-a", "seed42-b", "seed7"] {
            expected.insert(format!("{id}-state.json"));
        }
        if payload.keys().cloned().collect::<BTreeSet<_>>() != expected
            || payload["tensors.bin"].0 != cursor
        {
            return Err(bad("missing payload or blob gap/tail"));
        }
        let mut data = BTreeMap::new();
        for (path, (bytes, hash)) in payload {
            let raw = bounded_read(&safe_path(&root, &path)?, bytes)?;
            if raw.len() as u64 != bytes || sha256_hex(&raw) != hash {
                return Err(bad("production payload length/hash mismatch"));
            }
            data.insert(path, raw);
        }
        let blob = data.remove("tensors.bin").expect("required payload");
        let bundle = Self { runs, blob };
        for run in &bundle.runs {
            for t in run
                .records
                .iter()
                .flat_map(|r| &r.tensors)
                .chain(&run.checkpoint)
            {
                let raw = bundle.raw_bytes(t);
                if sha256_hex(raw) != t.sha256 {
                    return Err(bad("production segment hash mismatch"));
                }
                if t.dtype == "f32"
                    && raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|b| !f32::from_le_bytes(*b).is_finite())
                {
                    return Err(bad("nonfinite normal production tensor"));
                }
            }
            for (name, cp_name) in CORE {
                let a = run.records[31]
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .expect("spec");
                let b = run
                    .checkpoint
                    .iter()
                    .find(|t| t.name == cp_name)
                    .expect("spec");
                if bundle.raw_bytes(a) != bundle.raw_bytes(b) {
                    return Err(bad("checkpoint differs from final raw state"));
                }
            }
            validate_state(&strict_json(&data[&format!("{}-state.json", run.id)])?)?;
        }
        let source = strict_json(&data["source-count.json"])?;
        exact_keys(&source, &["points"])?;
        if integer(&source, "points")? != 4 {
            return Err(bad("source point count mismatch"));
        }
        let recipe = strict_json(&data["recipe.json"])?;
        let config = normalize_reference_config(&data["effective-config.json"])?;
        let keys = spirula_core::TRAIN_CONFIG_FIELDS
            .iter()
            .map(|f| f.name)
            .collect::<Vec<_>>();
        exact_keys(&config, &keys)?;
        let expected_recipe = serde_json::json!({
            "data_format":"colmap", "colmap_recon_dir":".", "num_iterations":6,
            "cap_max":16, "preallocate_splat_tensors":true, "train_split_fraction":1,
            "eval_mode":"all", "eval_lpips":false, "train_resolution_divisor":1,
            "cache_images":"cpu", "max_train_batch_size":1, "bin_tile_size":16,
            "quantization_level":0, "use_fused_proj_bwd_optim":false, "steps_per_save":0,
            "disable_viewer":true, "log_performance":false, "refine_every":2,
            "refine_start_iter":0, "refine_stop_num_iter":0, "refine_stop_iter":6,
            "growth_factor":1.5
        });
        if recipe != expected_recipe {
            return Err(bad("production recipe mismatch"));
        }
        expect(&config, "data", "input")?;
        for (key, value) in recipe.as_object().ok_or_else(|| bad("recipe object"))? {
            if config.get(key) != Some(value) {
                return Err(bad("recipe/effective config mismatch"));
            }
        }
        for (key, expected) in [
            ("num_iterations", 6),
            ("cap_max", 16),
            ("sh_degree", 3),
            ("sb_lobes", 0),
            ("quantization_level", 0),
            ("max_train_batch_size", 1),
            ("bin_tile_size", 16),
            ("refine_every", 2),
        ] {
            if integer(&config, key)? != expected {
                return Err(bad("effective production profile mismatch"));
            }
        }
        for key in [
            "preallocate_splat_tensors",
            "use_bilateral_grid",
            "use_ppisp",
        ] {
            if config[key] != true {
                return Err(bad("required production feature disabled"));
            }
        }
        if config["use_fused_proj_bwd_optim"] != false || config["cache_images"] != "cpu" {
            return Err(bad("production execution profile mismatch"));
        }
        bundle.check_repeat(&data["repeat.json"])?;
        bundle.check_frames()?;
        Ok(bundle)
    }
    pub fn runs(&self) -> &[ProductionRun] {
        &self.runs
    }
    /// Only metadata borrowed from this admitted bundle can address its bytes.
    pub fn bytes(&self, t: &ProductionTensor) -> Result<&[u8]> {
        if !self
            .runs
            .iter()
            .flat_map(|r| {
                r.records
                    .iter()
                    .flat_map(|s| &s.tensors)
                    .chain(&r.checkpoint)
            })
            .any(|owned| std::ptr::eq(owned, t))
        {
            return Err(bad("tensor does not belong to this production bundle"));
        }
        Ok(self.raw_bytes(t))
    }
    fn raw_bytes(&self, t: &ProductionTensor) -> &[u8] {
        &self.blob[t.offset..t.offset + t.bytes]
    }
    pub fn read_f32(&self, t: &ProductionTensor) -> Result<Vec<f32>> {
        if t.dtype != "f32" {
            return Err(bad("tensor is not f32"));
        }
        Ok(self
            .bytes(t)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }
    fn check_frames(&self) -> Result<()> {
        let mut traces = Vec::new();
        for run in &self.runs {
            let trace = run
                .records
                .iter()
                .filter(|r| r.stage == "committed")
                .map(|r| {
                    i32::from_le_bytes(self.raw_bytes(&r.tensors[0]).try_into().expect("one slot"))
                })
                .collect::<Vec<_>>();
            if trace.iter().any(|i| !(0..4).contains(i))
                || trace[..4].iter().copied().collect::<BTreeSet<_>>()
                    != BTreeSet::from([0, 1, 2, 3])
            {
                return Err(bad("invalid production frame trace"));
            }
            traces.push(trace);
        }
        if traces[0] != traces[1] || traces[0] == traces[2] {
            return Err(bad("production seed control trace mismatch"));
        }
        Ok(())
    }
    fn check_repeat(&self, bytes: &[u8]) -> Result<()> {
        let parsed = strict_json(bytes)?;
        let v = &parsed;
        let maxima = exact_repeat_maxima(bytes)?;
        exact_keys(v, &["a", "b", "channels"])?;
        expect(v, "a", "seed42-a")?;
        expect(v, "b", "seed42-b")?;
        let a = &self.runs[0];
        let b = &self.runs[1];
        let channels = a
            .records
            .iter()
            .enumerate()
            .flat_map(|(i, r)| r.tensors.iter().map(move |t| (i, t)))
            .chain(a.checkpoint.iter().map(|t| (32, t)))
            .collect::<Vec<_>>();
        let raw = array(v, "channels")?;
        if raw.len() != channels.len() {
            return Err(bad("missing repeat channel"));
        }
        for ((r, (i, t)), reported_max) in raw.iter().zip(channels).zip(maxima) {
            exact_keys(
                r,
                &[
                    "ordinal",
                    "name",
                    "changed_elements",
                    "first_difference",
                    "max_abs",
                ],
            )?;
            if integer(r, "ordinal")? != i as u64 || string(r, "name")? != t.name {
                return Err(bad("repeat channel identity/order mismatch"));
            }
            let other = if i == 32 {
                &b.checkpoint
            } else {
                &b.records[i].tensors
            };
            let other = other
                .iter()
                .find(|x| x.name == t.name)
                .ok_or_else(|| bad("missing paired repeat tensor"))?;
            let mut changed = 0u64;
            let mut first = None;
            let mut max_abs = 0.0f64;
            for (index, (x, y)) in self
                .raw_bytes(t)
                .as_chunks::<4>()
                .0
                .iter()
                .zip(self.raw_bytes(other).as_chunks::<4>().0.iter())
                .enumerate()
            {
                let lane = |bytes: &[u8]| {
                    let bits = bytes.try_into().expect("lane");
                    match t.dtype.as_str() {
                        "f32" => f64::from(f32::from_le_bytes(bits)),
                        "i32" => f64::from(i32::from_le_bytes(bits)),
                        _ => f64::from(u32::from_le_bytes(bits)),
                    }
                };
                let x = lane(x);
                let y = lane(y);
                if x != y {
                    changed += 1;
                    first.get_or_insert(index as u64);
                }
                max_abs = max_abs.max((x - y).abs());
            }
            if integer(r, "changed_elements")? != changed
                || r["first_difference"] != first.map_or(Value::Null, Value::from)
                || reported_max != max_abs
            {
                return Err(bad("repeat noise report differs from actual tensors"));
            }
        }
        Ok(())
    }
}
fn checkpoint_order(name: &str) -> usize {
    let names = [
        "world.means",
        "world.quats",
        "world.scales",
        "world.opacities",
        "world.features_dc",
        "world.features_sh",
        "eng.g1_means",
        "eng.g1_quats",
        "eng.g1_scales",
        "eng.g1_opacities",
        "eng.g1_features_dc",
        "eng.g1_features_sh",
        "eng.g2_means",
        "eng.g2_quats",
        "eng.g2_scales",
        "eng.g2_opacities",
        "eng.g2_features_dc",
        "eng.g2_features_sh",
        "eng.radii",
        "eng.accum_buffer",
        "eng.bias_correction_steps",
        "eng.visit_counters",
    ];
    names.iter().position(|n| *n == name).expect("core slot")
}
fn validate_state(v: &Value) -> Result<()> {
    // Requested forward SH degree (5) is independent of the stored SH3 layout
    // (15 non-DC cells); Vulkan color_spec clamps evaluation to storage.
    let expected = serde_json::json!({
        "format_version":1, "full_resume":1, "quant_codec":"joint_u_log_sqrt_g2_v1",
        "quant_block_size":256, "quant_eps":1e-15, "step":6, "primitive":"3dgs",
        "cur_num_splats":6, "max_num_splats":16, "num_sh":15, "sh_degree":5,
        "sb_lobes":0, "packed":1, "sh_optim_bits":32, "sh_value_bits":32,
        "non_sh_optim_bits":32, "use_fused_proj_bwd_optim":0, "use_per_splat_bias_correction":1,
        "camera":{"num":1,"width":8,"height":8,"model":"PINHOLE"},
        "bilagrid_rgb":{"enabled":1,"type":"ppisp","C":9,"L":8,"H":16,"W":16,
            "optim_bits":32,"value_bits":32,"use_adagrad":1},
        "bilagrid_depth":{"enabled":0}, "bilagrid_normal":{"enabled":0},
        "ppisp":{"enabled":1,"param_type":"no_crf_no_vig","num_params":9,"use_adagrad":1}
    });
    if v != &expected {
        return Err(bad("checkpoint scalar/layout mismatch"));
    }
    Ok(())
}

// The legacy serde_json parsing mode is part of archived checkpoint digests.
// Parse only this new diagnostic field from retained source tokens with std's
// correctly rounded f64 parser; do not enable a workspace-wide Cargo feature.
fn exact_repeat_maxima(bytes: &[u8]) -> Result<Vec<f64>> {
    use spirula_core::JsonKind;
    let document = super::tokens(bytes)?;
    let JsonKind::Object(root) = &document.kind else {
        return Err(bad("repeat object"));
    };
    let channels = root
        .iter()
        .find(|(key, _)| key == "channels")
        .ok_or_else(|| bad("repeat channels"))?;
    let JsonKind::Array(rows) = &channels.1.kind else {
        return Err(bad("repeat channels array"));
    };
    rows.iter()
        .map(|row| {
            let JsonKind::Object(fields) = &row.kind else {
                return Err(bad("repeat channel object"));
            };
            let maximum = fields
                .iter()
                .find(|(key, _)| key == "max_abs")
                .ok_or_else(|| bad("repeat max_abs"))?;
            maximum
                .1
                .raw()
                .parse::<f64>()
                .map_err(|_| bad("repeat max_abs number"))
        })
        .collect()
}
