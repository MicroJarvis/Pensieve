//! Bounded, strict reader for the pinned seed/config/step observation profile.
//!
//! This profile repackages existing host observations; it does not certify
//! production Engine tensors, RNG replay, or the remaining S00 acceptance gates.
//! The separate [`production`] module admits bounded production-stage captures.
pub mod production;
pub mod production_rng;
pub mod refinement_sampling;

use crate::hash::sha256_hex;
use serde_json::{Map, Value, json};
use spirula_core::{
    ColorBasis, JsonKind, JsonNumber, JsonValue, LoadedTrainConfig, TRAIN_CONFIG_FIELDS, parse_json,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

const PIN: &str = "9a24f09927944a795e7ba1bd8243a625bf419479";
const MANIFEST_CAP: u64 = 512 * 1024;
const FILE_CAP: u64 = 256 * 1024;
const TOTAL_CAP: u64 = 2 * 1024 * 1024;
const FILE_COUNT_CAP: usize = 256;
const ELEMENT_CAP: u64 = 65536;
const TENSORS: [(&str, &str, u64); 6] = [
    ("means", "scene", 3),
    ("quats_wxyz", "unit-quaternion", 4),
    ("scales_log", "log-scene", 3),
    ("opacities_logit", "logit", 1),
    ("features_dc", "sh-dc", 3),
    ("features_sh", "sh-sb", 3),
];

/// Admission limits; callers may lower, but cannot raise, the hard caps.
#[derive(Debug, Clone, Copy)]
pub struct OracleBudget {
    pub manifest_bytes: u64,
    pub file_bytes: u64,
    pub total_bytes: u64,
    pub file_count: usize,
    pub tensor_elements: u64,
}
impl Default for OracleBudget {
    fn default() -> Self {
        Self {
            manifest_bytes: MANIFEST_CAP,
            file_bytes: FILE_CAP,
            total_bytes: TOTAL_CAP,
            file_count: FILE_COUNT_CAP,
            tensor_elements: ELEMENT_CAP,
        }
    }
}

#[derive(Debug)]
pub struct OracleError(String);
impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for OracleError {}
type Result<T> = std::result::Result<T, OracleError>;
fn bad(message: impl Into<String>) -> OracleError {
    OracleError(message.into())
}

/// Fully checked tensor layout. Dimensions and byte strides use C order.
#[derive(Debug, Clone)]
pub struct OracleTensor {
    pub shape: Vec<u64>,
    pub stride_bytes: Vec<u64>,
    pub units: String,
    elements: usize,
}
#[derive(Debug, Clone)]
struct OracleFile {
    path: String,
    bytes: u64,
    sha256: String,
    kind: String,
    tensor: Option<OracleTensor>,
}

/// Distinguishes source rows, selected distinct rows, valid splats and capacity.
#[derive(Debug, Clone)]
pub struct OracleSeed {
    pub id: String,
    pub source_count: u64,
    pub distinct_count: u64,
    pub valid_count: u64,
    pub capacity: u64,
    pub sh_degree: u32,
    pub sb_lobes: u32,
    pub rejected_empty: bool,
    input: String,
    tensors: BTreeMap<String, String>,
}
#[derive(Debug, Clone)]
pub struct OracleStep {
    pub id: String,
    pub ordinal: usize,
    pub label: String,
    record: String,
}

/// Immutable admitted metadata. Every later read rechecks length/hash/finite data.
/// The observation directory must remain private during reading (no concurrent
/// hostile filesystem mutation); existing symlinks at any component are refused.
#[derive(Debug)]
pub struct OracleBundle {
    root: PathBuf,
    files: BTreeMap<String, OracleFile>,
    seeds: Vec<OracleSeed>,
    steps: Vec<OracleStep>,
    qualities: BTreeMap<String, Value>,
}
impl OracleBundle {
    pub fn open(root: &Path, budget: OracleBudget) -> Result<Self> {
        if budget.manifest_bytes > MANIFEST_CAP
            || budget.file_bytes > FILE_CAP
            || budget.total_bytes > TOTAL_CAP
            || budget.file_count > FILE_COUNT_CAP
            || budget.tensor_elements > ELEMENT_CAP
        {
            return Err(bad("oracle budget exceeds hard cap"));
        }
        let root = fs::canonicalize(root).map_err(|e| bad(format!("oracle root: {e}")))?;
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
                "qualities",
                "seeds",
                "steps",
                "quaternion_sample",
                "files",
            ],
        )?;
        expect(&manifest, "schema", "spirula.oracle.seed-config-step")?;
        if integer(&manifest, "version")? != 1 {
            return Err(bad("unsupported oracle version"));
        }
        expect(&manifest, "reference_commit", PIN)?;
        expect(&manifest, "profile", "repackaged-host-observations-v1")?;
        if manifest["quaternion_sample"]
            != json!({"wxyz":[1,0,0,0],
            "rotation_rows":[[1,0,0],[0,1,0],[0,0,1]]})
        {
            return Err(bad("quaternion sample/order mismatch"));
        }
        let inventory = array(&manifest, "files")?;
        if inventory.is_empty() || inventory.len() > budget.file_count {
            return Err(bad("empty or over-budget oracle inventory"));
        }
        let mut files = BTreeMap::new();
        let mut paths = BTreeSet::new();
        let mut total = 0u64;
        // Complete metadata admission precedes opening any payload file.
        for entry in inventory {
            let kind = string(entry, "kind")?;
            let mut keys = vec!["id", "path", "bytes", "sha256", "kind"];
            if kind == "tensor" {
                keys.push("tensor");
            }
            exact_keys(entry, &keys)?;
            let id = string(entry, "id")?.to_owned();
            if id.is_empty() || id.len() > 128 {
                return Err(bad("invalid file id"));
            }
            let path = string(entry, "path")?.to_owned();
            relative_path(&path)?;
            if path == "manifest.json" || !paths.insert(path.clone()) {
                return Err(bad("duplicate/reserved payload path"));
            }
            let bytes = integer(entry, "bytes")?;
            total = total
                .checked_add(bytes)
                .ok_or_else(|| bad("inventory byte overflow"))?;
            if bytes > budget.file_bytes || total > budget.total_bytes {
                return Err(bad("oracle payload byte budget exceeded"));
            }
            let hash = string(entry, "sha256")?.to_owned();
            if hash.len() != 64
                || !hash
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err(bad("invalid SHA-256"));
            }
            let tensor = match kind {
                "tensor" => Some(parse_tensor(
                    &entry["tensor"],
                    bytes,
                    budget.tensor_elements,
                )?),
                "json" | "reference-config" => None,
                _ => return Err(bad("unsupported oracle file kind")),
            };
            if files
                .insert(
                    id,
                    OracleFile {
                        path,
                        bytes,
                        sha256: hash,
                        kind: kind.into(),
                        tensor,
                    },
                )
                .is_some()
            {
                return Err(bad("duplicate oracle file id"));
            }
        }
        let mut bundle = Self {
            root,
            files,
            seeds: vec![],
            steps: vec![],
            qualities: BTreeMap::new(),
        };
        let mut used = BTreeSet::new();
        let origins = &manifest["origins"];
        exact_keys(origins, &["seed", "step", "quality"])?;
        let seed_origin = bundle.json_ref(origins, "seed", &mut used)?;
        let step_origin = bundle.json_ref(origins, "step", &mut used)?;
        let quality_origin = bundle.json_ref(origins, "quality", &mut used)?;
        expect(&seed_origin, "schema", "spirula.seed_splats_golden.v1")?;
        expect(&seed_origin, "reference_commit", PIN)?;
        expect(&step_origin, "schema", "spirula.native_step_schedule.v1")?;
        expect(&step_origin["provenance"], "reference_commit", PIN)?;
        expect(
            &quality_origin,
            "schema",
            "spirula.quality-config-golden.v1",
        )?;
        expect(&quality_origin, "reference_commit", PIN)?;
        bundle.check_qualities(&manifest, &quality_origin, &mut used)?;
        bundle.check_seeds(&manifest, &seed_origin, &mut used)?;
        bundle.check_steps(&manifest, &step_origin, &mut used)?;
        if used.len() != bundle.files.len() {
            return Err(bad("unreferenced oracle payload"));
        }
        // All metadata, references, semantic layouts and budgets are now admitted.
        // Read every tensor, even when a caller only requests the config profile.
        for seed in &bundle.seeds {
            for name in seed.tensors.keys() {
                bundle.read_tensor_f32(seed, name)?;
            }
        }
        Ok(bundle)
    }

    pub fn seeds(&self) -> &[OracleSeed] {
        &self.seeds
    }
    pub fn steps(&self) -> &[OracleStep] {
        &self.steps
    }
    pub fn quality(&self, name: &str) -> Option<&Value> {
        self.qualities.get(name)
    }
    pub fn file_count(&self) -> usize {
        self.files.len()
    }
    pub fn seed_input(&self, seed: &OracleSeed) -> Result<Value> {
        self.json_file(&seed.input)
    }
    pub fn step_record(&self, step: &OracleStep) -> Result<Value> {
        self.json_file(&step.record)
    }
    pub fn tensor_layout(&self, seed: &OracleSeed, name: &str) -> Result<&OracleTensor> {
        let id = seed
            .tensors
            .get(name)
            .ok_or_else(|| bad("missing seed tensor"))?;
        self.files
            .get(id)
            .and_then(|f| f.tensor.as_ref())
            .ok_or_else(|| bad("not a tensor"))
    }
    pub fn read_tensor_f32(&self, seed: &OracleSeed, name: &str) -> Result<Vec<f32>> {
        let id = seed
            .tensors
            .get(name)
            .ok_or_else(|| bad("missing seed tensor"))?;
        let layout = self.tensor_layout(seed, name)?;
        let bytes = self.read_file(id)?;
        let mut values = Vec::with_capacity(layout.elements);
        for chunk in bytes.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*chunk);
            if !value.is_finite() {
                return Err(bad(format!("nonfinite tensor {id}")));
            }
            values.push(value);
        }
        Ok(values)
    }
    fn read_file(&self, id: &str) -> Result<Vec<u8>> {
        let f = self
            .files
            .get(id)
            .ok_or_else(|| bad(format!("unknown file reference {id}")))?;
        let bytes = bounded_read(&safe_path(&self.root, &f.path)?, f.bytes)?;
        if bytes.len() as u64 != f.bytes || sha256_hex(&bytes) != f.sha256 {
            return Err(bad(format!("payload length/hash mismatch: {id}")));
        }
        Ok(bytes)
    }
    fn json_file(&self, id: &str) -> Result<Value> {
        self.require_kind(id, "json")?;
        strict_json(&self.read_file(id)?)
    }
    fn require_kind(&self, id: &str, kind: &str) -> Result<()> {
        if self.files.get(id).is_none_or(|f| f.kind != kind) {
            return Err(bad(format!("missing/wrong-kind reference {id}")));
        }
        Ok(())
    }
    fn reference(
        &self,
        v: &Value,
        key: &str,
        kind: &str,
        used: &mut BTreeSet<String>,
    ) -> Result<String> {
        let id = string(v, key)?;
        self.require_kind(id, kind)?;
        if !used.insert(id.into()) {
            return Err(bad(format!("reused payload reference {id}")));
        }
        Ok(id.into())
    }
    fn json_ref(&self, v: &Value, key: &str, used: &mut BTreeSet<String>) -> Result<Value> {
        self.json_file(&self.reference(v, key, "json", used)?)
    }
    fn check_qualities(
        &mut self,
        manifest: &Value,
        origin: &Value,
        used: &mut BTreeSet<String>,
    ) -> Result<()> {
        let entries = array(manifest, "qualities")?;
        let raw_cases = array(origin, "cases")?;
        let required = ["default", "low", "medium", "high", "ultra"];
        if entries.len() != required.len() || raw_cases.len() != required.len() {
            return Err(bad("missing named quality"));
        }
        for (index, entry) in entries.iter().enumerate() {
            exact_keys(entry, &["id", "raw", "normalized"])?;
            let name = string(entry, "id")?;
            if name != required[index] || string(&raw_cases[index], "quality")? != name {
                return Err(bad("quality identity/order mismatch"));
            }
            let raw_id = self.reference(entry, "raw", "reference-config", used)?;
            let raw = self.read_file(&raw_id)?;
            if raw != string(&raw_cases[index], "effective_json")?.as_bytes() {
                return Err(bad("raw quality differs from observation"));
            }
            let normalized = self.json_ref(entry, "normalized", used)?;
            if normalize_reference_config(&raw)? != normalized {
                return Err(bad("normalized quality differs from raw reference config"));
            }
            let object = normalized
                .as_object()
                .ok_or_else(|| bad("quality must be object"))?;
            if object.len() != TRAIN_CONFIG_FIELDS.len()
                || TRAIN_CONFIG_FIELDS
                    .iter()
                    .any(|f| !object.contains_key(f.name))
            {
                return Err(bad("quality field inventory mismatch"));
            }
            // A typed sentinel must serialize back to the same token semantics.
            let roundtrip = reference_config_bytes(&normalized)?;
            if normalize_reference_config(&roundtrip)? != normalized {
                return Err(bad("Infinity round-trip mismatch"));
            }
            self.qualities.insert(name.into(), normalized);
        }
        Ok(())
    }
    fn check_seeds(
        &mut self,
        manifest: &Value,
        origin: &Value,
        used: &mut BTreeSet<String>,
    ) -> Result<()> {
        let entries = array(manifest, "seeds")?;
        let raw_cases = array(origin, "cases")?;
        if entries.len() != 20 || raw_cases.len() != 20 {
            return Err(bad("missing seed observation"));
        }
        let mut ids = BTreeSet::new();
        for (entry, raw) in entries.iter().zip(raw_cases) {
            let rejected = string(entry, "outcome")? == "rejected-empty";
            if rejected {
                exact_keys(entry, &["id", "input", "source_count", "outcome"])?;
            } else {
                exact_keys(
                    entry,
                    &[
                        "id",
                        "input",
                        "source_count",
                        "outcome",
                        "valid_count",
                        "capacity",
                        "distinct_count",
                        "sh_degree",
                        "sb_lobes",
                        "quaternion_order",
                        "tensors",
                    ],
                )?;
                expect(entry, "outcome", "finite")?;
            }
            let id = string(entry, "id")?.to_owned();
            if id != string(raw, "name")? || !ids.insert(id.clone()) {
                return Err(bad("duplicate/misordered seed id"));
            }
            let input_id = self.reference(entry, "input", "json", used)?;
            let input = self.json_file(&input_id)?;
            let mut expected_input = raw.clone();
            expected_input
                .as_object_mut()
                .ok_or_else(|| bad("seed observation must be object"))?
                .remove("tensors_f32_bits");
            if input != expected_input {
                return Err(bad("seed input differs from raw observation"));
            }
            let xyz = array(&input, "xyz")?;
            let rgb = array(&input, "rgb")?;
            let n = integer(entry, "source_count")?;
            if xyz.len() % 3 != 0
                || xyz.len() != rgb.len()
                || n != (xyz.len() / 3) as u64
                || xyz
                    .iter()
                    .any(|v| v.as_f64().is_none_or(|f| !f.is_finite()))
                || rgb.iter().any(|v| v.as_u64().is_none_or(|b| b > 255))
            {
                return Err(bad("invalid source point inventory"));
            }
            if rejected {
                if n != 0 || input.get("error").and_then(Value::as_str).is_none() {
                    return Err(bad("invalid empty seed rejection"));
                }
                self.seeds.push(OracleSeed {
                    id,
                    source_count: n,
                    distinct_count: 0,
                    valid_count: 0,
                    capacity: 0,
                    sh_degree: 0,
                    sb_lobes: 0,
                    rejected_empty: true,
                    input: input_id,
                    tensors: BTreeMap::new(),
                });
                continue;
            }
            let config = &input["config"];
            let cap_max = integer(config, "cap_max")?;
            let min_fraction = field(config, "min_init_fraction")?
                .as_f64()
                .ok_or_else(|| bad("invalid min_init_fraction"))?
                as f32;
            if cap_max == 0
                || cap_max > ELEMENT_CAP
                || n == 0
                || !min_fraction.is_finite()
                || min_fraction < 0.0
            {
                return Err(bad("invalid seed count policy"));
            }
            // Reference multiplies f32 before conversion to integer.
            let minimum = ((min_fraction.min(1.0) * cap_max as f32) as u64)
                .max(1)
                .min(cap_max);
            let valid = n.max(minimum).min(cap_max);
            let capacity = if field(config, "preallocate_splat_tensors")?
                .as_bool()
                .ok_or_else(|| bad("invalid preallocation flag"))?
            {
                valid.max(cap_max)
            } else {
                valid
            };
            if integer(entry, "valid_count")? != valid
                || integer(&input, "num")? != valid
                || integer(entry, "capacity")? != capacity
                || integer(&input, "cap")? != capacity
                || integer(entry, "distinct_count")? != n.min(valid)
            {
                return Err(bad("seed source/selected/valid/capacity policy mismatch"));
            }
            let sh = u32::try_from(integer(entry, "sh_degree")?)
                .map_err(|_| bad("SH degree overflow"))?;
            let sb =
                u32::try_from(integer(entry, "sb_lobes")?).map_err(|_| bad("SB lobes overflow"))?;
            if integer(config, "sh_degree")? != u64::from(sh)
                || integer(config, "sb_lobes")? != u64::from(sb)
            {
                return Err(bad("seed basis config mismatch"));
            }
            let basis = ColorBasis::try_new(sh, sb).map_err(|e| bad(e.to_string()))?;
            if integer(&input, "K")? != basis.row_cells() as u64
                || integer(&input["stored_basis"], "sh_cells")? != basis.sh_cells() as u64
                || integer(&input["stored_basis"], "sb_cells")? != basis.sb_cells() as u64
            {
                return Err(bad("SH/SB storage layout mismatch"));
            }
            expect(entry, "quaternion_order", "WXYZ")?;
            let tensor_refs = &entry["tensors"];
            exact_keys(tensor_refs, &TENSORS.map(|(name, _, _)| name))?;
            let mut tensors = BTreeMap::new();
            for (name, units, width) in TENSORS {
                let tensor_id = self.reference(tensor_refs, name, "tensor", used)?;
                let tensor = self.files[&tensor_id].tensor.as_ref().expect("tensor kind");
                let shape = if name == "features_sh" {
                    vec![capacity, basis.row_cells() as u64, 3]
                } else {
                    vec![capacity, width]
                };
                if tensor.shape != shape || tensor.units != units {
                    return Err(bad("seed tensor shape/units mismatch"));
                }
                let bits = array(&raw["tensors_f32_bits"], name)?;
                if bits.len() != tensor.elements {
                    return Err(bad("raw tensor element count mismatch"));
                }
                let bytes = self.read_file(&tensor_id)?;
                for (chunk, bits) in bytes.as_chunks::<4>().0.iter().zip(bits) {
                    if bits.as_u64() != Some(u64::from(u32::from_le_bytes(*chunk))) {
                        return Err(bad("repackaged tensor differs from raw observation"));
                    }
                }
                tensors.insert(name.into(), tensor_id);
            }
            self.seeds.push(OracleSeed {
                id,
                source_count: n,
                distinct_count: n.min(valid),
                valid_count: valid,
                capacity,
                sh_degree: sh,
                sb_lobes: sb,
                rejected_empty: false,
                input: input_id,
                tensors,
            });
        }
        Ok(())
    }
    fn check_steps(
        &mut self,
        manifest: &Value,
        origin: &Value,
        used: &mut BTreeSet<String>,
    ) -> Result<()> {
        let entries = array(manifest, "steps")?;
        let raw_cases = array(&origin["capture"], "cases")?;
        if entries.len() != 27 || raw_cases.len() != 27 {
            return Err(bad("missing step observation"));
        }
        for (ordinal, (entry, raw)) in entries.iter().zip(raw_cases).enumerate() {
            exact_keys(entry, &["id", "ordinal", "label", "record"])?;
            let id = string(entry, "id")?.to_owned();
            if id != format!("step-{ordinal:02}")
                || integer(entry, "ordinal")? != ordinal as u64
                || string(entry, "label")? != string(raw, "name")?
            {
                return Err(bad("step identity/order mismatch"));
            }
            let record = self.reference(entry, "record", "json", used)?;
            if self.json_file(&record)? != *raw {
                return Err(bad("step differs from raw observation"));
            }
            self.steps.push(OracleStep {
                id,
                ordinal,
                label: string(entry, "label")?.into(),
                record,
            });
        }
        Ok(())
    }
}

fn parse_tensor(v: &Value, bytes: u64, budget: u64) -> Result<OracleTensor> {
    exact_keys(
        v,
        &["dtype", "endian", "shape", "stride_bytes", "order", "units"],
    )?;
    expect(v, "dtype", "f32")?;
    expect(v, "endian", "little")?;
    expect(v, "order", "C")?;
    let dims = array(v, "shape")?;
    let strides = array(v, "stride_bytes")?;
    if dims.is_empty() || dims.len() > 4 || dims.len() != strides.len() {
        return Err(bad("invalid tensor rank/stride"));
    }
    let mut elements = 1u64;
    let mut shape = Vec::new();
    // Bound each dimension even for zero-width tensors (where product is zero).
    for dim in dims {
        let dim = dim
            .as_u64()
            .ok_or_else(|| bad("invalid tensor dimension"))?;
        if dim > budget {
            return Err(bad("tensor dimension exceeds budget"));
        }
        elements = elements
            .checked_mul(dim)
            .ok_or_else(|| bad("tensor shape overflow"))?;
        if elements > budget {
            return Err(bad("tensor elements exceed budget"));
        }
        shape.push(dim);
    }
    let mut expected_stride = 4u64;
    let mut stride_bytes = Vec::new();
    for (dim, stride) in shape.iter().zip(strides).rev() {
        let stride = stride
            .as_u64()
            .ok_or_else(|| bad("invalid tensor byte stride"))?;
        if stride != expected_stride {
            return Err(bad("tensor stride/order mismatch"));
        }
        stride_bytes.push(stride);
        expected_stride = expected_stride
            .checked_mul(*dim)
            .ok_or_else(|| bad("tensor stride overflow"))?;
    }
    stride_bytes.reverse();
    if elements.checked_mul(4) != Some(bytes) {
        return Err(bad("tensor byte length mismatch"));
    }
    Ok(OracleTensor {
        shape,
        stride_bytes,
        units: string(v, "units")?.into(),
        elements: usize::try_from(elements).map_err(|_| bad("tensor host index overflow"))?,
    })
}

fn relative_path(text: &str) -> Result<()> {
    if text.is_empty()
        || text.contains(['\\', ':', '\0'])
        || text
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == "..")
        || Path::new(text)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(bad("oracle path must be a normalized relative path"));
    }
    Ok(())
}
fn safe_path(root: &Path, rel: &str) -> Result<PathBuf> {
    relative_path(rel)?;
    let mut path = root.to_path_buf();
    let parts = Path::new(rel).components().collect::<Vec<_>>();
    for (index, part) in parts.iter().enumerate() {
        path.push(part);
        let metadata = fs::symlink_metadata(&path)
            .map_err(|e| bad(format!("oracle path {}: {e}", path.display())))?;
        if metadata.file_type().is_symlink() {
            return Err(bad("oracle symlink component refused"));
        }
        if (index + 1 == parts.len() && !metadata.is_file())
            || (index + 1 < parts.len() && !metadata.is_dir())
        {
            return Err(bad("oracle path component has wrong file type"));
        }
    }
    Ok(path)
}
fn bounded_read(path: &Path, cap: u64) -> Result<Vec<u8>> {
    let f = File::open(path).map_err(|e| bad(format!("opening {}: {e}", path.display())))?;
    let metadata = f.metadata().map_err(|e| bad(e.to_string()))?;
    if !metadata.is_file() || metadata.len() > cap {
        return Err(bad("oracle file size/type exceeds budget"));
    }
    let mut data = Vec::new();
    f.take(
        cap.checked_add(1)
            .ok_or_else(|| bad("read budget overflow"))?,
    )
    .read_to_end(&mut data)
    .map_err(|e| bad(e.to_string()))?;
    if data.len() as u64 > cap {
        return Err(bad("oracle file grew beyond budget"));
    }
    Ok(data)
}
fn field<'a>(v: &'a Value, name: &str) -> Result<&'a Value> {
    v.get(name).ok_or_else(|| bad(format!("missing {name}")))
}
fn string<'a>(v: &'a Value, name: &str) -> Result<&'a str> {
    field(v, name)?
        .as_str()
        .ok_or_else(|| bad(format!("{name} must be string")))
}
fn integer(v: &Value, name: &str) -> Result<u64> {
    field(v, name)?
        .as_u64()
        .ok_or_else(|| bad(format!("{name} must be u64")))
}
fn array<'a>(v: &'a Value, name: &str) -> Result<&'a Vec<Value>> {
    field(v, name)?
        .as_array()
        .ok_or_else(|| bad(format!("{name} must be array")))
}
fn expect(v: &Value, name: &str, expected: &str) -> Result<()> {
    if string(v, name)? != expected {
        return Err(bad(format!("unsupported {name}; expected {expected}")));
    }
    Ok(())
}
fn exact_keys(v: &Value, keys: &[&str]) -> Result<()> {
    let object = v.as_object().ok_or_else(|| bad("expected object"))?;
    if object.len() != keys.len() || keys.iter().any(|key| !object.contains_key(*key)) {
        return Err(bad("missing/unknown object field"));
    }
    Ok(())
}

fn tokens(bytes: &[u8]) -> Result<JsonValue> {
    if bytes.len() as u64 > MANIFEST_CAP {
        return Err(bad("JSON exceeds parser budget"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| bad(e.to_string()))?;
    // Bound parser recursion and retained source spans before token allocation.
    let (mut depth, mut quoted, mut escape) = (0u32, false, false);
    for ch in text.chars() {
        if quoted {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                quoted = false;
            }
        } else if ch == '"' {
            quoted = true;
        } else if ch == '[' || ch == '{' {
            depth += 1;
            if depth > 32 {
                return Err(bad("oracle JSON nesting budget exceeded"));
            }
        } else if ch == ']' || ch == '}' {
            depth = depth.saturating_sub(1);
        }
    }
    parse_json(text).map_err(|e| bad(e.to_string()))
}
fn convert(v: &JsonValue, path: &mut Vec<String>, reference: bool) -> Result<Value> {
    Ok(match &v.kind {
        JsonKind::Null => Value::Null,
        JsonKind::Bool(b) => Value::Bool(*b),
        JsonKind::String(s) => Value::String(s.clone()),
        JsonKind::Number(JsonNumber::Finite(f)) if f.is_finite() => {
            serde_json::from_str(v.raw()).map_err(|_| bad("invalid standard JSON number"))?
        }
        JsonKind::Number(JsonNumber::Infinity)
            if reference
                && path.len() == 1
                && matches!(path[0].as_str(), "outlier_threshold" | "max_world_size") =>
        {
            json!({"$float":"positive-infinity"})
        }
        JsonKind::Number(_) => return Err(bad("forbidden nonfinite token or Infinity field/sign")),
        JsonKind::Array(values) => {
            let mut out = Vec::with_capacity(values.len());
            for value in values {
                path.push("[]".into());
                out.push(convert(value, path, reference)?);
                path.pop();
            }
            Value::Array(out)
        }
        JsonKind::Object(values) => {
            let mut object = Map::new();
            for (key, value) in values {
                if object.contains_key(key) {
                    return Err(bad(format!("duplicate JSON key {key}")));
                }
                path.push(key.clone());
                object.insert(key.clone(), convert(value, path, reference)?);
                path.pop();
            }
            Value::Object(object)
        }
    })
}
fn strict_json(bytes: &[u8]) -> Result<Value> {
    let value = convert(&tokens(bytes)?, &mut vec![], false)?;
    // Also require standard syntax: the reference parser tolerates a BOM/comments.
    let standard: Value = serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))?;
    if value != standard {
        return Err(bad("JSON token interpretation mismatch"));
    }
    Ok(value)
}

/// Preserve ordinary strings; only positive numeric Infinity in the two pinned
/// top-level float fields becomes a typed sentinel. Never replaces text globally.
pub fn normalize_reference_config(bytes: &[u8]) -> Result<Value> {
    let value = convert(&tokens(bytes)?, &mut vec![], true)?;
    let object = value
        .as_object()
        .ok_or_else(|| bad("reference config must be object"))?;
    for (name, value) in object {
        if value.is_object() {
            if !matches!(name.as_str(), "outlier_threshold" | "max_world_size")
                || *value != json!({"$float":"positive-infinity"})
            {
                return Err(bad("unsupported reference config nested value"));
            }
            // Reject a hand-authored sentinel in raw JSON; it must be a number token.
            let parsed = tokens(bytes)?;
            let JsonKind::Object(fields) = &parsed.kind else {
                unreachable!()
            };
            if !fields.iter().any(|(key, v)| {
                key == name && matches!(v.kind, JsonKind::Number(JsonNumber::Infinity))
            }) {
                return Err(bad("raw config sentinel must be numeric Infinity"));
            }
        }
    }
    LoadedTrainConfig::parse(std::str::from_utf8(bytes).map_err(|e| bad(e.to_string()))?)
        .map_err(|e| bad(e.to_string()))?;
    Ok(value)
}
/// Semantic inverse of [`normalize_reference_config`]. Raw original bytes remain
/// separate; whitespace/key order are not reconstructed by this conversion.
pub fn reference_config_bytes(normalized: &Value) -> Result<Vec<u8>> {
    let object = normalized
        .as_object()
        .ok_or_else(|| bad("config must be object"))?;
    let mut fields = Vec::new();
    for (name, value) in object {
        let encoded = if value.is_object() {
            if !matches!(name.as_str(), "outlier_threshold" | "max_world_size")
                || *value != json!({"$float":"positive-infinity"})
            {
                return Err(bad("invalid typed Infinity sentinel"));
            }
            "Infinity".to_owned()
        } else {
            serde_json::to_string(value).map_err(|e| bad(e.to_string()))?
        };
        fields.push(format!(
            "{}:{encoded}",
            serde_json::to_string(name).expect("string")
        ));
    }
    Ok(format!("{{{}}}", fields.join(",")).into_bytes())
}
