//! P5-F05 foundation: atomic single-file resume snapshot.

use crate::{AdamState, TrainPlan, TrainableSplat};
use spirula_core::{CancelToken, ContextKey, DomainError, ErrorCode};
use spirula_io::{
    SamplerState,
    atomic::{PublishOptions, acquire_publish_lease},
    sha256_hex,
};
use std::{io::Read, path::Path};

const VERSION: u64 = 1;
/// Identity of the serialized training-state contract used by new writers.
///
/// The schema number alone is not enough to tell a new process whether it
/// understands every field in the payload. New snapshots carry this marker so
/// a process with a different state contract rejects them before constructing
/// a worker. Older schema-1 snapshots may omit it and remain readable.
pub const TRAINING_CHECKPOINT_STATE_CONTRACT: &str = "spirula-training-state-v1";
/// Hard upper bound for a serialized training snapshot.
pub const MAX_CHECKPOINT_BYTES: usize = 512 * 1024 * 1024;
/// Independent bound; the effective limit is also constrained by `max_splats`.
pub const MAX_CHECKPOINT_PARAMETERS: usize = 1_000_000;

fn err(code: ErrorCode, field: &str, message: impl Into<String>) -> DomainError {
    DomainError::try_new(code, message)
        .expect("checkpoint error")
        .with_context(ContextKey::Field, field)
        .expect("checkpoint field")
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingCheckpoint {
    pub schema_version: u64,
    pub plan_digest: String,
    /// Monotonic committed generation. The current worker uses Adam's
    /// committed step as its generation until refinement adds a separate
    /// model-generation counter.
    pub generation: u64,
    /// Digest of the canonical payload excluding the generation and marker
    /// fields themselves.
    pub manifest_digest: String,
    /// Commit marker covering the plan identity, generation, and payload
    /// manifest. Older schema-1 files may omit this field and remain readable.
    pub completion_marker: String,
    pub sampler: SamplerState,
    pub parameters: Vec<TrainableSplat>,
    pub adam: AdamState,
}

impl TrainingCheckpoint {
    pub fn new(
        plan: &TrainPlan,
        sampler: SamplerState,
        parameters: Vec<TrainableSplat>,
        adam: AdamState,
    ) -> Result<Self, DomainError> {
        plan.verify_digest()?;
        validate_sampler(plan, &sampler)?;
        validate_parameter_count(plan, parameters.len())?;
        if adam.first_len() != parameters.len() {
            return Err(err(
                ErrorCode::InvalidArgument,
                "parameters",
                "checkpoint parameter and Adam counts differ",
            ));
        }
        if parameters
            .iter()
            .any(|parameter| !parameter.finite() || parameter.to_splat().is_err())
        {
            return Err(err(
                ErrorCode::ValueOutOfRange,
                "parameters",
                "checkpoint parameters must be finite and valid Gaussians",
            ));
        }
        let mut checkpoint = Self {
            schema_version: VERSION,
            plan_digest: plan.digest.clone(),
            generation: adam.step,
            manifest_digest: String::new(),
            completion_marker: String::new(),
            sampler,
            parameters,
            adam,
        };
        checkpoint.manifest_digest = checkpoint.payload_digest()?;
        checkpoint.completion_marker = checkpoint.expected_completion_marker();
        Ok(checkpoint)
    }

    pub fn save(
        &self,
        path: &Path,
        plan: &TrainPlan,
        cancel: &CancelToken,
    ) -> Result<(), DomainError> {
        plan.verify_digest()?;
        if self.plan_digest != plan.digest {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "plan_digest",
                "checkpoint belongs to another plan",
            ));
        }
        validate_parameter_count(plan, self.parameters.len())?;
        if self.generation != self.adam.step {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "generation",
                "checkpoint generation differs from committed Adam step",
            ));
        }
        // A snapshot can be large; observe cancellation before constructing
        // the JSON payload or recomputing its manifest.
        cancel.check()?;
        let payload = self.payload_value();
        cancel.check()?;
        if self.manifest_digest != self.payload_digest()? {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "manifest_digest",
                "checkpoint manifest does not match its payload",
            ));
        }
        if self.completion_marker != self.expected_completion_marker() {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "completion_marker",
                "checkpoint completion marker does not match its committed payload",
            ));
        }
        cancel.check()?;
        let mut object = payload.as_object().cloned().ok_or_else(|| {
            err(
                ErrorCode::Internal,
                "checkpoint",
                "checkpoint payload is not an object",
            )
        })?;
        object.insert("generation".into(), serde_json::json!(self.generation));
        object.insert(
            "manifest_digest".into(),
            serde_json::json!(self.manifest_digest),
        );
        object.insert(
            "completion_marker".into(),
            serde_json::json!(self.completion_marker),
        );
        let value = serde_json::Value::Object(object);
        let bytes = serde_json::to_vec(&value).map_err(|_| {
            err(
                ErrorCode::Internal,
                "checkpoint",
                "checkpoint serialization failed",
            )
        })?;
        if bytes.len() > MAX_CHECKPOINT_BYTES {
            return Err(err(
                ErrorCode::AllocationFailed,
                "checkpoint_bytes",
                "serialized checkpoint exceeds the admitted size limit",
            ));
        }
        // Hold the same destination lease as atomic publication while checking
        // the committed generation. Without this check, two independent
        // processes can publish step N+1 and then overwrite it with an older
        // step N snapshot after both have built their payloads.
        let lease = acquire_publish_lease(path)?;
        cancel.check()?;
        let current = match std::fs::metadata(lease.destination()) {
            Ok(_) => Some(Self::load(lease.destination(), plan, cancel)?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(err(
                    ErrorCode::ReadFailed,
                    "checkpoint",
                    format!("published checkpoint metadata read failed: {error}"),
                ));
            }
        };
        if let Some(current) = current {
            if current.generation > self.generation {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "generation",
                    "checkpoint generation is older than the published snapshot",
                ));
            }
            if current.generation == self.generation
                && current.manifest_digest != self.manifest_digest
            {
                return Err(err(
                    ErrorCode::IntegrityMismatch,
                    "manifest_digest",
                    "checkpoint generation is already published with different state",
                ));
            }
        }
        lease
            .publish_bytes_validated(
                &bytes,
                PublishOptions::default().with_cancel(cancel),
                |_| Ok(()),
            )
            .map(|_| ())
    }

    pub fn load(path: &Path, plan: &TrainPlan, cancel: &CancelToken) -> Result<Self, DomainError> {
        plan.verify_digest()?;
        cancel.check()?;
        let file = std::fs::File::open(path).map_err(|_| {
            err(
                ErrorCode::ReadFailed,
                "checkpoint",
                "checkpoint read failed",
            )
        })?;
        if let Ok(metadata) = file.metadata()
            && metadata.len() > MAX_CHECKPOINT_BYTES as u64
        {
            return Err(err(
                ErrorCode::AllocationFailed,
                "checkpoint_bytes",
                "checkpoint exceeds the admitted size limit",
            ));
        }
        // Read at most one byte beyond the limit. This also covers a file that
        // is replaced after the metadata check.
        let mut bytes = Vec::with_capacity(
            file.metadata()
                .ok()
                .map(|metadata| metadata.len().min((MAX_CHECKPOINT_BYTES + 1) as u64) as usize)
                .unwrap_or(0),
        );
        file.take((MAX_CHECKPOINT_BYTES as u64) + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| {
                err(
                    ErrorCode::ReadFailed,
                    "checkpoint",
                    "checkpoint read failed",
                )
            })?;
        if bytes.len() > MAX_CHECKPOINT_BYTES {
            return Err(err(
                ErrorCode::AllocationFailed,
                "checkpoint_bytes",
                "checkpoint exceeds the admitted size limit",
            ));
        }
        cancel.check()?;
        let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| {
            err(
                ErrorCode::MalformedRecord,
                "checkpoint",
                "checkpoint JSON is malformed",
            )
        })?;
        let object = value.as_object().ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "checkpoint",
                "checkpoint must be an object",
            )
        })?;
        if object
            .get("schema_version")
            .and_then(serde_json::Value::as_u64)
            != Some(VERSION)
        {
            return Err(err(
                ErrorCode::UnsupportedVersion,
                "schema_version",
                "unsupported checkpoint version",
            ));
        }
        if let Some(contract) = object.get("state_contract")
            && contract.as_str() != Some(TRAINING_CHECKPOINT_STATE_CONTRACT)
        {
            return Err(err(
                ErrorCode::UnsupportedVersion,
                "state_contract",
                "checkpoint training-state contract is unsupported",
            ));
        }
        if object
            .get("plan_digest")
            .and_then(serde_json::Value::as_str)
            != Some(plan.digest.as_str())
        {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "plan_digest",
                "checkpoint plan digest differs",
            ));
        }
        let sampler = SamplerState::from_json(object.get("sampler").ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "sampler",
                "sampler state missing",
            )
        })?)?;
        validate_sampler(plan, &sampler)?;
        let parameter_values = object
            .get("parameters")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "parameters",
                    "checkpoint parameters missing",
                )
            })?;
        validate_parameter_count(plan, parameter_values.len())?;
        let parameters = parameter_values
            .iter()
            .map(parse_parameter)
            .collect::<Result<Vec<_>, _>>()?;
        let adam = AdamState::from_checkpoint_value(
            object
                .get("adam")
                .ok_or_else(|| err(ErrorCode::MalformedRecord, "adam", "Adam state missing"))?,
            parameters.len(),
        )?;
        let generation = match object.get("generation") {
            None => None,
            Some(value) => Some(value.as_u64().ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "generation",
                    "checkpoint generation is not an unsigned integer",
                )
            })?),
        };
        let manifest_digest = match object.get("manifest_digest") {
            None => None,
            Some(value) => Some(value.as_str().ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "manifest_digest",
                    "checkpoint manifest digest is not a string",
                )
            })?),
        };
        let completion_marker = match object.get("completion_marker") {
            None => None,
            Some(value) => Some(value.as_str().ok_or_else(|| {
                err(
                    ErrorCode::MalformedRecord,
                    "completion_marker",
                    "checkpoint completion marker is not a string",
                )
            })?),
        };
        if !matches!(
            (generation, manifest_digest, completion_marker),
            (None, None, None) | (Some(_), Some(_), _)
        ) {
            return Err(err(
                ErrorCode::MalformedRecord,
                "publication_metadata",
                "checkpoint publication requires generation and manifest digest together, with an optional completion marker",
            ));
        }
        let mut raw_payload = object.clone();
        raw_payload.remove("generation");
        raw_payload.remove("manifest_digest");
        raw_payload.remove("completion_marker");
        let raw_payload = serde_json::Value::Object(raw_payload);
        let raw_manifest_digest = serialized_payload_digest(&raw_payload)?;
        let stable_manifest_digest = stable_payload_digest(&raw_payload)?;
        let legacy_manifest_digest = legacy_payload_digest(&raw_payload)?;
        let checkpoint = Self::new(plan, sampler, parameters, adam)?;
        if generation.is_some_and(|value| value != checkpoint.generation) {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "generation",
                "checkpoint generation does not match committed Adam step",
            ));
        }
        if manifest_digest.is_some_and(|value| {
            value != checkpoint.manifest_digest
                && value != raw_manifest_digest
                && value != stable_manifest_digest
                && value != legacy_manifest_digest
        }) {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "manifest_digest",
                "checkpoint manifest does not match its payload",
            ));
        }
        let legacy_completion_marker = manifest_digest.map(|manifest| {
            completion_marker_for_parts(&plan.digest, checkpoint.generation, manifest)
        });
        if completion_marker.is_some_and(|value| {
            value != checkpoint.completion_marker
                && Some(value) != legacy_completion_marker.as_deref()
        }) {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                "completion_marker",
                "checkpoint completion marker does not match its committed payload",
            ));
        }
        Ok(checkpoint)
    }

    fn payload_value(&self) -> serde_json::Value {
        serde_json::json!({
            "schema_version": self.schema_version,
            "state_contract": TRAINING_CHECKPOINT_STATE_CONTRACT,
            "plan_digest": self.plan_digest,
            "sampler": self.sampler.to_json(),
            "parameters": self.parameters.iter().map(|p| serde_json::json!({"mean":p.mean,"rotation_wxyz":p.rotation_wxyz,"scale_log":p.scale_log,"opacity_logit":p.opacity_logit,"dc":p.dc})).collect::<Vec<_>>(),
            "adam": self.adam.checkpoint_value(),
        })
    }

    fn payload_digest(&self) -> Result<String, DomainError> {
        stable_payload_digest(&self.payload_value())
    }

    fn expected_completion_marker(&self) -> String {
        completion_marker_for_parts(&self.plan_digest, self.generation, &self.manifest_digest)
    }
}

fn legacy_payload_digest(value: &serde_json::Value) -> Result<String, DomainError> {
    let encoded = serde_json::to_vec(value).map_err(|_| {
        err(
            ErrorCode::Internal,
            "manifest_digest",
            "checkpoint manifest serialization failed",
        )
    })?;
    let normalized: serde_json::Value = serde_json::from_slice(&encoded).map_err(|_| {
        err(
            ErrorCode::Internal,
            "manifest_digest",
            "checkpoint manifest normalization failed",
        )
    })?;
    let canonical = serde_json::to_vec(&normalized).map_err(|_| {
        err(
            ErrorCode::Internal,
            "manifest_digest",
            "checkpoint manifest serialization failed",
        )
    })?;
    Ok(sha256_hex(&canonical))
}

fn serialized_payload_digest(value: &serde_json::Value) -> Result<String, DomainError> {
    let bytes = serde_json::to_vec(value).map_err(|_| {
        err(
            ErrorCode::Internal,
            "manifest_digest",
            "checkpoint manifest serialization failed",
        )
    })?;
    Ok(sha256_hex(&bytes))
}

fn stable_payload_digest(value: &serde_json::Value) -> Result<String, DomainError> {
    let mut current = value.clone();
    let mut previous = None;
    for _ in 0..8 {
        let encoded = serde_json::to_vec(&current).map_err(|_| {
            err(
                ErrorCode::Internal,
                "manifest_digest",
                "checkpoint manifest serialization failed",
            )
        })?;
        let normalized: serde_json::Value = serde_json::from_slice(&encoded).map_err(|_| {
            err(
                ErrorCode::Internal,
                "manifest_digest",
                "checkpoint manifest normalization failed",
            )
        })?;
        let canonical = serde_json::to_vec(&normalized).map_err(|_| {
            err(
                ErrorCode::Internal,
                "manifest_digest",
                "checkpoint manifest serialization failed",
            )
        })?;
        if previous.as_deref() == Some(canonical.as_slice()) {
            return Ok(sha256_hex(&canonical));
        }
        previous = Some(canonical);
        current = normalized;
    }
    Ok(sha256_hex(&previous.ok_or_else(|| {
        err(
            ErrorCode::Internal,
            "manifest_digest",
            "checkpoint manifest normalization produced no value",
        )
    })?))
}

fn completion_marker_for_parts(
    plan_digest: &str,
    generation: u64,
    manifest_digest: &str,
) -> String {
    let mut bytes = Vec::with_capacity(
        b"spirula-checkpoint-commit-v1".len() + plan_digest.len() + manifest_digest.len() + 16,
    );
    bytes.extend_from_slice(b"spirula-checkpoint-commit-v1");
    bytes.extend_from_slice(&(plan_digest.len() as u64).to_le_bytes());
    bytes.extend_from_slice(plan_digest.as_bytes());
    bytes.extend_from_slice(&generation.to_le_bytes());
    bytes.extend_from_slice(&(manifest_digest.len() as u64).to_le_bytes());
    bytes.extend_from_slice(manifest_digest.as_bytes());
    sha256_hex(&bytes)
}

fn validate_parameter_count(plan: &TrainPlan, count: usize) -> Result<(), DomainError> {
    let plan_limit = usize::try_from(plan.resolved.max_splats).unwrap_or(usize::MAX);
    let limit = plan_limit.min(MAX_CHECKPOINT_PARAMETERS);
    if count == 0 || count > limit {
        return Err(err(
            ErrorCode::AllocationFailed,
            "parameters",
            format!("checkpoint parameter count {count} exceeds limit {limit}"),
        ));
    }
    Ok(())
}

fn validate_sampler(plan: &TrainPlan, sampler: &SamplerState) -> Result<(), DomainError> {
    let expected = usize::try_from(plan.dataset.train_images).map_err(|_| {
        err(
            ErrorCode::ValueOutOfRange,
            "sampler",
            "planned train image count exceeds host range",
        )
    })?;
    if sampler.frame_indices.len() != expected {
        return Err(err(
            ErrorCode::IntegrityMismatch,
            "sampler.frame_indices",
            format!(
                "checkpoint sampler has {} frames but the plan has {expected} train frames",
                sampler.frame_indices.len()
            ),
        ));
    }
    Ok(())
}

fn parse_parameter(value: &serde_json::Value) -> Result<TrainableSplat, DomainError> {
    let object = value.as_object().ok_or_else(|| {
        err(
            ErrorCode::MalformedRecord,
            "parameter",
            "parameter must be an object",
        )
    })?;
    let array = |key: &str, count: usize| -> Result<Vec<f64>, DomainError> {
        let values = object
            .get(key)
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| err(ErrorCode::MalformedRecord, key, "parameter array missing"))?;
        if values.len() != count {
            return Err(err(
                ErrorCode::IntegrityMismatch,
                key,
                "parameter array length differs",
            ));
        }
        values
            .iter()
            .map(|value| {
                value.as_f64().ok_or_else(|| {
                    err(ErrorCode::MalformedRecord, key, "parameter is not a number")
                })
            })
            .collect()
    };
    let mean = array("mean", 3)?;
    let rotation = array("rotation_wxyz", 4)?;
    let scale = array("scale_log", 3)?;
    let dc = array("dc", 3)?;
    let opacity = object
        .get("opacity_logit")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| {
            err(
                ErrorCode::MalformedRecord,
                "opacity_logit",
                "opacity missing",
            )
        })?;
    let p = TrainableSplat {
        mean: mean.try_into().unwrap(),
        rotation_wxyz: rotation.try_into().unwrap(),
        scale_log: scale.try_into().unwrap(),
        opacity_logit: opacity,
        dc: dc.try_into().unwrap(),
    };
    p.to_splat()?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DatasetSummary, GpuCapabilitySnapshot, resolve_train_plan_from_config};
    use spirula_core::TrainConfig;

    fn plan() -> TrainPlan {
        resolve_train_plan_from_config(
            TrainConfig {
                num_iterations: 2,
                max_steps: Some(2),
                ..TrainConfig::default()
            },
            DatasetSummary {
                dataset_id: "checkpoint-test".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 1,
                max_width: 4,
                max_height: 4,
            },
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap()
    }

    #[test]
    fn atomic_roundtrip_binds_plan_and_rejects_tampering() {
        let plan = plan();
        let sampler = SamplerState::new(7, &[0]).unwrap();
        let parameter = TrainableSplat {
            mean: [0.0, 0.0, 1.0],
            rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
            scale_log: [-1.0; 3],
            opacity_logit: -1.0,
            dc: [0.0; 3],
        };
        let checkpoint =
            TrainingCheckpoint::new(&plan, sampler.clone(), vec![parameter], AdamState::new(1))
                .unwrap();
        let harness = spirula_io::TempHarness::new().unwrap();
        let path = harness.path().join("train.json");
        checkpoint.save(&path, &plan, &CancelToken::new()).unwrap();
        let loaded = TrainingCheckpoint::load(&path, &plan, &CancelToken::new()).unwrap();
        assert_eq!(loaded.sampler, sampler);
        assert_eq!(loaded.parameters, vec![parameter]);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push(' ');
        std::fs::write(&path, text).unwrap();
        // Whitespace remains valid JSON; tamper a semantic field instead.
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        value["plan_digest"] = serde_json::Value::String("wrong".into());
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert_eq!(
            TrainingCheckpoint::load(&path, &plan, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch
        );
    }

    #[test]
    fn oversized_checkpoint_is_rejected_before_read_allocation() {
        let harness = spirula_io::TempHarness::new().unwrap();
        let path = harness.path().join("oversized.json");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len((MAX_CHECKPOINT_BYTES as u64) + 1).unwrap();
        let error = TrainingCheckpoint::load(&path, &plan(), &CancelToken::new()).unwrap_err();
        assert_eq!(error.code(), ErrorCode::AllocationFailed);
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("checkpoint_bytes")
        );
    }

    #[test]
    fn parameter_count_is_bound_by_resolved_plan_before_adam_use() {
        let plan = resolve_train_plan_from_config(
            TrainConfig {
                cap_max: 1,
                ..TrainConfig::default()
            },
            DatasetSummary {
                dataset_id: "checkpoint-cap-test".into(),
                train_images: 1,
                eval_images: 0,
                validation_images: 0,
                point_count: 1,
                max_width: 4,
                max_height: 4,
            },
            Some(GpuCapabilitySnapshot::host_test()),
        )
        .unwrap();
        let parameter = TrainableSplat {
            mean: [0.0, 0.0, 1.0],
            rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
            scale_log: [-1.0; 3],
            opacity_logit: -1.0,
            dc: [0.0; 3],
        };
        let error = TrainingCheckpoint::new(
            &plan,
            SamplerState::new(7, &[0]).unwrap(),
            vec![parameter; 2],
            AdamState::new(2),
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::AllocationFailed);
    }

    #[test]
    fn sampler_frame_count_is_bound_to_the_plan_train_split() {
        let plan = plan();
        let parameter = TrainableSplat {
            mean: [0.0, 0.0, 1.0],
            rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
            scale_log: [-1.0; 3],
            opacity_logit: -1.0,
            dc: [0.0; 3],
        };
        let error = TrainingCheckpoint::new(
            &plan,
            SamplerState::new(7, &[0, 1]).unwrap(),
            vec![parameter],
            AdamState::new(1),
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("sampler.frame_indices")
        );
    }

    #[test]
    fn generation_and_manifest_round_trip_and_tamper_rejection() {
        let plan = plan();
        let checkpoint = TrainingCheckpoint::new(
            &plan,
            SamplerState::new(7, &[0]).unwrap(),
            vec![TrainableSplat {
                mean: [0.0, 0.0, 1.0],
                rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                scale_log: [-1.0; 3],
                opacity_logit: -1.0,
                dc: [0.0; 3],
            }],
            AdamState::new(1),
        )
        .unwrap();
        assert_eq!(checkpoint.generation, 0);
        assert!(!checkpoint.manifest_digest.is_empty());
        assert!(!checkpoint.completion_marker.is_empty());
        let harness = spirula_io::TempHarness::new().unwrap();
        let path = harness.path().join("marked.json");
        checkpoint.save(&path, &plan, &CancelToken::new()).unwrap();
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["generation"], 0);
        assert_eq!(
            value["manifest_digest"].as_str(),
            Some(checkpoint.manifest_digest.as_str())
        );
        assert_eq!(
            value["completion_marker"].as_str(),
            Some(checkpoint.completion_marker.as_str())
        );
        let cases: [(&[&str], bool); 8] = [
            (&[], true),
            (&["completion_marker"], true),
            (
                &["generation", "manifest_digest", "completion_marker"],
                true,
            ),
            (&["generation"], false),
            (&["manifest_digest"], false),
            (&["generation", "manifest_digest"], false),
            (&["generation", "completion_marker"], false),
            (&["manifest_digest", "completion_marker"], false),
        ];
        for (omitted, supported) in cases {
            let mut candidate = value.clone();
            for field in omitted {
                candidate.as_object_mut().unwrap().remove(*field);
            }
            std::fs::write(&path, serde_json::to_vec(&candidate).unwrap()).unwrap();
            match TrainingCheckpoint::load(&path, &plan, &CancelToken::new()) {
                Ok(restored) => {
                    assert!(supported, "accepted omitted fields {omitted:?}");
                    assert_eq!(restored, checkpoint);
                }
                Err(error) => {
                    assert!(!supported, "rejected omitted fields {omitted:?}: {error}");
                    assert_eq!(error.code(), ErrorCode::MalformedRecord);
                    assert_eq!(
                        error.context_value(ContextKey::Field),
                        Some("publication_metadata")
                    );
                }
            }
        }

        let mut tampered = value.clone();
        tampered["manifest_digest"] = serde_json::Value::String("wrong".into());
        std::fs::write(&path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        assert_eq!(
            TrainingCheckpoint::load(&path, &plan, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch
        );

        let mut tampered = value;
        tampered["completion_marker"] = serde_json::Value::String("wrong".into());
        std::fs::write(&path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        assert_eq!(
            TrainingCheckpoint::load(&path, &plan, &CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::IntegrityMismatch
        );
    }

    #[test]
    fn state_contract_rejects_incompatible_new_process_and_keeps_snapshot_intact() {
        let plan = plan();
        let checkpoint = TrainingCheckpoint::new(
            &plan,
            SamplerState::new(7, &[0]).unwrap(),
            vec![TrainableSplat {
                mean: [0.0, 0.0, 1.0],
                rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                scale_log: [-1.0; 3],
                opacity_logit: -1.0,
                dc: [0.0; 3],
            }],
            AdamState::new(1),
        )
        .unwrap();
        let harness = spirula_io::TempHarness::new().unwrap();
        let path = harness.path().join("state-contract.json");
        checkpoint.save(&path, &plan, &CancelToken::new()).unwrap();
        let original = std::fs::read(&path).unwrap();

        let mut incompatible: serde_json::Value = serde_json::from_slice(&original).unwrap();
        incompatible["state_contract"] =
            serde_json::Value::String("spirula-training-state-v2".into());
        let incompatible_bytes = serde_json::to_vec(&incompatible).unwrap();
        std::fs::write(&path, &incompatible_bytes).unwrap();
        let error = TrainingCheckpoint::load(&path, &plan, &CancelToken::new()).unwrap_err();
        assert_eq!(error.code(), ErrorCode::UnsupportedVersion);
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("state_contract")
        );
        assert_eq!(std::fs::read(&path).unwrap(), incompatible_bytes);

        // A schema-1 snapshot with the old payload digest and marker remains
        // readable for the compatibility path after the failed attempt.
        let mut legacy = serde_json::from_slice::<serde_json::Value>(&original).unwrap();
        legacy.as_object_mut().unwrap().remove("state_contract");
        legacy.as_object_mut().unwrap().remove("generation");
        legacy.as_object_mut().unwrap().remove("manifest_digest");
        legacy.as_object_mut().unwrap().remove("completion_marker");
        let legacy_manifest = stable_payload_digest(&legacy).unwrap();
        legacy["generation"] = serde_json::json!(checkpoint.generation);
        legacy["manifest_digest"] = serde_json::Value::String(legacy_manifest.clone());
        legacy["completion_marker"] = serde_json::Value::String(completion_marker_for_parts(
            &plan.digest,
            checkpoint.generation,
            &legacy_manifest,
        ));
        std::fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        let restored = TrainingCheckpoint::load(&path, &plan, &CancelToken::new()).unwrap();
        assert_eq!(restored, checkpoint);
    }

    #[test]
    fn publication_rejects_stale_and_conflicting_same_generation_snapshots() {
        let plan = plan();
        let harness = spirula_io::TempHarness::new().unwrap();
        let path = harness.path().join("monotonic.json");
        let parameter = || TrainableSplat {
            mean: [0.0, 0.0, 1.0],
            rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
            scale_log: [-1.0; 3],
            opacity_logit: -1.0,
            dc: [0.0; 3],
        };
        let checkpoint = |step: u64, mean_x: f64| {
            let mut adam = AdamState::new(1);
            adam.step = step;
            let mut value = parameter();
            value.mean[0] = mean_x;
            TrainingCheckpoint::new(
                &plan,
                SamplerState::new(7, &[0]).unwrap(),
                vec![value],
                adam,
            )
            .unwrap()
        };

        checkpoint(2, 0.0)
            .save(&path, &plan, &CancelToken::new())
            .unwrap();
        let stale = checkpoint(1, 0.0);
        let error = stale.save(&path, &plan, &CancelToken::new()).unwrap_err();
        assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
        assert_eq!(error.context_value(ContextKey::Field), Some("generation"));
        assert_eq!(
            TrainingCheckpoint::load(&path, &plan, &CancelToken::new())
                .unwrap()
                .generation,
            2
        );

        let conflicting = checkpoint(2, 4.0);
        let error = conflicting
            .save(&path, &plan, &CancelToken::new())
            .unwrap_err();
        assert_eq!(error.code(), ErrorCode::IntegrityMismatch);
        assert_eq!(
            error.context_value(ContextKey::Field),
            Some("manifest_digest")
        );
        assert_eq!(
            TrainingCheckpoint::load(&path, &plan, &CancelToken::new())
                .unwrap()
                .parameters[0]
                .mean[0],
            0.0
        );

        // A schema-1 destination without publication metadata remains
        // writable. Its Adam step supplies the legacy generation identity.
        let legacy_path = harness.path().join("legacy.json");
        checkpoint(0, 0.0)
            .save(&legacy_path, &plan, &CancelToken::new())
            .unwrap();
        let mut legacy: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&legacy_path).unwrap()).unwrap();
        legacy.as_object_mut().unwrap().remove("generation");
        legacy.as_object_mut().unwrap().remove("manifest_digest");
        legacy.as_object_mut().unwrap().remove("completion_marker");
        std::fs::write(&legacy_path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        checkpoint(1, 0.0)
            .save(&legacy_path, &plan, &CancelToken::new())
            .unwrap();
        assert_eq!(
            TrainingCheckpoint::load(&legacy_path, &plan, &CancelToken::new())
                .unwrap()
                .generation,
            1
        );
    }

    #[test]
    fn canceled_save_checks_before_payload_construction_and_publication() {
        let plan = plan();
        let checkpoint = TrainingCheckpoint::new(
            &plan,
            SamplerState::new(7, &[0]).unwrap(),
            vec![TrainableSplat {
                mean: [0.0, 0.0, 1.0],
                rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
                scale_log: [-1.0; 3],
                opacity_logit: -1.0,
                dc: [0.0; 3],
            }],
            AdamState::new(1),
        )
        .unwrap();
        let harness = spirula_io::TempHarness::new().unwrap();
        let path = harness.path().join("canceled.json");
        let cancel = CancelToken::new();
        cancel.request(spirula_core::CancelReason::User);
        assert_eq!(
            checkpoint.save(&path, &plan, &cancel).unwrap_err().code(),
            ErrorCode::Canceled
        );
        assert!(!path.exists());
    }
}
